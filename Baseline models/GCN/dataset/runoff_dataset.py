"""Construct sliding windows and batch the corresponding station graphs."""

import copy

import numpy as np
import torch
from torch.utils.data import Dataset
from torch_geometric.data import Batch


class RunoffDataset(Dataset):
    """Pair each time window with its aligned streamflow targets and observation mask."""

    def __init__(
        self,
        config,
        graph_builder,
        node_features_list,
        targets,
        feature_mask_list=None,
        target_mask_list=None,
        dates=None,
    ):
        self.config = config
        self.graph_builder = graph_builder
        self.node_features_list = node_features_list
        self.targets = targets
        self.feature_mask_list = feature_mask_list
        self.target_mask_list = target_mask_list
        self.dates = dates
        self.time_steps = self.config["data"].get("time_steps", 1)
        num_samples = len(self.node_features_list)
        if hasattr(self.targets, "shape"):
            if int(self.targets.shape[0]) != num_samples:
                raise ValueError(
                    f"targets first dim ({self.targets.shape[0]}) != node_features_list length ({num_samples})"
                )
        sample0 = self.node_features_list[0]
        if hasattr(sample0, "shape"):
            num_nodes = int(sample0.shape[0])
            if num_nodes != int(self.graph_builder.num_nodes):
                raise ValueError(
                    f"node_features num_nodes ({num_nodes}) != graph_builder.num_nodes ({self.graph_builder.num_nodes})"
                )
        # A cached graph stores topology and edge attributes only. The features
        # are replaced for every window, including when graph caching is enabled.
        self._cache_graphs = bool(self.config.get("data", {}).get("cache_graphs", False))
        self._cached_graph = None
        if self._cache_graphs:
            dummy_x = sample0
            self._cached_graph = self.graph_builder.build_graph(dummy_x)
            self._cached_graph.x = None

    def __len__(self):
        return len(self.node_features_list) - self.time_steps + 1

    def __getitem__(self, idx):
        if isinstance(self.node_features_list, list):
            window_features = np.stack(self.node_features_list[idx : idx + self.time_steps], axis=0)
        else:
            window_features = self.node_features_list[idx : idx + self.time_steps]
        # Move the node dimension first so PyG can batch independent graphs.
        window_features = np.transpose(window_features, (1, 0, 2))
        # Preprocessing has already shifted each target by the lead time.
        # The last input row therefore indexes the correct next-day target.
        target_idx = idx + self.time_steps - 1
        target = self.targets[target_idx]
        if self._cached_graph is not None:
            graph = copy.deepcopy(self._cached_graph)
            graph.x = torch.tensor(window_features, dtype=torch.float)
        else:
            last_frame = window_features[:, -1, :]
            graph = self.graph_builder.build_graph(last_frame)
            graph.x = torch.tensor(window_features, dtype=torch.float)
        if self.feature_mask_list is not None:
            fm = torch.as_tensor(self.feature_mask_list[target_idx], dtype=torch.bool)
            if fm.shape[0] != int(self.graph_builder.num_nodes):
                raise ValueError("The feature mask must have one row per node.")
            graph.feature_mask = fm
        if self.target_mask_list is not None:
            target_mask = torch.tensor(self.target_mask_list[target_idx], dtype=torch.bool)
            return (graph, target, target_mask)
        else:
            return (graph, target)

    def collate_fn(self, batch):
        """Combine disjoint graphs and stack targets and masks in [batch, station] order."""
        if len(batch[0]) == 3:
            graphs, targets, target_masks = zip(*batch)
            targets = np.stack([np.asarray(t) for t in targets], axis=0)
            target_masks = np.stack([np.asarray(m) for m in target_masks], axis=0)
            batched_graph = Batch.from_data_list(graphs)
            targets = torch.tensor(targets, dtype=torch.float)
            target_masks = torch.tensor(target_masks, dtype=torch.bool)
            return (batched_graph, targets, target_masks)
        else:
            graphs, targets = zip(*batch)
            targets = np.stack([np.asarray(t) for t in targets], axis=0)
            batched_graph = Batch.from_data_list(graphs)
            targets = torch.tensor(targets, dtype=torch.float)
            return (batched_graph, targets)
