import torch
import numpy as np
from torch.utils.data import Dataset
from torch_geometric.data import Batch, Data

class RunoffDataset(Dataset):
    """
    Pair one input window for all nodes with a vector
    of hydrological targets at a common lead time.
    """
    def __init__(self, config, graph_builder, node_features_list, targets, feature_mask_list=None, target_mask_list=None, dates=None):

        self.config = config
        self.graph_builder = graph_builder

        if isinstance(node_features_list, list):
            self.node_features_list = torch.from_numpy(
                np.stack(node_features_list, axis=0)
            ).to(torch.float32)
        else:
            self.node_features_list = torch.as_tensor(
                node_features_list,
                dtype=torch.float32
            )
        self.targets = torch.as_tensor(
            targets,
            dtype=torch.float32
        )
        self.feature_mask_list = feature_mask_list
        self.target_mask_list = target_mask_list
        self.dates = dates
        if graph_builder._cached_edge_index is None:

            dummy_f = np.zeros((graph_builder.num_nodes, 1), dtype=np.float32)
            graph_builder.build_graph(dummy_f)
        self._cached_edge_index = graph_builder._cached_edge_index
        self._cached_edge_attr = graph_builder._cached_edge_attr

        self.time_steps = self.config['data'].get('time_steps', 1)

        num_samples = len(self.node_features_list)
        if hasattr(self.targets, "shape"):
            if int(self.targets.shape[0]) != num_samples:
                raise ValueError(f"targets first dim ({self.targets.shape[0]}) != node_features_list length ({num_samples})")

        sample0 = self.node_features_list[0]
        if hasattr(sample0, "shape"):
            num_nodes = int(sample0.shape[0])
            if num_nodes != int(self.graph_builder.num_nodes):
                raise ValueError(f"node_features num_nodes ({num_nodes}) != graph_builder.num_nodes ({self.graph_builder.num_nodes})")

    def __len__(self):

        return len(self.node_features_list) - self.time_steps + 1

    def __getitem__(self, idx):
        """
        Return a window graph and its aligned targets for all hydrological stations.
        Include the target mask as a third item when available.
        """

        window_features = self.node_features_list[idx: idx + self.time_steps]

        # Reorder [time, nodes, features] to [nodes, time,
        # features] so PyG batches along the node axis.
        window_features = window_features.permute(1, 0, 2).contiguous()

        # Preprocessing already shifted the targets by the forecast lead time.
        # Use the last input row without applying another shift.
        target_idx = idx + self.time_steps - 1
        target = self.targets[target_idx]

        x = window_features.float()

        graph = Data(
            x=x,
            edge_index=self._cached_edge_index,
            edge_attr=self._cached_edge_attr
        )
        # The graph carries the feature mask for the last input row only.
        # The separate target mask identifies observed values at the forecast horizon.
        if self.feature_mask_list is not None:
            graph.feature_mask = torch.as_tensor(
                self.feature_mask_list[target_idx],
                dtype=torch.bool
            )

        if self.target_mask_list is not None:
            target_mask = torch.as_tensor(
                self.target_mask_list[target_idx],
                dtype=torch.bool
            )
            return graph, target, target_mask

        return graph, target

    def collate_fn(self, batch):
        """
        Batch the graphs as disconnected components.
        Stack targets and any target masks as [batch size, hydrological stations].
        """
        if len(batch[0]) == 3:  # (graph, target, target_mask)
            graphs, targets, target_masks = zip(*batch)

            batched_graph = Batch.from_data_list(graphs)
            targets = torch.stack(targets, dim=0).float()
            target_masks = torch.stack(target_masks, dim=0).bool()
            
            return batched_graph, targets, target_masks
        else:
            graphs, targets = zip(*batch)
            
            batched_graph = Batch.from_data_list(graphs)
            targets = torch.stack(targets, dim=0).float()
            
            return batched_graph, targets    
