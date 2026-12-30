"""Predict next-day streamflow with graph convolutions and a shared regression head."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from .base_model import BaseModel


class GCNLayer(nn.Module):
    """Apply degree-normalized aggregation on the directed station graph."""

    def __init__(self, in_channels, out_channels):
        super().__init__()

        # The graph builder already adds self-loops. Recompute normalization
        # for each batched edge index, including the smaller final batch.
        self.conv = GCNConv(
            in_channels,
            out_channels,
            improved=False,
            cached=False,
            add_self_loops=False,
            normalize=True,
            bias=True,
        )

    def forward(self, x, edge_index):
        return self.conv(x, edge_index)


class GCNRunoffPredictor(BaseModel):
    """Encode each day separately, then concatenate all days for each gauge."""

    def __init__(self, config):
        super(GCNRunoffPredictor, self).__init__()
        self.config = config

        node_in_channels = len(config["data"]["node_features"])
        hidden_channels = config["model"].get("hidden_channels", 64)
        num_layers = config["model"].get("num_layers", 2)
        dropout_rate = config["model"].get("dropout", 0.2)
        self.time_steps = config["data"].get("time_steps", 15)

        self.layers = nn.ModuleList()
        curr_in = node_in_channels
        for _ in range(num_layers):
            self.layers.append(GCNLayer(curr_in, hidden_channels))
            curr_in = hidden_channels

        flatten_dim = curr_in * self.time_steps
        self.output_layer = nn.Sequential(
            nn.Linear(flatten_dim, flatten_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(flatten_dim // 2, 1),
        )

    def forward(self, data):
        current_device = next(self.parameters()).device

        x = data.x.to(current_device)
        edge_index = data.edge_index.to(current_device).long()
        # No edge attributes or explicit edge weights enter the convolution.

        num_nodes, time_steps, num_features = x.shape

        if time_steps != self.time_steps:
            raise ValueError(f"Expected {self.time_steps} input steps, received {time_steps}.")

        # Each day has its own block of node indices. Offsets keep edges
        # within the same day and preserve the station order in each graph.
        x_flattened = x.transpose(0, 1).reshape(time_steps * num_nodes, num_features)

        edge_offsets = torch.arange(time_steps, device=current_device).view(-1, 1, 1) * num_nodes

        edge_index_flattened = (
            (edge_index.unsqueeze(0) + edge_offsets).transpose(0, 1).reshape(2, -1)
        )

        x_t = x_flattened

        for layer in self.layers:
            x_t = layer(x_t, edge_index_flattened)
            x_t = F.relu(x_t)

        spatial_seq = x_t.view(time_steps, num_nodes, -1).transpose(0, 1)

        # Preserve the full history in chronological order. Each row now
        # contains time_steps * hidden_channels features for one node.
        final_features = spatial_seq.reshape(num_nodes, -1)

        is_batch = hasattr(data, "batch") and data.batch is not None

        num_meteo = self.config["data"]["meteorological_stations"]
        num_hydro = self.config["data"]["hydrological_stations"]
        nodes_per_graph = num_meteo + num_hydro

        # Within every graph, meteorological nodes precede hydrological nodes.
        if is_batch:
            batch_tensor = data.batch.to(current_device)
            batch_size = int(batch_tensor.max().item()) + 1

            batch_offsets = torch.arange(batch_size, device=current_device) * nodes_per_graph

            local_hydro_indices = torch.arange(
                num_meteo, num_meteo + num_hydro, device=current_device
            )

            hydro_indices = (batch_offsets.unsqueeze(1) + local_hydro_indices.unsqueeze(0)).reshape(
                -1
            )

        else:
            hydro_indices = torch.arange(
                num_meteo, num_meteo + num_hydro, device=current_device, dtype=torch.long
            )

        hydro_x = final_features[hydro_indices]
        out = self.output_layer(hydro_x).squeeze(-1)

        if is_batch:
            out = out.view(batch_size, num_hydro)

        return out
