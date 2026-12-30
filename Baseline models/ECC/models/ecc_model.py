"""Edge-conditioned convolution for joint next-day streamflow forecasting."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing

from .base_model import BaseModel


class ECCLayer(MessagePassing):
    """Transform each source vector with its edge matrix, sum incoming messages and add a bias."""

    def __init__(self, in_channels, out_channels, edge_dim, edge_mlp_hidden):
        super(ECCLayer, self).__init__(aggr="add")
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.edge_net = nn.Sequential(
            nn.Linear(edge_dim, edge_mlp_hidden[0]),
            nn.ReLU(),
            nn.Linear(edge_mlp_hidden[0], edge_mlp_hidden[1]),
            nn.ReLU(),
            nn.Linear(edge_mlp_hidden[1], in_channels * out_channels),
        )
        self.bias = nn.Parameter(torch.zeros(out_channels))

    def forward(self, x, edge_index, edge_attr):
        return self.propagate(edge_index, x=x, edge_attr=edge_attr)

    def message(self, x_j, edge_attr):
        """Generate one [input, output] matrix per directed edge and apply it to the source."""
        weight = self.edge_net(edge_attr)
        weight = weight.view(-1, self.in_channels, self.out_channels)
        # Keep a detached view for the first-layer energy export.
        self._latest_weight_matrix = weight.detach()
        out = torch.matmul(x_j.unsqueeze(1), weight).squeeze(1)
        return out

    def update(self, aggr_out):
        return aggr_out + self.bias


class ECCRunoffPredictor(BaseModel):
    """Apply the same spatial layers to each day and predict from the flattened window."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        node_in_channels = len(config["data"]["node_features"])
        edge_in_channels = len(config["data"]["edge_features"])
        hidden_channels = config["model"]["hidden_channels"]
        num_layers = config["model"]["num_layers"]
        edge_mlp_hidden = config["model"]["edge_mlp_hidden"]
        dropout_rate = config["model"].get("dropout", 0.3)
        self.time_steps = config["data"].get("time_steps", 1)
        self.ecc_layers = nn.ModuleList()
        self.ecc_layers.append(
            ECCLayer(
                in_channels=node_in_channels,
                out_channels=hidden_channels,
                edge_dim=edge_in_channels,
                edge_mlp_hidden=edge_mlp_hidden,
            )
        )
        for _ in range(num_layers - 1):
            self.ecc_layers.append(
                ECCLayer(
                    in_channels=hidden_channels,
                    out_channels=hidden_channels,
                    edge_dim=edge_in_channels,
                    edge_mlp_hidden=edge_mlp_hidden,
                )
            )
        flatten_dim = hidden_channels * self.time_steps
        self.output_layer = nn.Sequential(
            nn.Linear(flatten_dim, flatten_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(flatten_dim // 2, 1),
        )
        self.hydro_indices = None

    def forward(self, data):
        current_device = next(self.parameters()).device
        x = data.x.to(current_device)
        edge_index = data.edge_index.to(current_device).long()
        edge_attr = data.edge_attr.to(current_device).float()
        num_nodes, time_steps, num_features = x.shape
        if time_steps != self.time_steps:
            raise ValueError(f"Expected {self.time_steps} input steps, received {time_steps}.")
        # Stack the daily graphs in time-major order. Offsets keep the graphs disjoint
        # so an edge never connects observations from different days.
        x_flattened = x.transpose(0, 1).reshape(time_steps * num_nodes, num_features)
        edge_offsets = torch.arange(time_steps, device=current_device).view(-1, 1, 1) * num_nodes
        edge_index_flattened = (
            (edge_index.unsqueeze(0) + edge_offsets).transpose(0, 1).reshape(2, -1)
        )
        edge_attr_flattened = edge_attr.repeat(time_steps, 1)
        x_t = x_flattened
        for layer in self.ecc_layers:
            x_t = layer(x_t, edge_index_flattened, edge_attr_flattened)
            x_t = F.relu(x_t)
        # Restore [nodes, time, hidden] before flattening each node in chronological order.
        spatial_seq = x_t.view(time_steps, num_nodes, -1).transpose(0, 1)
        final_features = spatial_seq.reshape(spatial_seq.shape[0], -1)
        # Meteorological nodes precede hydrological nodes in each graph.
        is_batch = hasattr(data, "batch") and data.batch is not None
        num_meteo = self.config["data"]["meteorological_stations"]
        num_hydro = self.config["data"]["hydrological_stations"]
        nodes_per_graph = num_meteo + num_hydro
        if is_batch:
            batch_tensor = data.batch.to(current_device)
            batch_size = int(batch_tensor.max().item()) + 1
            batch_offsets = torch.arange(batch_size, device=current_device) * nodes_per_graph
            local_hydro_indices = torch.arange(
                num_meteo, num_meteo + num_hydro, device=current_device
            )
            self.hydro_indices = (
                batch_offsets.unsqueeze(1) + local_hydro_indices.unsqueeze(0)
            ).reshape(-1)
        else:
            self.hydro_indices = torch.arange(
                num_meteo, num_meteo + num_hydro, device=current_device, dtype=torch.long
            )
        if self.hydro_indices.numel() > 0:
            max_index = self.hydro_indices.max().item()
            if max_index >= final_features.shape[0]:
                raise ValueError(
                    f"Hydrological node {max_index} is outside the batch of {final_features.shape[0]} nodes. Check station counts and order."
                )
        hydro_x = final_features[self.hydro_indices]
        # The same prediction head is applied to all hydrological stations.
        pred = self.output_layer(hydro_x).squeeze(-1)
        if is_batch:
            pred = pred.view(batch_size, -1)
        return pred
