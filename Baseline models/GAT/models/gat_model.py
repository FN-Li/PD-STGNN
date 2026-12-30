"""Multi-head graph attention for next-day streamflow forecasting at multiple stations."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv

from .base_model import BaseModel


class GATLayer(nn.Module):
    """Aggregate neighbors with multi-head attention, then normalize and apply ELU and dropout."""

    def __init__(self, in_channels, out_channels, edge_dim, heads=4, dropout_rate=0.2):
        super().__init__()
        # The graph builder supplies self-loops. Do not add or reorder them in GATConv.
        self.conv = GATConv(
            in_channels,
            out_channels,
            heads=heads,
            concat=True,
            dropout=dropout_rate,
            add_self_loops=False,
        )
        self.norm = nn.LayerNorm(out_channels * heads)
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, x, edge_index, edge_attr):
        # Keep edge_attr in the common graph interface. Attention here depends on
        # node features and connectivity only. Store detached values for analysis.
        x_out, (edge_index_out, alpha) = self.conv(x, edge_index, return_attention_weights=True)
        self._latest_alpha = alpha.detach()
        self._latest_edge_index = edge_index_out.detach()
        # All edges share this projection. PyG versions use different field names.
        if hasattr(self.conv, "lin") and self.conv.lin is not None:
            W = self.conv.lin.weight.detach()
        elif hasattr(self.conv, "lin_src") and self.conv.lin_src is not None:
            W = self.conv.lin_src.weight.detach()
        elif hasattr(self.conv, "lin_l") and self.conv.lin_l is not None:
            W = self.conv.lin_l.weight.detach()
        else:
            W = None
        self._latest_W = W
        x = self.norm(x_out)
        x = F.elu(x)
        x = self.dropout(x)
        return x


class GATRunoffPredictor(BaseModel):
    """Apply spatial attention independently to each day and read out the final day."""

    def __init__(self, config):
        super(GATRunoffPredictor, self).__init__()
        self.config = config
        node_in_channels = len(config["data"]["node_features"])
        edge_in_channels = len(config["data"]["edge_features"])
        hidden_channels = config["model"].get("hidden_channels", 64)
        num_layers = config["model"].get("num_layers", 2)
        heads = config["model"].get("heads", 4)
        dropout_rate = config["model"].get("dropout", 0.2)
        self.layers = nn.ModuleList()
        self.layers.append(
            GATLayer(node_in_channels, hidden_channels, edge_in_channels, heads, dropout_rate)
        )
        for _ in range(num_layers - 1):
            self.layers.append(
                GATLayer(
                    hidden_channels * heads, hidden_channels, edge_in_channels, heads, dropout_rate
                )
            )
        self.regressor = nn.Sequential(
            nn.Linear(hidden_channels * heads, 64),
            nn.LeakyReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(64, 1),
        )

    def forward(self, data):
        x, edge_index, edge_attr = (data.x, data.edge_index, data.edge_attr)
        device = x.device
        num_graphs_nodes, num_time_steps, num_features = x.size()
        # Stack daily graphs in time-major order. Node offsets keep each day
        # separate, so attention cannot pass information between days.
        x_flat = x.transpose(0, 1).reshape(num_time_steps * num_graphs_nodes, num_features)
        offsets = torch.arange(num_time_steps, device=device) * num_graphs_nodes
        offsets = offsets.view(1, num_time_steps, 1)
        edge_index_expanded = edge_index.unsqueeze(1).expand(-1, num_time_steps, -1)
        edge_index_time_combined = edge_index_expanded + offsets
        edge_index_time_combined = edge_index_time_combined.reshape(2, -1)
        x_spatial_flat = x_flat
        for layer in self.layers:
            x_spatial_flat = layer(x_spatial_flat, edge_index_time_combined, edge_attr)
        # Restore [nodes, time, features] before selecting the hydrological stations.
        spatial_seq = x_spatial_flat.view(num_time_steps, num_graphs_nodes, -1).transpose(0, 1)
        is_batch = hasattr(data, "batch") and data.batch is not None
        num_meteo = self.config["data"]["meteorological_stations"]
        num_hydro = self.config["data"]["hydrological_stations"]
        nodes_per_graph = num_meteo + num_hydro
        # Each graph lists meteorological stations before hydrological stations.
        if is_batch:
            batch_size = int(data.batch.max().item()) + 1
            batch_offsets = torch.arange(batch_size, device=device) * nodes_per_graph
            local_hydro_indices = torch.arange(num_meteo, num_meteo + num_hydro, device=device)
            hydro_indices = (batch_offsets.unsqueeze(1) + local_hydro_indices.unsqueeze(0)).view(-1)
        else:
            hydro_indices = torch.arange(num_meteo, num_meteo + num_hydro, device=device)
        hydro_spatial_seq = spatial_seq[hydro_indices]
        # The shared prediction head reads only the final day. Keep all days in
        # the forward pass to preserve the original dropout draws during training.
        last_time_features = hydro_spatial_seq[:, -1, :]
        out = self.regressor(last_time_features)
        if is_batch:
            return out.view(-1, num_hydro)
        else:
            return out.view(1, num_hydro)
