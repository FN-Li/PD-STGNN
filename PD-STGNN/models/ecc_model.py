"""
Implement PD-STGNN with edge transformations conditioned on physical
attributes, state-dependent message gates and a shared LSTM.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing
from .base_model import BaseModel

class RescaledSigmoid(nn.Module):
    """
    Rescale sigmoid outputs between a configurable lower bound (0.1 by default) and 1.
    """
    def __init__(self, lower=0.1):
        super(RescaledSigmoid, self).__init__()
        self.lower = lower
        self.range = 1.0 - lower
    def forward(self, x):

        return self.lower + self.range * torch.sigmoid(x)


class ECCLayer(MessagePassing):
    """
    Transform source features using physical edge attributes
    and modulate each message with a state-dependent scalar gate.
    """
    def __init__(self, in_channels, out_channels, edge_dim, edge_mlp_hidden, gate_mlp_hidden):
        # Sum gated messages at each target to retain their
        # cumulative effect without dividing by the neighbor count.
        super(ECCLayer, self).__init__(aggr='add')

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.edge_net = nn.Sequential(
            nn.Linear(edge_dim, edge_mlp_hidden[0]),
            nn.ReLU(),
            nn.Linear(edge_mlp_hidden[0], edge_mlp_hidden[1]),
            nn.ReLU(),
            nn.Linear(edge_mlp_hidden[1], in_channels * out_channels)
        )

        gate_input_dim = in_channels * 2 + edge_dim
        self.gate_net = nn.Sequential(

            nn.Linear(gate_input_dim, gate_mlp_hidden[0]),
            nn.ReLU(),
            nn.Linear(gate_mlp_hidden[0], 1),
            RescaledSigmoid()
        )

        self.bias = nn.Parameter(torch.zeros(out_channels))

    def forward(self, x, edge_index, edge_attr):
        """
        Perform message propagation and neighborhood aggregation.
        """
        return self.propagate(edge_index, x=x, edge_attr=edge_attr)

    def message(self, x_i, x_j, edge_attr):
        """Compute the message from source j (x_j) to target i (x_i)."""

        # With fixed model parameters, static edge attributes
        # yield the same transformation matrix at every time step.
        weight = self.edge_net(edge_attr)

        # Each row in the flattened edge list has its own matrix.
        # Shape here is [T * E_batch, in_channels, out_channels].
        weight = weight.view(-1, self.in_channels, self.out_channels)
        
        # Compute each gate from the current source
        # and target features and the edge attributes.
        # Incoming gates can rise or fall together without a sum-to-one constraint.
        # Gate input shape is [T * E_batch, 2 * in_channels + edge_dim].
        gate_input = torch.cat([x_j, x_i, edge_attr], dim=-1)

        gate = self.gate_net(gate_input)
        
        # Treat source features as row vectors and right-multiply
        # by each edge's [in_channels, out_channels] matrix.
        out = torch.matmul(x_j.unsqueeze(1), weight).squeeze(1)
        
        # Cache detached gates and ungated matrices for analysis.
        # Each forward pass overwrites these values.
        self._latest_gate = gate.detach()
        self._latest_weight_matrix = weight.detach()

        return gate * out

    def update(self, aggr_out):

        return aggr_out + self.bias


class ECCRunoffPredictor(BaseModel):
    def __init__(self, config):
        super().__init__()
        self.config = config
        node_in_channels = len(config['data']['node_features'])
        edge_in_channels = len(config['data']['edge_features'])
        hidden_channels = config['model']['hidden_channels']
        num_layers = config['model']['num_layers']
        edge_mlp_hidden = config['model']['edge_mlp_hidden']
        gate_mlp_hidden = config['model']['gate_mlp_hidden']
        lstm_hidden_size = config['model'].get('lstm_hidden_size', hidden_channels)
        dropout_rate = config['model'].get('dropout', 0.3)

        self.ecc_layers = nn.ModuleList()

        self.ecc_layers.append(
            ECCLayer(
                in_channels=node_in_channels, 
                out_channels=hidden_channels, 
                edge_dim=edge_in_channels, 
                edge_mlp_hidden=edge_mlp_hidden, 
                gate_mlp_hidden=gate_mlp_hidden
            )
        )
        
        for _ in range(num_layers - 1):
            self.ecc_layers.append(
                ECCLayer(
                    in_channels=hidden_channels, 
                    out_channels=hidden_channels, 
                    edge_dim=edge_in_channels, 
                    edge_mlp_hidden=edge_mlp_hidden, 
                    gate_mlp_hidden=gate_mlp_hidden
                )
            )

        self.lstm = nn.LSTM(
            input_size=hidden_channels,
            hidden_size=lstm_hidden_size,
            num_layers=1,
            batch_first=True
        )

        self.output_layer = nn.Sequential(
            nn.Linear(lstm_hidden_size, lstm_hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(lstm_hidden_size // 2, 1)
        )

        self.hydro_indices = None

    def forward(self, data):
        """
        Predict standardized log streamflow from data.x of shape
        [total_nodes, time_steps, features]. Return [batch_size, num_hydro]
        for a batch or [num_hydro] for a single unbatched graph.
        """
        current_device = next(self.parameters()).device
        
        # x: [Total_Nodes, Time, Feat]
        x = data.x.to(current_device)
        edge_index = data.edge_index.to(current_device).long()
        edge_attr = data.edge_attr.to(current_device).float()
        num_nodes, time_steps, num_features = x.shape
        
        # Flatten nodes in time-major order. Offset edge indices to
        # keep each time step's graph disconnected from the others.
        x_flattened = x.transpose(0, 1).reshape(time_steps * num_nodes, num_features)

        edge_offsets = torch.arange(time_steps, device=current_device).view(-1, 1, 1) * num_nodes
        edge_index_flattened = (edge_index.unsqueeze(0) + edge_offsets).transpose(0, 1).reshape(2, -1)

        edge_attr_flattened = edge_attr.repeat(time_steps, 1)

        x_t = x_flattened
        for layer in self.ecc_layers:
            x_t = layer(x_t, edge_index_flattened, edge_attr_flattened)
            x_t = F.relu(x_t)
        spatial_seq = x_t.view(time_steps, num_nodes, -1).transpose(0, 1)
        
        # Run the same LSTM on each node's spatial sequence.
        # Select hydrological nodes only after taking the final time step.
        lstm_out, _ = self.lstm(spatial_seq)
        
        final_features = lstm_out[:, -1, :]
        
        is_batch = hasattr(data, 'batch') and data.batch is not None

        num_meteo = self.config['data']['meteorological_stations']
        num_hydro = self.config['data']['hydrological_stations']
        nodes_per_graph = num_meteo + num_hydro
        if is_batch:
            batch_tensor = data.batch.to(current_device)
            batch_size = int(batch_tensor.max().item()) + 1 

            # Each graph lists meteorological nodes first. Offset the local
            # hydrological indices by the graph's position in the batch.
            batch_offsets = torch.arange(batch_size, device=current_device) * nodes_per_graph
            local_hydro_indices = torch.arange(num_meteo, num_meteo + num_hydro, device=current_device)
            self.hydro_indices = (batch_offsets.unsqueeze(1) + local_hydro_indices.unsqueeze(0)).reshape(-1)
        else:
            self.hydro_indices = torch.arange(num_meteo, num_meteo + num_hydro, device=current_device, dtype=torch.long)

        if self.hydro_indices.numel() > 0:
            max_index = self.hydro_indices.max().item()
            if max_index >= final_features.shape[0]:
                raise ValueError(
                    f"Hydrological node index out of bounds. Maximum index {max_index} >= row count {final_features.shape[0]}.\n"
                    f"Check whether the configured station counts ({num_meteo} meteorological + {num_hydro} hydrological = {nodes_per_graph}) "
                    f"match the number of input nodes per graph."
                )

        hydro_x = final_features[self.hydro_indices]

        # The shared head predicts standardized log streamflow for each station.
        # Invert the transformation outside the model.
        pred = self.output_layer(hydro_x).squeeze(-1)

        if is_batch:
            pred = pred.view(batch_size, -1)

        return pred