"""One LSTM predicts next-day streamflow for all hydrological stations jointly."""

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset


def _get_stats_for_col(target_stats, idx):
    if target_stats is None:
        return (0.0, 1.0)
    key = f"hydro_{idx}"
    if isinstance(target_stats, dict) and key in target_stats:
        s = target_stats[key]
    else:
        try:
            s = target_stats[idx]
        except (LookupError, TypeError, ValueError):
            s = None
    if s is None:
        return (0.0, 1.0)
    if isinstance(s, dict):
        mean = float(s.get("mean", 0.0))
        std = float(s.get("std", 1.0))
    else:
        try:
            mean = float(s[0])
            std = float(s[1])
        except (TypeError, ValueError, LookupError, OverflowError):
            mean = 0.0
            std = 1.0
    if std == 0 or np.isnan(std):
        std = 1.0
    return (mean, std)


def inverse_normalize_targets_torch(tensor, target_stats):
    """Restore discharge with the training statistics of each target station."""
    if isinstance(tensor, np.ndarray):
        t = torch.from_numpy(tensor)
    else:
        t = tensor
    t = t.detach().float()
    if t.dim() == 1:
        t = t.view(-1, 1)
    _, C = t.shape
    device = t.device
    means, stds, is_logs = ([], [], [])
    for j in range(C):
        mean, std = _get_stats_for_col(target_stats, j)
        means.append(float(mean))
        stds.append(float(std))
        is_log = False
        if isinstance(target_stats, dict):
            key = f"hydro_{j}"
            if key in target_stats and isinstance(target_stats[key], dict):
                is_log = target_stats[key].get("log_transformed", False)
        is_logs.append(1.0 if is_log else 0.0)
    means_t = torch.tensor(means, device=device, dtype=t.dtype).unsqueeze(0)
    stds_t = torch.tensor(stds, device=device, dtype=t.dtype).unsqueeze(0)
    is_logs_t = torch.tensor(is_logs, device=device, dtype=t.dtype).unsqueeze(0)
    out = t * stds_t + means_t
    if is_logs_t.sum() > 0:
        out_expm1 = torch.expm1(torch.clamp(out, max=15.0))
        out = torch.where(is_logs_t > 0.5, out_expm1, out)
    out = torch.clamp(out, min=0.0)
    return out


class LSTMBaselineDataset(Dataset):
    """Build overlapping windows within a single chronological split."""

    def __init__(self, x_data, y_data, t_mask, time_steps):
        self.x = torch.FloatTensor(x_data)
        self.y = torch.FloatTensor(y_data)
        if isinstance(t_mask, np.ndarray):
            self.t_mask = torch.from_numpy(t_mask).to(torch.bool)
        elif isinstance(t_mask, torch.Tensor):
            self.t_mask = t_mask.to(torch.bool)
        else:
            self.t_mask = torch.tensor(t_mask, dtype=torch.bool)
        self.time_steps = time_steps
        self.num_samples = len(x_data) - time_steps + 1

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        if idx >= self.num_samples:
            raise IndexError("Index out of bounds")
        x_window = self.x[idx : idx + self.time_steps]
        # Preserve time order and flatten only the station and feature axes.
        x_flat = x_window.reshape(self.time_steps, -1)
        # Preprocessing already aligns row t with the observation at t + lead.
        target_idx = idx + self.time_steps - 1
        y_target = self.y[target_idx]
        m_target = self.t_mask[target_idx]
        return (x_flat, y_target, m_target)


class PureLSTMRunoff(nn.Module):
    """Map the last recurrent output to one forecast per hydrological station."""

    def __init__(self, input_size, hidden_size, num_layers, output_size, dropout):
        super(PureLSTMRunoff, self).__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
        )
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        out, _ = self.lstm(x)
        last_out = out[:, -1, :]
        pred = self.fc(last_out)
        return pred


def move_to_device(item, device):
    if isinstance(item, tuple):
        return tuple(move_to_device(x, device) for x in item)
    if isinstance(item, list):
        return [move_to_device(x, device) for x in item]
    if hasattr(item, "to") and (not isinstance(item, np.ndarray)):
        return item.to(device)
    if isinstance(item, np.ndarray):
        if item.dtype == np.bool_:
            return torch.tensor(item, dtype=torch.bool, device=device)
        else:
            return torch.tensor(item, dtype=torch.float, device=device)
    return item
