import torch
import numpy as np

def _prepare_tensors(y_pred, y_true):
    y_pred = torch.as_tensor(y_pred)
    y_true = torch.as_tensor(y_true)
    if y_pred.shape != y_true.shape:
        raise ValueError(f"y_pred.shape {y_pred.shape} != y_true.shape {y_true.shape}")
    return y_pred.to(dtype=torch.float), y_true.to(dtype=torch.float)

# Callers select valid pairs before calling rmse or nse.
# Both functions aggregate all supplied values.
def rmse(y_pred, y_true):
    y_pred, y_true = _prepare_tensors(y_pred, y_true)
    return torch.sqrt(torch.mean((y_pred - y_true) ** 2))

def nse(y_pred, y_true):

    y_pred, y_true = _prepare_tensors(y_pred, y_true)
    mean_obs = torch.mean(y_true)
    numerator = torch.sum((y_true - y_pred) ** 2)
    denominator = torch.sum((y_true - mean_obs) ** 2)

    if torch.isclose(denominator, torch.tensor(0.0, device=denominator.device)):
        return torch.tensor(float('nan'), device=denominator.device)
    return 1.0 - (numerator / denominator)

def calculate_station_specific_nse(preds, trues, masks):
    """
    Compute NSE with each station's own mask. Return NaN for fewer than
    two valid pairs or an observed sum of squared deviations below 1e-8.
    """

    if isinstance(preds, torch.Tensor):
        preds = preds.detach().cpu().numpy()
    if isinstance(trues, torch.Tensor):
        trues = trues.detach().cpu().numpy()
    if isinstance(masks, torch.Tensor):
        masks = masks.detach().cpu().numpy()
    
    masks = masks.astype(bool)
    num_stations = preds.shape[1]
    results = {}

    for i in range(num_stations):
        valid_mask = masks[:, i]

        if valid_mask.sum() < 2:
            results[i] = np.nan
            continue

        p = preds[valid_mask, i]
        t = trues[valid_mask, i]

        denominator = np.sum((t - np.mean(t)) ** 2)
        numerator = np.sum((t - p) ** 2)
        
        if denominator < 1e-8:
            val = np.nan
        else:
            val = 1.0 - (numerator / denominator)
            
        results[i] = val
            
    return results

