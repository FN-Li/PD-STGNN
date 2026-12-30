"""
Train or load PD-STGNN for multi-station streamflow forecasting.
Evaluate forecasts and export test metrics and diagnostics.
"""

import os
import random
import torch
import yaml
import time
from gradient_recorder import GradientRecorder
from torch.utils.data import DataLoader
from models.ecc_model import ECCRunoffPredictor
from dataset.runoff_dataset import RunoffDataset
from dataset.graph_builder import HydroGraphBuilder
from utils.metrics import rmse, nse, calculate_station_specific_nse
from utils.logger import get_logger
import numpy as np
import datetime
import pandas as pd

_MAIN_ALREADY_RUN = False

_DATA_VALIDATION_PRINTED = False

try:
    from torch_geometric.data import Batch
except ImportError:
    print("Install PyTorch Geometric by running 'pip install torch-geometric'.")

def setup_seed(seed=42):
    import os, random, numpy as np, torch
    os.environ['PYTHONHASHSEED'] = str(seed)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    # Request deterministic algorithms on CUDA for reproducibility.
    # Keep this setting fixed across timing comparisons.
    USE_DETERMINISTIC = True 

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

        if USE_DETERMINISTIC:
            os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            torch.use_deterministic_algorithms(True)
            print("Strict deterministic algorithms are enabled for reproducibility. Training may be considerably slower.")
        else:
            torch.backends.cudnn.deterministic = False
            torch.backends.cudnn.benchmark = True
            torch.use_deterministic_algorithms(False)
            print("Deterministic algorithms are disabled. cuDNN benchmarking is enabled.")

def load_config(config_path):
    if not os.path.isabs(config_path):
        config_path = os.path.join(os.path.dirname(__file__), config_path)
    with open(config_path, encoding='utf-8') as f:
        return yaml.safe_load(f)

def load_data(data_path, mode='train'):
    logger = get_logger()
    
    node_features = np.load(f"{data_path}/{mode}_node_features.npy")
    targets = np.load(f"{data_path}/{mode}_targets.npy")
    feature_mask = np.load(f"{data_path}/{mode}_feature_mask.npy")

    try:
        target_mask = np.load(f"{data_path}/{mode}_target_mask.npy")
    except FileNotFoundError:
        target_mask = None
        logger.warning(f"Target mask file not found for the {mode} set.")

    try:
        dates = np.load(f"{data_path}/{mode}_dates.npy", allow_pickle=True)
    except FileNotFoundError:
        dates = None
        logger.warning(f"Date file not found for the {mode} set.")
    
    return node_features, targets, feature_mask, target_mask, dates

def load_site_coordinates(data_path):

    meteo_coords = np.load(f"{data_path}/meteo_coords.npy").tolist()
    hydro_coords = np.load(f"{data_path}/hydro_coords.npy").tolist()
    
    try:
        meteo_station_ids = np.load(f"{data_path}/meteo_station_ids.npy").tolist()
        hydro_station_ids = np.load(f"{data_path}/hydro_station_ids.npy").tolist()
    except FileNotFoundError:
        # Fallback IDs start at M000 and H000. Check them against the topology tables.
        meteo_station_ids = [f"M{i:03d}" for i in range(len(meteo_coords))]
        hydro_station_ids = [f"H{i:03d}" for i in range(len(hydro_coords))]
        logger = get_logger()
        logger.warning("Station ID file not found. Using default station IDs.")
    
    return meteo_coords, hydro_coords, meteo_station_ids, hydro_station_ids

def _get_stats_for_col(target_stats, idx):
    if target_stats is None:
        return 0.0, 1.0
    if isinstance(target_stats, dict):
        key = f"hydro_{idx}"
        if key in target_stats:
            s = target_stats[key]
        else:
            try:
                s = target_stats[idx]
            except Exception:
                s = None
    else:
        try:
            s = target_stats[idx]
        except Exception:
            s = None
    if s is None:
        return 0.0, 1.0
    if isinstance(s, dict):
        mean = float(s.get('mean', 0.0))
        std = float(s.get('std', 1.0))
    else:
        try:
            mean = float(s[0])
            std = float(s[1])
        except Exception:
            mean = 0.0
            std = 1.0
    if std == 0 or np.isnan(std):
        std = 1.0
    return mean, std

def inverse_normalize_targets(normalized_targets, target_stats):
    """
    Undo each station's target scaling. For log-transformed targets,
    clip the log values before expm1 and set negative streamflow to zero.
    """
    if isinstance(normalized_targets, torch.Tensor):
        arr = normalized_targets.detach().cpu().numpy()
    else:
        arr = np.asarray(normalized_targets)
    orig_ndim = arr.ndim
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    out = np.empty_like(arr, dtype=float)
    C = arr.shape[1]
    for j in range(C):
        mean, std = _get_stats_for_col(target_stats, j)

        restored = arr[:, j] * std + mean

        is_log = False
        if isinstance(target_stats, dict):
            key = f"hydro_{j}"
            if key in target_stats and isinstance(target_stats[key], dict):
                is_log = target_stats[key].get('log_transformed', False)
        
        if is_log:
            restored = np.expm1(np.clip(restored, -10, 15)) 
        restored = np.maximum(restored, 0.0)
            
        out[:, j] = restored

    if orig_ndim == 1:
        if out.shape[0] == 1:
            return out.reshape(-1)
        return out.ravel()
    return out

def inverse_normalize_targets_torch(tensor, target_stats):
    if isinstance(tensor, np.ndarray):
        t = torch.from_numpy(tensor)
    else:
        t = tensor

    t = t.detach().float()
    
    if t.dim() == 1:
        t = t.view(-1, 1)
        
    N, C = t.shape
    device = t.device
    
    means, stds, is_logs = [], [], []
    for j in range(C):
        mean, std = _get_stats_for_col(target_stats, j)
        means.append(float(mean))
        stds.append(float(std))
        
        is_log = False
        if isinstance(target_stats, dict):
            key = f"hydro_{j}"
            if key in target_stats and isinstance(target_stats[key], dict):
                is_log = target_stats[key].get('log_transformed', False)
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

def move_to_device(item, device):
    if isinstance(item, tuple):
        return tuple(move_to_device(x, device) for x in item)
    if isinstance(item, list):
        return [move_to_device(x, device) for x in item]
    if hasattr(item, "to") and not isinstance(item, np.ndarray):
        return item.to(device)

    if isinstance(item, np.ndarray):
        if item.dtype == np.bool_:
            return torch.tensor(item, dtype=torch.bool, device=device)
        else:
            return torch.tensor(item, dtype=torch.float, device=device)
    return item


def calculate_test_flow_metrics(
        predictions,
        observations,
        masks,
        station_ids,
        low_percentile=5.0,
        high_percentile=95.0):
    """
    Define flow categories from each station's valid test observations and keep
    predictions paired by time. Compute RMSE by station, then average across stations.
    """
    pred = np.asarray(predictions, dtype=np.float64)
    obs = np.asarray(observations, dtype=np.float64)
    mask_array = np.asarray(masks)

    if pred.ndim != 2 or pred.shape != obs.shape:
        raise ValueError(
            "predictions and observations must be two-dimensional arrays with identical shapes."
        )
    if mask_array.shape != obs.shape:
        raise ValueError("masks must have the same shape as observations.")
    if len(station_ids) != obs.shape[1]:
        raise ValueError("The number of station IDs must match the number of data columns.")
    if not np.all((mask_array == 0) | (mask_array == 1)):
        raise ValueError("masks must contain only 0 and 1 or False and True.")
    if not (0 < low_percentile < high_percentile < 100):
        raise ValueError("Percentiles must satisfy 0 < low < high < 100.")
    valid_mask = mask_array.astype(bool)
    metric_columns = [
        "Low_RMSE",
        "Mid_RMSE",
        "High_RMSE",
    ]
    rows = []
    for j, station_id in enumerate(station_ids):
        valid_j = valid_mask[:, j] & np.isfinite(obs[:, j])
        o = obs[valid_j, j]
        p = pred[valid_j, j]

        if not np.all(np.isfinite(p)):
            raise ValueError(
                f"Station {station_id} has NaN or infinite predictions for valid test samples. "
                "Check the predictions before proceeding."
            )
        if np.any(o < 0) or np.any(p < 0):
            raise ValueError(
                f"Negative streamflow detected at station {station_id}. Check the inverse transformation and input scale."
            )

        n = o.size
        row = {
            "Station": str(station_id),
            "N_valid": int(n),
            "N_masked_nonfinite_obs": int(
                np.sum(valid_mask[:, j] & ~np.isfinite(obs[:, j]))
            ),
            "P05_threshold": np.nan,
            "P95_threshold": np.nan,
            "N_low": 0,
            "N_mid": 0,
            "N_high": 0,
        }
        row.update({name: np.nan for name in metric_columns})
        notes = []

        if n == 0:
            row["Notes"] = "No valid test samples."
            rows.append(row)
            continue
        low_threshold, high_threshold = np.percentile(
            o, [low_percentile, high_percentile]
        )

        row["P05_threshold"] = float(low_threshold)
        row["P95_threshold"] = float(high_threshold)

        # Include ties at the lower and upper thresholds in low and high flow,
        # respectively. If both thresholds coincide,
        # leave RMSE undefined for all three categories.
        if low_threshold >= high_threshold:
            notes.append(
                "Flow categories are undefined because P5 and P95 coincide. "
                "RMSE remains NaN for all three categories."
            )
        else:
            low_sel = o <= low_threshold
            mid_sel = (o > low_threshold) & (o < high_threshold)
            high_sel = o >= high_threshold

            row["N_low"] = int(low_sel.sum())
            row["N_mid"] = int(mid_sel.sum())
            row["N_high"] = int(high_sel.sum())

            for prefix, selected in [
                    ("Low", low_sel),
                    ("Mid", mid_sel),
                    ("High", high_sel)]:

                if np.any(selected):
                    error = p[selected] - o[selected]

                    row[f"{prefix}_RMSE"] = float(
                        np.sqrt(np.mean(error ** 2))
                    )

                    if not np.isfinite(row[f"{prefix}_RMSE"]):
                        raise ValueError(
                            f"Non-finite RMSE for station {station_id} in the {prefix} flow category."
                        )

                else:
                    notes.append(
                        f"No samples in the {prefix} flow category. RMSE remains NaN."
                    )

        row["Notes"] = "; ".join(notes) if notes else "OK"
        rows.append(row)

    station_df = pd.DataFrame(rows)

    # Calculate the arithmetic mean of station-specific RMSE
    summary_rows = []

    for name in metric_columns:

        values = station_df[name].to_numpy(dtype=float)
        finite_values = values[np.isfinite(values)]

        summary_rows.append({
            "Metric": name,
            "Station_mean": (
                float(np.mean(finite_values))
                if finite_values.size else np.nan
            ),
            "N_valid_stations": int(finite_values.size),
            "N_total_stations": int(obs.shape[1]),
            "Unit": "m3/s",
        })

    summary_df = pd.DataFrame(summary_rows)

    return station_df, summary_df

def main():
    """Load the prepared data, train or restore the model, and evaluate test forecasts."""
    global _MAIN_ALREADY_RUN
    if _MAIN_ALREADY_RUN:
        return
    _MAIN_ALREADY_RUN = True

    config = load_config('config/default.yaml')

    logger = get_logger()
    target_stats = None

    best_model_state_dict = None
    best_model_path = None
    best_train_rmse_orig = None
    best_train_nse_orig = None
    best_val_rmse_orig = None
    best_val_nse_orig = None
    best_train_nse_norm = None
    best_train_rmse_norm = None
    best_val_nse_norm = None
    best_val_rmse_norm = None
    best_epoch = None

    logger.info("Starting PD-STGNN streamflow forecasting.")

    use_gpu = config['train'].get('use_gpu', True)
    device = torch.device('cuda' if use_gpu and torch.cuda.is_available() else 'cpu')

    data_path = config['data']['data_path']
    meteo_coords, hydro_coords, meteo_station_ids, hydro_station_ids = load_site_coordinates(data_path)
    logger.info(f"   Meteorological stations = {len(meteo_coords)}")
    logger.info(f"   Hydrological stations = {len(hydro_coords)}")
    graph_cfg = config["data"]

    graph_builder = HydroGraphBuilder(
        meteo_coords=meteo_coords,
        hydro_coords=hydro_coords,
        meteo_station_ids=meteo_station_ids,
        hydro_station_ids=hydro_station_ids,
        add_self_loops=graph_cfg["add_self_loops"],
        meteo_topology_file=graph_cfg["meteo_topology_file"],
        hydro_topology_file=graph_cfg["hydro_topology_file"],
        distance_normalization_km=graph_cfg["distance_normalization_km"],
        edge_features=graph_cfg["edge_features"]
    )
    # Export a diagnostic copy of the directed edges and their attributes.
    # Training uses the graph builder directly.
    graph_builder.export_edge_table("results/debug_edge_table.csv")

    logger.info(f"Loading data from {data_path}")

    train_node_features, train_targets, train_feature_mask, train_target_mask, train_dates = load_data(data_path, 'train')
    train_dataset = RunoffDataset(config, graph_builder, train_node_features, train_targets, train_feature_mask, train_target_mask, train_dates) 
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['train']['batch_size'],
        shuffle=True,
        num_workers=4,
        pin_memory=torch.cuda.is_available(),
        collate_fn=train_dataset.collate_fn
    )

    val_node_features, val_targets, val_feature_mask, val_target_mask, val_dates = load_data(data_path, 'val')
    val_dataset = RunoffDataset(config, graph_builder, val_node_features, val_targets, val_feature_mask, val_target_mask, val_dates)
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['train']['batch_size'],
        shuffle=False,
        num_workers=4,
        pin_memory=torch.cuda.is_available(),
        collate_fn=val_dataset.collate_fn
    )

    test_node_features, test_targets, test_feature_mask, test_target_mask, test_dates = load_data(data_path, 'test')
    test_dataset = RunoffDataset(config, graph_builder, test_node_features, test_targets, test_feature_mask, test_target_mask, test_dates)
    test_loader = DataLoader(
        test_dataset,
        batch_size=config['train']['batch_size'],
        shuffle=False,
        num_workers=4,
        pin_memory=torch.cuda.is_available(),
        collate_fn=test_dataset.collate_fn
    )

    global _DATA_VALIDATION_PRINTED
    if not _DATA_VALIDATION_PRINTED:
        logger.info(f"   Training node feature shape = {train_node_features.shape}")
        logger.info(f"   Fraction of valid training feature entries = {train_feature_mask.sum() / train_feature_mask.size:.4f}")
        logger.info(f"   Fraction of valid training targets = {train_target_mask.sum() / train_target_mask.size:.4f}")
        for k in range(train_node_features.shape[2]):
            valid_data = train_node_features[train_feature_mask[:, :, k], k]
            if len(valid_data) == 0:
                logger.error(f"All training values are missing for feature {k}.")
            else:
                logger.info(f"   Feature {k} | Fraction of valid entries = {len(valid_data) / (train_node_features.shape[0] * train_node_features.shape[1]):.4f}")
        if np.all(np.isnan(train_targets)):
            logger.error("All training targets are NaN.")
        else:
            logger.info(f"   Training target range = [{train_targets.min():.4f}, {train_targets.max():.4f}]")
            logger.info(f"   Mean training target = {np.nanmean(train_targets):.4f}")
        _DATA_VALIDATION_PRINTED = True
        try:
            target_stats = np.load(f"{data_path}/target_stats.npy", allow_pickle=True).item()
            if target_stats is not None:
                logger.info("=" * 65)
                logger.info("Training set statistics for target standardization")
                logger.info("   Station-specific means and standard deviations of log1p(streamflow)")
                logger.info("-" * 65)
                logger.info(f"{'Station':<10} | {'Mean (LogSpace)':<18} | {'Std (LogSpace)':<18} | {'IsLog'}")
                logger.info("-" * 65)
                hydro_keys = sorted([k for k in target_stats.keys() if k.startswith('hydro_')], 
                                    key=lambda x: int(x.split('_')[1]))
                
                for key in hydro_keys:
                    stats = target_stats[key]
                    st_idx = int(key.split('_')[1])
                    st_name = hydro_station_ids[st_idx] if 'hydro_station_ids' in locals() else f"H{st_idx+1}"
                    
                    mean_val = stats.get('mean', 0.0)
                    std_val = stats.get('std', 1.0)
                    is_log = stats.get('log_transformed', False)
                    
                    logger.info(f"{st_name:<10} | {mean_val:<18.4f} | {std_val:<18.4f} | {str(is_log)}")
                logger.info("=" * 65)

        except FileNotFoundError:
            target_stats = None
            logger.warning("Standardization file not found. Training and validation metrics on the original scale are unavailable.")

    if target_stats is None:
        raise ValueError(
            "Target standardization statistics are missing. Check the preprocessed data."
        )

    if train_targets.shape != train_target_mask.shape:
        raise ValueError(
            f"Training targets and their mask have different shapes. "
            f"targets={train_targets.shape}, "
            f"mask={train_target_mask.shape}"
        )

    model = ECCRunoffPredictor(config).to(device)
    logger.info(f"Model initialized with {sum(p.numel() for p in model.parameters()):,} parameters.")
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config['train']['learning_rate'],
        weight_decay=config['train']['weight_decay']
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, 
        mode='max', 
        factor=0.8,
        patience=30,
        min_lr=1e-6
    )

    # Initialize the mean squared error loss
    criterion = torch.nn.MSELoss(reduction='none').to(device)
    logger.info("Loss function: Mean Squared Error (MSE)")

    model.train()
    max_norm = float(config.get('train', {}).get('max_grad_norm', 5.0))
    
    best_score = -float('inf')
    patience_counter = 0

    logger.info("Training target statistics (standardized scale)")
    logger.info(f"   min(norm): {np.nanmin(train_targets):.4f}  max(norm): {np.nanmax(train_targets):.4f}  mean(norm): {np.nanmean(train_targets):.4f}  std(norm): {np.nanstd(train_targets):.4f}")

    if target_stats is not None:
        try:
            train_targets_orig = inverse_normalize_targets(train_targets, target_stats)
            logger.info("Training target statistics (original scale)")
            logger.info(f"   min(orig): {np.nanmin(train_targets_orig):.4f}  max(orig): {np.nanmax(train_targets_orig):.4f}  mean(orig): {np.nanmean(train_targets_orig):.4f}  std(orig): {np.nanstd(train_targets_orig):.4f}")
        except Exception:
            logger.exception("Failed to restore training targets to the original streamflow scale.")

    # Set to True to skip training and load weights from CHECKPOINT_PATH.
    # Match the configuration, station order and scaling statistics to the training run.
    PREDICT_ONLY = False
    CHECKPOINT_PATH = 'checkpoints/ecc_runoff_best_20260924_154804.pth'
    
    if PREDICT_ONLY:
        logger.info(f"Prediction mode. Skipping training and loading {CHECKPOINT_PATH}")
        ckpt = torch.load(CHECKPOINT_PATH, map_location=device)

        best_model_state_dict = ckpt['model_state_dict']
        last_epoch = ckpt.get('best_epoch', 0)
        config['train']['epochs'] = 0
    # ==========================================================

    logger.info(f"Starting training for up to {config['train']['epochs']} epochs.")

    # Disable gradient recording for timing runs. Enable it in a separate run to
    # summarize batch gradient RMS values without adding that overhead to the benchmark.
    ENABLE_GRADIENT_RECORDING = True

    epoch_metrics_history = []

    cumulative_time_s = 0.0

    training_run_id = datetime.datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    def synchronize_for_timing():
        if device.type == "cuda":
            torch.cuda.synchronize(device)
    grad_recorder = None

    if (
        ENABLE_GRADIENT_RECORDING
        and not PREDICT_ONLY
        and config['train']['epochs'] > 0
    ):
        grad_recorder = GradientRecorder(
            model=model,
            config=config,
            model_label="PD-STGNN",
            root="results"
        )

        logger.info(
            f"Gradient RMS output directory = {grad_recorder.output_dir}"
        )
        logger.info(
            f"Gradient RMS parameter groups = {list(grad_recorder.groups)}"
        )

    logger.info(
        f"Gradient recording is "
        f"{'enabled' if grad_recorder is not None else 'disabled'}."
    )

    for epoch in range(config['train']['epochs']):
        learning_rate_used = float(
            optimizer.param_groups[0]['lr']
        )
        synchronize_for_timing()
        train_start_time = time.perf_counter()
        total_sse = 0.0
        total_weight_sum = 0.0

        train_preds_full = []
        train_trues_full = []
        train_masks_full = []
        
        for batch_data in train_loader:
            if len(batch_data) == 3:
                data, y_true, y_mask = batch_data
            else:
                data, y_true = batch_data

                y_mask = torch.ones_like(y_true, dtype=torch.bool)

            data, y_true, y_mask = move_to_device((data, y_true, y_mask), device)

            y_pred = model(data)
            # Ensure consistency between predictions, targets and masks
            assert y_pred.shape == y_true.shape, f"shape mismatch pred {y_pred.shape} vs true {y_true.shape}"
            assert y_mask.shape == y_true.shape, f"mask shape mismatch {y_mask.shape} vs true {y_true.shape}"

            y_mask = y_mask.to(torch.bool)
            mask_f = y_mask.to(dtype=y_pred.dtype)  # [B,S]

            # Compute squared errors on the station-standardized log scale.
            # Average over all valid sample-station pairs in this batch.
            per_elem = criterion(y_pred, y_true)
            per_elem = per_elem * mask_f

            batch_sse_t = per_elem.sum()
            weighted_count = mask_f.sum()

            if weighted_count > 0:
                loss = batch_sse_t / (weighted_count + 1e-8)

                total_sse += float(batch_sse_t.detach().cpu().item())
                total_weight_sum += float(weighted_count.detach().cpu().item())
            else:
                loss = torch.tensor(0.0, device=device, requires_grad=True)
            
            optimizer.zero_grad()

            loss.backward()

            # Record loss gradients after backpropagation
            # and before gradient clipping and the optimizer step.
            if grad_recorder is not None:
                grad_recorder.capture(
                    epoch=epoch + 1,
                    loss=float(loss.detach().item()),
                    valid_targets=int(
                        weighted_count.detach().item()
                    )
                )

            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm
            )

            # Update model parameters
            optimizer.step()
            train_preds_full.append(y_pred.detach().cpu())
            train_trues_full.append(y_true.detach().cpu())
            train_masks_full.append(y_mask.detach().cpu())

            del y_pred, loss, batch_sse_t, per_elem
        if total_weight_sum > 0:
            avg_loss = total_sse / (total_weight_sum + 1e-8)
        else:
            avg_loss = 0.0

        if len(train_preds_full) > 0:
            all_train_preds = torch.cat(train_preds_full, dim=0)
            all_train_trues = torch.cat(train_trues_full, dim=0)
            all_train_masks = torch.cat(train_masks_full, dim=0).bool()
            flat_preds = all_train_preds[all_train_masks]
            flat_trues = all_train_trues[all_train_masks]
            avg_nse = nse(flat_preds, flat_trues).item()
            avg_rmse = rmse(flat_preds, flat_trues).item()

            if target_stats is not None:
                denorm_preds = inverse_normalize_targets_torch(all_train_preds, target_stats)
                denorm_trues = inverse_normalize_targets_torch(all_train_trues, target_stats)
                flat_denorm_preds = denorm_preds[all_train_masks]
                flat_denorm_trues = denorm_trues[all_train_masks]
                avg_nse_orig = nse(flat_denorm_preds, flat_denorm_trues).item()
                avg_rmse_orig = rmse(flat_denorm_preds, flat_denorm_trues).item()

                if epoch % config['train']['log_interval'] == 0:
                    station_nses = calculate_station_specific_nse(denorm_preds, denorm_trues, all_train_masks)
                    nse_str = " | ".join([f"H{k+1}: {v:.3f}" for k, v in station_nses.items()])
                    logger.info(f"   [Train Detail] {nse_str}")
            else:
                avg_rmse_orig = None
                avg_nse_orig = None
        else:
            avg_loss = 0.0
            avg_rmse = 0.0
            avg_nse = 0.0
            avg_rmse_orig = None
            avg_nse_orig = None 

        synchronize_for_timing()
        train_end_time = time.perf_counter()

        train_time_s = train_end_time - train_start_time

        val_start_time = train_end_time

        model.eval()
        val_sse = 0.0
        val_count = 0
        val_rmse = 0.0
        val_nse = 0.0
        val_preds_full = []
        val_trues_full = []
        val_masks_full = []
        
        with torch.no_grad():
            for batch_idx, batch_data in enumerate(val_loader):
                if len(batch_data) == 3:
                    data, y_true, y_mask = batch_data
                else:
                    data, y_true = batch_data
                    y_mask = torch.ones_like(y_true, dtype=torch.bool)

                data, y_true, y_mask = move_to_device((data, y_true, y_mask), device)
                y_pred = model(data)

                assert y_pred.shape == y_true.shape
                assert y_mask.shape == y_true.shape
                y_mask = y_mask.to(torch.bool)
                mask_f = y_mask.to(dtype=y_pred.dtype)
                sq_err_v = (y_pred - y_true) ** 2
                batch_sse_v = (sq_err_v * mask_f).sum()
                n_valid_v = int(mask_f.sum().item())
                if n_valid_v > 0:
                    val_sse += float(batch_sse_v.detach().cpu().item())
                    val_count += n_valid_v
                    val_preds_full.append(y_pred.detach().cpu())
                    val_trues_full.append(y_true.detach().cpu())
                    val_masks_full.append(y_mask.detach().cpu())
        if len(val_preds_full) > 0:
            all_val_preds = torch.cat(val_preds_full, dim=0)
            all_val_trues = torch.cat(val_trues_full, dim=0)
            all_val_masks = torch.cat(val_masks_full, dim=0).bool()

            flat_val_preds = all_val_preds[all_val_masks]
            flat_val_trues = all_val_trues[all_val_masks]
            val_nse = nse(flat_val_preds, flat_val_trues).item()
            val_rmse = rmse(flat_val_preds, flat_val_trues).item()
            val_loss = val_sse / val_count if val_count > 0 else 0.0

            if target_stats is not None:
                denorm_val_preds = inverse_normalize_targets_torch(all_val_preds, target_stats)
                denorm_val_trues = inverse_normalize_targets_torch(all_val_trues, target_stats)
                flat_denorm_val_preds = denorm_val_preds[all_val_masks]
                flat_denorm_val_trues = denorm_val_trues[all_val_masks]
                avg_val_nse_orig = nse(flat_denorm_val_preds, flat_denorm_val_trues).item()
                avg_val_rmse_orig = rmse(flat_denorm_val_preds, flat_denorm_val_trues).item()
                if epoch % config['train']['log_interval'] == 0:
                    val_station_nses = calculate_station_specific_nse(denorm_val_preds, denorm_val_trues, all_val_masks)
                    nse_str = " | ".join([f"H{k+1}: {v:.3f}" for k, v in val_station_nses.items()])
                    logger.info(f"   [Val Detail]   {nse_str}")
            else:
                avg_val_rmse_orig = None
                avg_val_nse_orig = None

        synchronize_for_timing()
        val_end_time = time.perf_counter()

        val_time_s = val_end_time - val_start_time
        
        # Accumulate training and validation time, including their metric calculations.
        # Model selection, checkpointing and file export fall outside these intervals.
        epoch_time_s = train_time_s + val_time_s

        cumulative_time_s += epoch_time_s
        
        # The scheduler monitors pooled validation NSE on the standardized scale.
        # Early stopping and checkpoint selection use the score computed below.
        metric_to_monitor = val_nse
        scheduler.step(metric_to_monitor)

        model.train()
        last_epoch = epoch

        if epoch % config['train']['log_interval'] == 0:

            train_msg = (
                f"Epoch {epoch} | Train Loss: {avg_loss:.4f}"
                f" | NSE(norm): {avg_nse:.4f}"
                f" | RMSE(norm): {avg_rmse:.4f}"
            )

            if avg_rmse_orig is not None:
                train_msg += (
                    f" | NSE(orig): {avg_nse_orig:.4f}"
                    f" | RMSE(orig): {avg_rmse_orig:.4f}"
                )

            logger.info(train_msg)

            val_msg = (
                f"Epoch {epoch} | Val Loss: {val_loss:.4f}"
                f" | NSE(norm): {val_nse:.4f}"
                f" | RMSE(norm): {val_rmse:.4f}"
            )

            if avg_val_rmse_orig is not None:
                val_msg += (
                    f" | NSE(orig): {avg_val_nse_orig:.4f}"
                    f" | RMSE(orig): {avg_val_rmse_orig:.4f}"
                )

            logger.info(val_msg)
        
        avg_station_nse = None
        min_station_nse = None

        if avg_val_nse_orig is not None:
            val_station_nses = calculate_station_specific_nse(denorm_val_preds, denorm_val_trues, all_val_masks)
            
            # For early stopping and model selection, weight the mean station NSE by 0.6
            # and the minimum by 0.4 on the original scale. A NaN station NSE propagates
            # through the mean and prevents this epoch from improving the best score.
            nse_values = list(val_station_nses.values())
            avg_station_nse = sum(nse_values) / len(nse_values)
            min_station_nse = min(nse_values)
            current_score = 0.4 * min_station_nse + 0.6 * avg_station_nse
            score_name = "Combined_NSE(orig)"
            
        else:
            current_score = val_nse
            score_name = "NSE(norm)"

        epoch_metrics_history.append({
            "Epoch": epoch + 1,
            "Train_Loss": float(avg_loss),
            "Val_Loss": float(val_loss),
            "Val_NSE_Original": (
                float(avg_val_nse_orig)
                if avg_val_nse_orig is not None
                else None
            ),

            "Val_Mean_Station_NSE_Original": (
                float(avg_station_nse)
                if avg_station_nse is not None
                else None
            ),
            "Val_Min_Station_NSE_Original": (
                float(min_station_nse)
                if min_station_nse is not None
                else None
            ),

            "Selection_Score": float(current_score),
            "Selection_Metric": score_name,
            "Train_Time_s": float(train_time_s),
            "Val_Time_s": float(val_time_s),
            "Epoch_Time_s": float(epoch_time_s),
            "Cumulative_Time_min": float(
                cumulative_time_s / 60.0
            ),

            "Learning_Rate": learning_rate_used,

            "Gradient_Recording_Enabled": (
                grad_recorder is not None
            )
        })

        if grad_recorder is not None:
            grad_recorder.finish_epoch(
                epoch=epoch + 1
            )

        # Compare the current score with the best validation score
        if current_score > best_score:
            best_score = current_score
            patience_counter = 0
            
            # Clone the selected weights before later updates.
            # The checkpoint stores a zero-based epoch index,
            # while the metrics workbook and gradient table start at one.
            best_model_state_dict = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
            best_train_nse_norm = avg_nse
            best_train_rmse_norm = avg_rmse
            best_val_nse_norm = val_nse
            best_val_rmse_norm = val_rmse

            if 'avg_rmse_orig' in locals():
                best_train_rmse_orig = avg_rmse_orig
                best_train_nse_orig = avg_nse_orig

            if 'avg_val_rmse_orig' in locals():
                best_val_rmse_orig = avg_val_rmse_orig
                best_val_nse_orig = avg_val_nse_orig
        else:
            patience_counter += 1
            if patience_counter >= config['train']['early_stopping_patience']:
                logger.info(f"Early stopping after {config['train']['early_stopping_patience']} consecutive epochs without improvement in {score_name}.")
                logger.info(f"   Best {score_name} = {best_score:.4f}")

                if 'all_train_preds' in locals(): del all_train_preds
                if 'all_val_preds' in locals(): del all_val_preds
                import gc; gc.collect(); torch.cuda.empty_cache()
                break

        if 'all_train_preds' in locals(): del all_train_preds, all_train_trues, all_train_masks
        if 'flat_preds' in locals(): del flat_preds, flat_trues
        if 'denorm_preds' in locals(): del denorm_preds, denorm_trues
        if 'flat_denorm_preds' in locals(): del flat_denorm_preds, flat_denorm_trues
        
        if 'all_val_preds' in locals(): del all_val_preds, all_val_trues, all_val_masks
        if 'flat_val_preds' in locals(): del flat_val_preds, flat_val_trues
        if 'denorm_val_preds' in locals(): del denorm_val_preds, denorm_val_trues
        if 'flat_denorm_val_preds' in locals(): del flat_denorm_val_preds, flat_denorm_val_trues
        
        if 'train_preds_full' in locals(): del train_preds_full, train_trues_full, train_masks_full
        if 'val_preds_full' in locals(): del val_preds_full, val_trues_full, val_masks_full
        
        import gc
        gc.collect()
        torch.cuda.empty_cache()

    if epoch_metrics_history:
        metrics_df = pd.DataFrame(epoch_metrics_history)
        if best_epoch is not None:
            best_epoch_for_excel = int(best_epoch) + 1

            metrics_df["Is_Best_Epoch"] = (
                metrics_df["Epoch"] == best_epoch_for_excel
            ).astype(int)
        else:
            metrics_df["Is_Best_Epoch"] = 0

        column_order = [
            "Epoch",
            "Train_Loss",
            "Val_Loss",
            "Val_NSE_Original",
            "Val_Mean_Station_NSE_Original",
            "Val_Min_Station_NSE_Original",
            "Selection_Score",
            "Selection_Metric",
            "Train_Time_s",
            "Val_Time_s",
            "Epoch_Time_s",
            "Cumulative_Time_min",
            "Learning_Rate",
            "Is_Best_Epoch",
            "Gradient_Recording_Enabled"
        ]

        metrics_df = metrics_df[column_order]

        timing_save_dir = os.path.join(
            "results",
            "training_efficiency"
        )
        os.makedirs(timing_save_dir, exist_ok=True)

        output_stem = (
            f"PD-STGNN_epoch_metrics_{training_run_id}"
        )

        # Save epoch-level metrics and computational time
        metrics_excel_path = os.path.join(
            timing_save_dir,
            output_stem + ".xlsx"
        )

        metrics_df.to_excel(
            metrics_excel_path,
            index=False,
            sheet_name="Epoch_Metrics",
            engine="openpyxl"
        )

        logger.info(
            f"Saved per-epoch metrics and timing to {metrics_excel_path}"
        )

        logger.info(
            f"Cumulative training and validation time = "
            f"{cumulative_time_s / 60.0:.2f} min"
        )
        logger.info(
            f"Mean training and validation time per epoch = "
            f"{metrics_df['Epoch_Time_s'].mean():.2f} s"
        )

        best_rows = metrics_df.loc[
            metrics_df["Is_Best_Epoch"] == 1
        ]

        if not best_rows.empty:
            best_row = best_rows.iloc[0]

            logger.info(
                f"Best epoch (one-based) = "
                f"{int(best_row['Epoch'])} | "
                f"Cumulative training and validation time through this epoch = "
                f"{best_row['Cumulative_Time_min']:.2f} min"
            )

    if not PREDICT_ONLY:
        logger.info(f"Training complete. Epochs completed = {last_epoch + 1}")
        try:
            if 'avg_rmse_orig' in locals() and avg_rmse_orig is not None:
                logger.info(f"   Final training metrics (standardized) | Loss = {avg_loss:.4f} | RMSE = {avg_rmse:.4f} | NSE = {avg_nse:.4f}")
                logger.info(f"   Final training metrics (original scale) | RMSE = {avg_rmse_orig:.4f} | NSE = {avg_nse_orig:.4f}")
            else:
                logger.info(f"   Final training metrics | Loss = {avg_loss:.4f} | RMSE = {avg_rmse:.4f} | NSE = {avg_nse:.4f}")

            if 'avg_val_rmse_orig' in locals() and avg_val_rmse_orig is not None:
                logger.info(f"   Final validation metrics (standardized) | Loss = {val_loss:.4f} | RMSE = {val_rmse:.4f} | NSE = {val_nse:.4f}")
                logger.info(f"   Final validation metrics (original scale) | RMSE = {avg_val_rmse_orig:.4f} | NSE = {avg_val_nse_orig:.4f}")
            else:
                logger.info(f"   Final validation metrics | Loss = {val_loss:.4f} | RMSE = {val_rmse:.4f} | NSE = {val_nse:.4f}")
        except Exception:
            logger.exception("Failed to log the final metrics.")
        if best_model_state_dict is not None:
            os.makedirs('checkpoints', exist_ok=True)
            best_model_path = f'checkpoints/ecc_runoff_best_{datetime.datetime.now().strftime("%Y%m%d_%H%M%S")}.pth'
            ckpt = {
                'model_state_dict': best_model_state_dict,
                'config': config,
                'best_epoch': best_epoch,
                'best_selection_score': float(best_score),
                'best_train_rmse_orig': best_train_rmse_orig,
                'best_train_nse_orig': best_train_nse_orig,
                'best_val_rmse_orig': best_val_rmse_orig,
                'best_val_nse_orig': best_val_nse_orig
            }
            torch.save(ckpt, best_model_path)
            logger.info(f"Saved the best model and its metadata to {best_model_path}")
            log_msg = f"   Metrics for the saved model (zero-based epoch index = {best_epoch})"

            if best_val_rmse_orig is not None:
                log_msg += f"\n      [Original scale] Train NSE={best_train_nse_orig:.4f} | Val NSE={best_val_nse_orig:.4f} | Train RMSE={best_train_rmse_orig:.4f} | Val RMSE={best_val_rmse_orig:.4f}"

            if best_train_nse_norm is not None:
                log_msg += f"\n      [Standardized scale] Train NSE={best_train_nse_norm:.4f} | Val NSE={best_val_nse_norm:.4f} | Train RMSE={best_train_rmse_norm:.4f} | Val RMSE={best_val_rmse_norm:.4f}"
        
            logger.info(log_msg)

    # Load the selected or supplied weights when available.
    # If no state was saved, testing proceeds with the model's current weights.
    if best_model_state_dict is not None:
        model.load_state_dict(best_model_state_dict)
        model.to(device)

        if best_val_nse_orig is not None:
            logger.info(
                f"Loaded the best model from epoch {best_epoch + 1} for final testing."
            )

            logger.info(
                f"Overall validation NSE = {best_val_nse_orig:.4f}"
            )

            logger.info(
                f"Composite validation NSE = {best_score:.4f}"
            )

        else:
            logger.info(
                "Loaded model weights for final testing."
            )
            
    import gc
    gc.collect()
    torch.cuda.empty_cache()

    model.eval()

    test_sse = 0.0
    test_count = 0

    all_predictions = []
    all_targets = []
    all_masks = []

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    # Time the test loop, including batch loading, device transfers, forward passes,
    # CPU copies and masked error accumulation. Inversion and export follow the timer.
    inference_start = time.perf_counter()
    
    with torch.no_grad():
        # Iterate over the test dataset
        for batch_data in test_loader:

            if len(batch_data) == 3:
                data, y_true, y_mask = batch_data

            elif len(batch_data) == 2:
                data, y_true = batch_data
                y_mask = torch.ones_like(
                    y_true,
                    dtype=torch.bool
                )

            else:
                raise ValueError(
                    "Each test batch must contain two or three elements."
                )

            data, y_true, y_mask = move_to_device((data, y_true, y_mask), device)
            y_pred = model(data)

            all_predictions.append(y_pred.cpu().numpy())
            all_targets.append(y_true.cpu().numpy())
            all_masks.append(y_mask.cpu().numpy())

            assert y_pred.shape == y_true.shape
            assert y_mask.shape == y_true.shape
            y_mask = y_mask.to(torch.bool)
            mask_f = y_mask.to(dtype=y_pred.dtype)
            sq_err_t = (y_pred - y_true) ** 2
            batch_sse_t = (sq_err_t * mask_f).sum()
            n_valid_t = int(mask_f.sum().item())
            if n_valid_t > 0:
                test_sse += float(batch_sse_t.detach().cpu().item())
                test_count += n_valid_t
        
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        inference_end = time.perf_counter()
        test_inference_time = inference_end - inference_start
    all_predictions = np.concatenate(all_predictions, axis=0)
    all_targets = np.concatenate(all_targets, axis=0)
    all_masks = np.concatenate(all_masks, axis=0)
    all_masks = all_masks.astype(bool)

    if test_dates is not None:
        try:
            all_dates_list = list(test_dates)
        except Exception:
            all_dates_list = [str(x) for x in test_dates]

    else:
        all_dates_list = [
            f"Sample_{i}" for i in range(len(all_predictions))
        ]

    if len(all_dates_list) != all_predictions.shape[0]:
        logger.warning(f"Date count ({len(all_dates_list)}) differs from prediction count ({all_predictions.shape[0]}). Aligning dates.")

        offset = 0
        try:
            ts = config.get('data', {}).get('time_steps', 1)
            offset = max(0, int(ts) - 1)
        except Exception:
            pass

        if len(all_dates_list) > all_predictions.shape[0]:
            if offset > 0 and (len(all_dates_list) - offset) == all_predictions.shape[0]:
                logger.info(f"   With time_steps={ts}, skipping the first {offset} dates.")
                all_dates_list = all_dates_list[offset:]
            else:
                diff = len(all_dates_list) - all_predictions.shape[0]
                logger.info(f"   Skipping the first {diff} dates to match the prediction count.")
                all_dates_list = all_dates_list[diff:]

        elif len(all_dates_list) < all_predictions.shape[0]:
            raise ValueError(
                f"Too few test dates for the predictions. "
                f"dates={len(all_dates_list)}, "
                f"predictions={all_predictions.shape[0]}"
            )

    def _fmt_date(x):
        try:
            ts = pd.to_datetime(x)
            return f"{ts.year}/{ts.month}/{ts.day}"
        except Exception:
            return str(x).split()[0].replace('-', '/')

    all_dates_list = [_fmt_date(d) for d in all_dates_list]

    logger.info(f"Dates processed. Count = {len(all_dates_list)} | First date = {all_dates_list[0] if all_dates_list else 'N/A'}")

    if target_stats is not None:
        original_predictions = inverse_normalize_targets(all_predictions, target_stats)
        original_targets = inverse_normalize_targets(all_targets, target_stats)

        logger.info(f"Restored predictions to the original streamflow scale.")
        logger.info(f"   Predicted streamflow range = [{original_predictions.min():.4f}, {original_predictions.max():.4f}]")
        logger.info(f"   Observed streamflow range = [{original_targets.min():.4f}, {original_targets.max():.4f}]")
    else:
        original_predictions = all_predictions
        original_targets = all_targets

    # Pool all valid station-time pairs on the original streamflow scale for overall
    # NSE and RMSE. Stations with more valid samples contribute more pairs.
    valid_mask = all_masks

    valid_pred = original_predictions[valid_mask]
    valid_true = original_targets[valid_mask]

    if valid_pred.size == 0:
        raise ValueError(
            "Cannot compute NSE or RMSE because the test set contains no valid observations."
        )

    test_rmse_orig = float(
        np.sqrt(
            np.mean((valid_pred - valid_true) ** 2)
        )
    )

    test_nse_orig = nse(
        torch.tensor(valid_pred),
        torch.tensor(valid_true)
    ).item()

    logger.info(
        f"Test NSE(orig): {test_nse_orig:.4f}"
        f" | Test RMSE(orig): {test_rmse_orig:.4f} m³/s"
    )

    if target_stats is not None:
        test_station_nses = calculate_station_specific_nse(original_predictions, original_targets, all_masks)
        logger.info("-" * 60)
        logger.info("Test NSE by hydrological station (original scale)")
        for k, v in test_station_nses.items():
            station_name = hydro_station_ids[k] if 'hydro_station_ids' in locals() else f"H{k+1}"
            logger.info(f"   Station {station_name} | NSE = {v:.4f}")
        logger.info("-" * 60)
        logger.info("Test RMSE by hydrological station (original scale, m^3/s)")

        for j in range(original_targets.shape[1]):
            station_name = (
                hydro_station_ids[j]
                if "hydro_station_ids" in locals()
                else f"H{j + 1}"
            )

            valid_j = all_masks[:, j].astype(bool)

            p_j = np.asarray(
                original_predictions[valid_j, j],
                dtype=np.float64,
            )
            o_j = np.asarray(
                original_targets[valid_j, j],
                dtype=np.float64,
            )

            if o_j.size == 0:
                station_rmse = np.nan
            else:
                if not (
                    np.all(np.isfinite(p_j))
                    and np.all(np.isfinite(o_j))
                ):
                    raise ValueError(
                        f"Station {station_name} has NaN or infinite values in test samples marked as valid. "
                        "RMSE cannot be computed reliably."
                    )

                station_rmse = float(
                    np.sqrt(np.mean((p_j - o_j) ** 2))
                )

            logger.info(
                f"   Station {station_name} | "
                f"RMSE = {station_rmse:.4f} m^3/s | "
                f"N_valid = {o_j.size}"
            )

        logger.info("-" * 60)

    num_hydro_stations = original_predictions.shape[1]

    # Date is the forecast issue date t, the last input day.
    # For one-day-ahead forecasts, predicted and observed
    # streamflow both refer to t + 1. Use only pairs marked valid.
    column_names = ['Date']
    for i in range(num_hydro_stations):
        column_names.extend([f'H{i+1}_Predicted', f'H{i+1}_Observed', f'H{i+1}_Absolute_Error', f'H{i+1}_Valid'])

    excel_data = []
    for i in range(len(original_predictions)):
        row = [all_dates_list[i]]
        for j in range(num_hydro_stations):
            pred_val = original_predictions[i, j]
            true_val = original_targets[i, j]
            error = abs(pred_val - true_val)
            is_valid = all_masks[i, j]
            row.extend([pred_val, true_val, error, is_valid])
        excel_data.append(row)

    df = pd.DataFrame(excel_data, columns=column_names)

    if 'best_model_path' in locals() and best_model_path is not None:
        import re
        match = re.search(r'(\d{8}_\d{6})', os.path.basename(best_model_path))
        if match and not PREDICT_ONLY:
            timestamp = match.group(1)
            excel_filename = f'test_results_{timestamp}.xlsx'
        else:
            excel_filename = f'test_results_predict_{datetime.datetime.now().strftime("%Y%m%d_%H%M%S")}.xlsx'
    else:
        excel_filename = f'test_results_predict_{datetime.datetime.now().strftime("%Y%m%d_%H%M%S")}.xlsx'

    os.makedirs('results', exist_ok=True)
    excel_path = f'results/{excel_filename}'
    df.to_excel(excel_path, index=False)

    logger.info(f"Saved test results to {excel_path}")
    logger.info(f"   Predictions cover {len(all_predictions)} time steps.")


    num_test_samples = len(all_predictions)
    avg_time_per_sample = (
        test_inference_time / num_test_samples
    )
    logger.info(
        f"Test-set inference time: "
        f"{test_inference_time:.4f} s "
        f"({num_test_samples} samples, "
        f"{avg_time_per_sample * 1000:.4f} ms/sample)"
    )

    # Calculate RMSE under different flow conditions
    if target_stats is None:
        logger.warning(
            "Cannot verify the original streamflow scale because target_stats is unavailable. "
            "Skipping test RMSE by flow category."
        )
    else:
        flow_station_df, flow_summary_df = calculate_test_flow_metrics(
            predictions=original_predictions,
            observations=original_targets,
            masks=all_masks,
            station_ids=hydro_station_ids,
            low_percentile=5.0,
            high_percentile=95.0,
        )

        flow_settings_df = pd.DataFrame([
            {
                "Item": "Data scope",
                "Setting": "Test set only. Streamflow is on the original scale after inverse transformation (m^3/s).",
            },
            {
                "Item": "Valid samples",
                "Setting": (
                    "The target mask must be true and the observation must be finite. "
                    "A NaN or infinite prediction for a valid observation raises an error."
                ),
            },
            {
                "Item": "Low flow",
                "Setting": "Observed streamflow is at or below the station's 5th percentile (P5) in the test set.",
            },
            {
                "Item": "Medium flow",
                "Setting": (
                    "Observed streamflow is strictly between the station's test set P5 and P95. "
                    "If P5 equals P95, RMSE is NaN for all three categories."
                ),
            },
            {
                "Item": "High flow",
                "Setting": "Observed streamflow is at or above the station's 95th percentile (P95) in the test set.",
            },
            {
                "Item": "Percentile method",
                "Setting": (
                    "np.percentile uses its default linear interpolation. "
                    "All observations tied at a threshold are included in the corresponding low or high flow category."
                ),
            },
            {
                "Item": "Time alignment",
                "Setting": (
                    "Use the dates selected from observed streamflow to find the corresponding predictions. "
                    "Do not sort predictions independently."
                ),
            },
            {
                "Item": "Station_mean",
                "Setting": "Compute the arithmetic mean of station-level RMSE values without pooling samples across stations.",
            },
            {
                "Item": "Undefined metrics",
                "Setting": (
                    "Undefined values are stored as NaN, appear blank in Excel and are excluded from the mean. "
                    "N_valid_stations gives the number of stations included."
                ),
            },
        ])

        flow_metrics_path = (
            os.path.splitext(excel_path)[0] + "_flow_metrics.xlsx"
        )

        with pd.ExcelWriter(flow_metrics_path) as writer:
            flow_station_df.to_excel(
                writer,
                sheet_name="Per_station",
                index=False,
            )

            flow_summary_df.to_excel(
                writer,
                sheet_name="Station_mean",
                index=False,
            )

            flow_settings_df.to_excel(
                writer,
                sheet_name="Settings",
                index=False,
            )

        logger.info("=" * 70)
        logger.info("Test RMSE by flow category and station")
        logger.info(
            "\n" + flow_station_df[
                [
                    "Station",
                    "N_valid",
                    "N_low",
                    "N_mid",
                    "N_high",
                    "Low_RMSE",
                    "Mid_RMSE",
                    "High_RMSE",
                ]
            ].to_string(index=False, float_format=lambda x: f"{x:.4f}")
        )

        logger.info("Test RMSE by flow category averaged across stations")
        logger.info(
            "\n" + flow_summary_df.to_string(
                index=False, float_format=lambda x: f"{x:.4f}"
            )
        )
        for _, flow_row in flow_station_df.iterrows():
            if flow_row["Notes"] != "OK":
                logger.warning(
                    f"{flow_row['Station']}: {flow_row['Notes']}"
                )
            if flow_row["N_masked_nonfinite_obs"] > 0:
                logger.warning(
                    f"Station {flow_row['Station']} | "
                    f"Excluded {flow_row['N_masked_nonfinite_obs']} observations marked as valid "
                    "because they were NaN or infinite."
                )

        logger.info(f"Saved test RMSE by flow category to {flow_metrics_path}")
        logger.info("=" * 70)

    # Export first-layer DGCF gates and the squared Frobenius norms
    # of the corresponding ungated ECC transformation matrices.

    # Filter the analysis by the last input date of each window,
    # inclusive of both endpoints. Test metrics use the full test set.
    start_date = "2024-01-01"
    end_date = "2024-12-31"

    print(f"\n[Model analysis] Extracting gating coefficients and ECC matrix energies for input dates from {start_date} to {end_date}.")

    # Date represents the input day used to calculate DGCF, not the forecast day.
    time_steps = int(test_dataset.time_steps)
    raw_dates = getattr(test_dataset, 'dates', None)
    if raw_dates is None:
        raw_dates = test_dates  # unshifted test_dates.npy from prepare_data.py
    input_dates = pd.DatetimeIndex(pd.to_datetime(raw_dates))
    if len(input_dates) != len(test_dataset.node_features_list):
        raise ValueError("The number of dates must match the number of daily test node feature arrays. Use unshifted test_dates.")
    if input_dates.hasnans or not input_dates.is_monotonic_increasing or not input_dates.is_unique:
        raise ValueError("Input dates must be valid, strictly increasing and unique.")
    if time_steps < 1 or len(test_dataset) < 1:
        raise ValueError("The test set is too short to form an input window.")

    # Dataset[idx] uses features[idx : idx + time_steps].
    window_end_positions = np.arange(len(test_dataset)) + time_steps - 1
    gate_dates = input_dates[window_end_positions]
    mask = (gate_dates >= pd.Timestamp(start_date)) & (gate_dates <= pd.Timestamp(end_date))
    target_indices = np.flatnonzero(mask).tolist()
    target_date_strs = gate_dates[mask].strftime('%Y-%m-%d').tolist()

    if not target_indices:
        print("No input window ends within the requested date range.")
    else:
        feat_dim = len(config['data']['node_features'])
        hidden_dim = config['model']['hidden_channels']
        station_ids = list(meteo_station_ids) + list(hydro_station_ids)

        gate_records = []
        pure_energy_records = []

        model.eval()

        with torch.no_grad():

            for idx, date_str in zip(target_indices, target_date_strs):
                graph_data = test_dataset[idx][0]
                batch_data = Batch.from_data_list([graph_data])
                batch_data = move_to_device(batch_data, device)
                _ = model(batch_data)

                # Read the first ECC layer and retain the gate for each edge at the last
                # input step. Gate dates refer to the corresponding input observations.
                layer = model.ecc_layers[0]

                T = int(batch_data.x.shape[1])
                E = int(batch_data.edge_index.shape[1])

                gates_all = layer._latest_gate
                if T != time_steps or gates_all.shape != (T * E, 1):
                    raise ValueError(
                        f"Unexpected DGCF gating coefficient shape = {gates_all.shape}"
                    )

                gates = gates_all.reshape(
                    T, E
                )[-1].cpu().numpy()

                edges = batch_data.edge_index.cpu().t().tolist()

                for e, (src, tgt) in enumerate(edges):

                    gate_records.append([
                        date_str,
                        station_ids[src],
                        station_ids[tgt],
                        float(gates[e])
                    ])

                # With fixed weights and edge attributes,
                # the first layer's ungated matrices are constant across dates.
                # Export the squared Frobenius norm once per edge.
                if idx == target_indices[0]:
                    pure_all = layer._latest_weight_matrix

                    if pure_all.shape != (T * E, feat_dim, hidden_dim):
                        raise ValueError(
                            f"Unexpected ECC transformation matrix shape = {pure_all.shape}"
                        )

                    matrices = pure_all.reshape(
                        T, E, feat_dim, hidden_dim
                    )[-1].cpu().numpy()

                    for e, (src, tgt) in enumerate(edges):

                        energy = float(
                            np.linalg.norm(
                                matrices[e],
                                ord='fro'
                            ) ** 2
                        )

                        pure_energy_records.append([
                            station_ids[src],
                            station_ids[tgt],
                            energy
                        ])

        os.makedirs('results/Analysis', exist_ok=True)
        cols = ['Date', 'Source_Node', 'Target_Node']
        pd.DataFrame(
            gate_records,
            columns=cols + ['Gate_Value']
        ).to_excel(
            'results/Analysis/1.DGCF_Gate.xlsx',
            index=False
        )

        pd.DataFrame(
            pure_energy_records,
            columns=[
                'Source_Node',
                'Target_Node',
                'Pure_Matrix_Fro_Energy'
            ]
        ).to_excel(
            'results/Analysis/2.Pure_ECC_Matrix_Frobenius_Energy.xlsx',
            index=False
        )

        print("Saved DGCF gating coefficients and the Frobenius energies of ECC transformation matrices to results/Analysis.")

if __name__ == "__main__":
    setup_seed(42)
    main()