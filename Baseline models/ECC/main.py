"""Train the ECC baseline or evaluate saved weights on the chronological test split."""

import argparse
import datetime
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from dataset.graph_builder import HydroGraphBuilder
from dataset.runoff_dataset import RunoffDataset
from gradient_recorder import GradientRecorder
from models.ecc_model import ECCRunoffPredictor
from torch.utils.data import DataLoader
from torch_geometric.data import Batch
from utils.logger import get_logger
from utils.metrics import calculate_station_specific_nse, nse, rmse


# Defaults from the ECC experiment. The command-line options override these settings.
# Set PREDICT_ONLY to False to train when running this file from an IDE.
PREDICT_ONLY = False
CHECKPOINT_PATH = "checkpoints/ecc_runoff_best_20260907_220130.pth"
# Keep this off when measuring training time. Enable it for a separate gradient run.
ENABLE_GRADIENT_RECORDING = False


def setup_seed(seed=42):
    """Seed Python, NumPy and PyTorch with the settings used for the ECC experiments."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    USE_DETERMINISTIC = True
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        if USE_DETERMINISTIC:
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            torch.use_deterministic_algorithms(True)
            print(
                "Strict deterministic algorithms are enabled for reproducibility. Training may be considerably slower."
            )
        else:
            torch.backends.cudnn.deterministic = False
            torch.backends.cudnn.benchmark = True
            torch.use_deterministic_algorithms(False)
            print("Deterministic algorithms are disabled. cuDNN benchmarking is enabled.")


def load_config(config_path):
    if not os.path.isabs(config_path):
        config_path = os.path.join(os.path.dirname(__file__), config_path)
    with open(config_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_data(data_path, mode="train"):
    """Load one chronological split. The saved dates refer to inputs."""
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
    return (node_features, targets, feature_mask, target_mask, dates)


def load_site_coordinates(data_path):
    meteo_coords = np.load(f"{data_path}/meteo_coords.npy").tolist()
    hydro_coords = np.load(f"{data_path}/hydro_coords.npy").tolist()
    try:
        meteo_station_ids = np.load(f"{data_path}/meteo_station_ids.npy").tolist()
        hydro_station_ids = np.load(f"{data_path}/hydro_station_ids.npy").tolist()
    except FileNotFoundError:
        meteo_station_ids = [f"M{i:03d}" for i in range(len(meteo_coords))]
        hydro_station_ids = [f"H{i:03d}" for i in range(len(hydro_coords))]
        logger = get_logger()
        logger.warning("Station ID file not found. Using default station IDs.")
    return (meteo_coords, hydro_coords, meteo_station_ids, hydro_station_ids)


def _get_stats_for_col(target_stats, idx):
    """Read the training mean and standard deviation for a target station."""
    if target_stats is None:
        return (0.0, 1.0)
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
        return (0.0, 1.0)
    if isinstance(s, dict):
        mean = float(s.get("mean", 0.0))
        std = float(s.get("std", 1.0))
    else:
        try:
            mean = float(s[0])
            std = float(s[1])
        except Exception:
            mean = 0.0
            std = 1.0
    if std == 0 or np.isnan(std):
        std = 1.0
    return (mean, std)


def inverse_normalize_targets(normalized_targets, target_stats):
    """Restore test outputs to discharge with the original NumPy clipping limits."""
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
                is_log = target_stats[key].get("log_transformed", False)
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
    """Restore station-wise discharge for reporting and model selection during training."""
    if isinstance(tensor, np.ndarray):
        t = torch.from_numpy(tensor)
    else:
        t = tensor
    t = t.detach().float()
    if t.dim() == 1:
        t = t.view(-1, 1)
    N, C = t.shape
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


def move_to_device(item, device):
    """Move graph objects, targets and masks together while retaining Boolean masks."""
    if isinstance(item, tuple):
        return tuple((move_to_device(x, device) for x in item))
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


def export_edge_energy(
    model, test_dataset, test_dates, meteo_station_ids, hydro_station_ids, device, logger
):
    """Export the squared Frobenius norm of each first-layer matrix once per edge."""
    # The study selected windows by their last input day, including both date bounds.
    start_date = "2024-01-01"
    end_date = "2024-12-31"
    raw_dates = getattr(test_dataset, "dates", None)
    if raw_dates is None:
        raw_dates = test_dates
    if raw_dates is None:
        raise ValueError("Test input dates are required for the ECC analysis.")
    dates = pd.DatetimeIndex(pd.to_datetime(raw_dates))
    if len(dates) != len(test_dataset.node_features_list):
        raise ValueError("Expected one date for each row of test node features.")
    if dates.hasnans or not dates.is_monotonic_increasing or not dates.is_unique:
        raise ValueError("Input dates must be valid, ordered and unique.")
    steps = int(test_dataset.time_steps)
    if steps < 1 or len(test_dataset) < 1:
        raise ValueError("The test split is too short to form an input window.")
    positions = np.arange(len(test_dataset)) + steps - 1
    if positions[-1] >= len(dates):
        raise ValueError("A test window falls outside the input calendar.")
    issue_dates = dates[positions]
    start, end = pd.Timestamp(start_date), pd.Timestamp(end_date)
    if start > end:
        raise ValueError("start_date must be on or before end_date.")
    indices = np.flatnonzero((issue_dates >= start) & (issue_dates <= end))
    if not indices.size:
        logger.info("No test window ends in the analysis period. Skipping the edge energy export.")
        return

    # The trained edge MLP receives static attributes. One window is sufficient.
    # Keep the original single-window forward pass and last-step slice for numerical parity.
    station_ids = list(meteo_station_ids) + list(hydro_station_ids)
    if (
        len(meteo_station_ids) != model.config["data"]["meteorological_stations"]
        or len(hydro_station_ids) != model.config["data"]["hydrological_stations"]
    ):
        raise ValueError("Station counts do not match the configuration.")
    layer = model.ecc_layers[0]
    model.eval()
    with torch.no_grad():
        sample = test_dataset[int(indices[0])]
        graph = sample[0] if isinstance(sample, (tuple, list)) else sample
        batch = move_to_device(Batch.from_data_list([graph]), device)
        if tuple(batch.x.shape) != (len(station_ids), steps, layer.in_channels):
            raise ValueError("Unexpected node, time or input feature dimensions.")
        model(batch)
        weights = layer._latest_weight_matrix
        n_edges = int(batch.edge_index.shape[1])
        shape = (steps * n_edges, layer.in_channels, layer.out_channels)
        if tuple(weights.shape) != shape:
            raise ValueError(f"Expected ECC matrices of shape {shape}, got {tuple(weights.shape)}.")
        matrices = (
            weights.detach()
            .reshape(steps, n_edges, layer.in_channels, layer.out_channels)[-1]
            .cpu()
            .numpy()
        )
        if not np.isfinite(matrices).all():
            raise ValueError("The first-layer matrices contain NaN or infinite values.")
        edges = batch.edge_index.cpu().numpy()
        rows = []
        for idx in range(n_edges):
            src, dst = int(edges[0, idx]), int(edges[1, idx])
            if not 0 <= src < len(station_ids) or not 0 <= dst < len(station_ids):
                raise ValueError("Edge index outside the station list.")
            energy = float(np.linalg.norm(matrices[idx], ord="fro") ** 2)
            rows.append([station_ids[src], station_ids[dst], energy])
    output = Path("results/Analysis/ECC/6.Pure_ECC_Matrix_Frobenius_Energy.xlsx")
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["Source_Node", "Target_Node", "Pure_Matrix_Fro_Energy"]).to_excel(
        output, index=False
    )
    logger.info("Saved first-layer Frobenius energies for %d edges to %s", n_edges, output)


def align_issue_dates(all_dates_collected, test_dates, all_predictions, config):
    """Use window end dates as forecast issue dates, without applying the lead twice."""
    if len(all_dates_collected) > 0:
        all_dates_list = all_dates_collected
    elif test_dates is not None:
        try:
            all_dates_list = list(test_dates)
        except Exception:
            all_dates_list = [str(x) for x in test_dates]
    else:
        all_dates_list = [f"Sample_{i}" for i in range(len(all_predictions))]
    if len(all_dates_list) != all_predictions.shape[0]:
        offset = 0
        try:
            ts = config.get("data", {}).get("time_steps", 1)
            offset = max(0, int(ts) - 1)
        except Exception:
            pass
        if len(all_dates_list) > all_predictions.shape[0]:
            if offset > 0 and len(all_dates_list) - offset == all_predictions.shape[0]:
                all_dates_list = all_dates_list[offset:]
            else:
                diff = len(all_dates_list) - all_predictions.shape[0]
                all_dates_list = all_dates_list[diff:]
        elif len(all_dates_list) < all_predictions.shape[0]:
            pad = all_predictions.shape[0] - len(all_dates_list)
            last = all_dates_list[-1] if len(all_dates_list) > 0 else "Unknown"
            all_dates_list = all_dates_list + [last] * pad

    def _fmt_date(x):
        try:
            ts = pd.to_datetime(x)
            return f"{ts.year}/{ts.month}/{ts.day}"
        except Exception:
            return str(x).split()[0].replace("-", "/")

    return [_fmt_date(d) for d in all_dates_list]


def export_epoch_metrics(
    epoch_metrics_history, best_epoch, training_run_id, cumulative_time_s, logger
):
    """Write one training record per epoch. The workbook uses one-based epochs."""
    if epoch_metrics_history:
        metrics_df = pd.DataFrame(epoch_metrics_history)
        if best_epoch is not None:
            best_epoch_for_excel = int(best_epoch) + 1
            metrics_df["Is_Best_Epoch"] = (metrics_df["Epoch"] == best_epoch_for_excel).astype(int)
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
            "Gradient_Recording_Enabled",
        ]
        metrics_df = metrics_df[column_order]
        timing_save_dir = os.path.join("results", "training_efficiency")
        os.makedirs(timing_save_dir, exist_ok=True)
        output_stem = f"ECC_Traditional_epoch_metrics_{training_run_id}"
        metrics_excel_path = os.path.join(timing_save_dir, output_stem + ".xlsx")
        metrics_df.to_excel(
            metrics_excel_path, index=False, sheet_name="Epoch_Metrics", engine="openpyxl"
        )
        logger.info(f"Saved per-epoch metrics and timing to {metrics_excel_path}")
        logger.info(f"Cumulative training and validation time = {cumulative_time_s / 60.0:.2f} min")
        logger.info(
            f"Mean training and validation time per epoch = {metrics_df['Epoch_Time_s'].mean():.2f} s"
        )
        best_rows = metrics_df.loc[metrics_df["Is_Best_Epoch"] == 1]
        if not best_rows.empty:
            best_row = best_rows.iloc[0]
            logger.info(
                f"Best epoch (one-based) = {int(best_row['Epoch'])} | Cumulative training and validation time through this epoch = {best_row['Cumulative_Time_min']:.2f} min"
            )


def export_predictions(
    original_predictions,
    original_targets,
    all_masks,
    all_dates_list,
    best_model_path,
    predict_only,
    logger,
):
    """Pair forecasts and observations for the same target day under the issue date."""
    num_hydro_stations = original_predictions.shape[1]
    # With consecutive daily inputs and lead 1, Date is day t. Both the forecast
    # and observed streamflow refer to t + 1. Ignore pairs marked invalid.
    column_names = ["Date"]
    for i in range(num_hydro_stations):
        column_names.extend(
            [
                f"H{i + 1}_Predicted",
                f"H{i + 1}_Observed",
                f"H{i + 1}_Absolute_Error",
                f"H{i + 1}_Valid",
            ]
        )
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
    if best_model_path is not None:
        import re

        match = re.search("(\\d{8}_\\d{6})", os.path.basename(best_model_path))
        if match and (not predict_only):
            timestamp = match.group(1)
            excel_filename = f"test_results_{timestamp}.xlsx"
        else:
            excel_filename = (
                f"test_results_predict_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
            )
    else:
        excel_filename = (
            f"test_results_predict_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
        )
    os.makedirs("results", exist_ok=True)
    excel_path = f"results/{excel_filename}"
    df.to_excel(excel_path, index=False)
    logger.info(f"Saved test results to {excel_path}")
    logger.info(f"   Predictions cover {len(original_predictions)} time steps.")


def main(checkpoint=None, record_gradients=False):
    """Fit the study model or evaluate a supplied checkpoint with the same data pipeline."""
    config = load_config("config/default.yaml")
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
    logger.info("Starting ECC streamflow forecasting.")
    use_gpu = config["train"].get("use_gpu", True)
    device = torch.device("cuda" if use_gpu and torch.cuda.is_available() else "cpu")
    data_path = config["data"]["data_path"]
    meteo_coords, hydro_coords, meteo_station_ids, hydro_station_ids = load_site_coordinates(
        data_path
    )
    logger.info(f"   Meteorological stations = {len(meteo_coords)}")
    logger.info(f"   Hydrological stations = {len(hydro_coords)}")
    meteo_to_hydro_mode = config["data"].get("meteo_to_hydro_connection", "distance_elevation")
    meteo_max_distance_km = config["data"].get("meteo_max_distance_km", 50.0)
    meteo_topology_file = config["data"].get("meteo_topology_file", None)
    hydro_to_hydro_mode = config["data"].get("hydro_to_hydro_connection", "distance_elevation")
    hydro_max_distance_km = config["data"].get("hydro_max_distance_km", 200.0)
    hydro_topology_file = config["data"].get("hydro_topology_file", None)
    add_self_loops = config["data"].get("add_self_loops", True)
    graph_builder = HydroGraphBuilder(
        meteo_coords=meteo_coords,
        hydro_coords=hydro_coords,
        meteo_station_ids=meteo_station_ids,
        hydro_station_ids=hydro_station_ids,
        add_self_loops=add_self_loops,
        meteo_to_hydro_mode=meteo_to_hydro_mode,
        meteo_max_distance_km=meteo_max_distance_km,
        meteo_topology_file=meteo_topology_file,
        hydro_to_hydro_mode=hydro_to_hydro_mode,
        hydro_max_distance_km=hydro_max_distance_km,
        hydro_topology_file=hydro_topology_file,
        edge_features=config["data"].get("edge_features", None),
    )
    graph_builder.export_edge_table("results/debug_edge_table.csv")
    logger.info(f"Loading data from {data_path}")
    train_node_features, train_targets, train_feature_mask, train_target_mask, train_dates = (
        load_data(data_path, "train")
    )
    train_dataset = RunoffDataset(
        config,
        graph_builder,
        train_node_features,
        train_targets,
        train_feature_mask,
        train_target_mask,
        train_dates,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=config["train"]["batch_size"],
        shuffle=True,
        num_workers=4,
        pin_memory=torch.cuda.is_available(),
        collate_fn=train_dataset.collate_fn,
    )
    val_node_features, val_targets, val_feature_mask, val_target_mask, val_dates = load_data(
        data_path, "val"
    )
    val_dataset = RunoffDataset(
        config,
        graph_builder,
        val_node_features,
        val_targets,
        val_feature_mask,
        val_target_mask,
        val_dates,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config["train"]["batch_size"],
        shuffle=False,
        num_workers=4,
        pin_memory=torch.cuda.is_available(),
        collate_fn=val_dataset.collate_fn,
    )
    test_node_features, test_targets, test_feature_mask, test_target_mask, test_dates = load_data(
        data_path, "test"
    )
    test_dataset = RunoffDataset(
        config,
        graph_builder,
        test_node_features,
        test_targets,
        test_feature_mask,
        test_target_mask,
        test_dates,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=config["train"]["batch_size"],
        shuffle=False,
        num_workers=4,
        pin_memory=torch.cuda.is_available(),
        collate_fn=test_dataset.collate_fn,
    )

    logger.info(
        "Training features: %s. Valid training targets: %.2f%%.",
        train_node_features.shape,
        100 * train_target_mask.mean() if train_target_mask is not None else 100,
    )
    try:
        target_stats = np.load(f"{data_path}/target_stats.npy", allow_pickle=True).item()
    except FileNotFoundError:
        target_stats = None
        logger.warning("Missing target statistics. Only standardized predictions are available.")
    model = ECCRunoffPredictor(config).to(device)
    logger.info(
        f"Model initialized with {sum((p.numel() for p in model.parameters())):,} parameters."
    )
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config["train"]["learning_rate"],
        weight_decay=config["train"]["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.8, patience=30, min_lr=1e-06
    )
    criterion = torch.nn.MSELoss(reduction="none").to(device)
    logger.info("Loss function: Mean Squared Error (MSE)")
    model.train()
    max_norm = float(config.get("train", {}).get("max_grad_norm", 5.0))
    best_score = -float("inf")
    patience_counter = 0

    predict_only = checkpoint is not None
    if predict_only:
        logger.info("Evaluating saved ECC weights from %s", checkpoint)
        ckpt = torch.load(checkpoint, map_location=device, weights_only=True)
        best_model_state_dict = ckpt["model_state_dict"]
        config["train"]["epochs"] = 0
    else:
        logger.info("Training ECC for up to %d epochs on %s.", config["train"]["epochs"], device)
    epoch_metrics_history = []
    cumulative_time_s = 0.0
    training_run_id = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")

    def synchronize_for_timing():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    grad_recorder = None
    if record_gradients and (not predict_only) and (config["train"]["epochs"] > 0):
        grad_recorder = GradientRecorder(
            model=model, config=config, model_label="ECC", root="results"
        )
        logger.info(f"Gradient RMS output directory = {grad_recorder.output_dir}")
        logger.info(f"Gradient RMS parameter groups = {list(grad_recorder.groups)}")
    logger.info(
        f"Gradient recording is {('enabled' if grad_recorder is not None else 'disabled')}."
    )
    for epoch in range(config["train"]["epochs"]):
        learning_rate_used = float(optimizer.param_groups[0]["lr"])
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
            assert y_pred.shape == y_true.shape, (
                f"shape mismatch pred {y_pred.shape} vs true {y_true.shape}"
            )
            assert y_mask.shape == y_true.shape, (
                f"mask shape mismatch {y_mask.shape} vs true {y_true.shape}"
            )
            y_mask = y_mask.to(torch.bool)
            mask_f = y_mask.to(dtype=y_pred.dtype)
            per_elem = criterion(y_pred, y_true)
            per_elem = per_elem * mask_f
            batch_sse_t = per_elem.sum()
            weighted_count = mask_f.sum()
            if weighted_count > 0:
                loss = batch_sse_t / (weighted_count + 1e-08)
                total_sse += float(batch_sse_t.detach().cpu().item())
                total_weight_sum += float(weighted_count.detach().cpu().item())
            else:
                loss = torch.tensor(0.0, device=device, requires_grad=True)
            optimizer.zero_grad()
            loss.backward()
            if grad_recorder is not None:
                # Measure gradients after backpropagation and before clipping.
                grad_recorder.capture(
                    epoch=epoch + 1,
                    loss=float(loss.detach().item()),
                    valid_targets=int(weighted_count.detach().item()),
                )
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
            optimizer.step()
            train_preds_full.append(y_pred.detach().cpu())
            train_trues_full.append(y_true.detach().cpu())
            train_masks_full.append(y_mask.detach().cpu())
            del y_pred, loss, batch_sse_t, per_elem
        if total_weight_sum > 0:
            avg_loss = total_sse / (total_weight_sum + 1e-08)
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
                if epoch % config["train"]["log_interval"] == 0:
                    station_nses = calculate_station_specific_nse(
                        denorm_preds, denorm_trues, all_train_masks
                    )
                    nse_str = " | ".join([f"H{k + 1}: {v:.3f}" for k, v in station_nses.items()])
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
                if epoch % config["train"]["log_interval"] == 0:
                    val_station_nses = calculate_station_specific_nse(
                        denorm_val_preds, denorm_val_trues, all_val_masks
                    )
                    nse_str = " | ".join(
                        [f"H{k + 1}: {v:.3f}" for k, v in val_station_nses.items()]
                    )
                    logger.info(f"   [Val Detail]   {nse_str}")
            else:
                avg_val_rmse_orig = None
                avg_val_nse_orig = None
        synchronize_for_timing()
        val_end_time = time.perf_counter()
        val_time_s = val_end_time - val_start_time
        epoch_time_s = train_time_s + val_time_s
        cumulative_time_s += epoch_time_s
        # The scheduler uses the pooled validation NSE on the standardized scale.
        metric_to_monitor = val_nse
        scheduler.step(metric_to_monitor)
        model.train()
        if epoch % config["train"]["log_interval"] == 0:
            train_msg = f"Epoch {epoch} | Train Loss: {avg_loss:.4f} | NSE(norm): {avg_nse:.4f} | RMSE(norm): {avg_rmse:.4f}"
            if avg_rmse_orig is not None:
                train_msg += f" | NSE(orig): {avg_nse_orig:.4f} | RMSE(orig): {avg_rmse_orig:.4f}"
            logger.info(train_msg)
            val_msg = f"Epoch {epoch} | Val Loss: {val_loss:.4f} | NSE(norm): {val_nse:.4f} | RMSE(norm): {val_rmse:.4f}"
            if avg_val_rmse_orig is not None:
                val_msg += (
                    f" | NSE(orig): {avg_val_nse_orig:.4f} | RMSE(orig): {avg_val_rmse_orig:.4f}"
                )
            logger.info(val_msg)
        avg_station_nse = None
        min_station_nse = None
        if avg_val_nse_orig is not None:
            val_station_nses = calculate_station_specific_nse(
                denorm_val_preds, denorm_val_trues, all_val_masks
            )
            nse_values = list(val_station_nses.values())
            avg_station_nse = sum(nse_values) / len(nse_values)
            min_station_nse = min(nse_values)
            # For early stopping, combine station NSEs after inverting the target transform.
            current_score = 0.4 * min_station_nse + 0.6 * avg_station_nse
            score_name = "Combined_NSE(orig)"
        else:
            current_score = val_nse
            score_name = "NSE(norm)"
        epoch_metrics_history.append(
            {
                "Epoch": epoch + 1,
                "Train_Loss": float(avg_loss),
                "Val_Loss": float(val_loss),
                "Val_NSE_Original": float(avg_val_nse_orig)
                if avg_val_nse_orig is not None
                else None,
                "Val_Mean_Station_NSE_Original": float(avg_station_nse)
                if avg_station_nse is not None
                else None,
                "Val_Min_Station_NSE_Original": float(min_station_nse)
                if min_station_nse is not None
                else None,
                "Selection_Score": float(current_score),
                "Selection_Metric": score_name,
                "Train_Time_s": float(train_time_s),
                "Val_Time_s": float(val_time_s),
                "Epoch_Time_s": float(epoch_time_s),
                "Cumulative_Time_min": float(cumulative_time_s / 60.0),
                "Learning_Rate": learning_rate_used,
                "Gradient_Recording_Enabled": grad_recorder is not None,
            }
        )
        if grad_recorder is not None:
            grad_recorder.finish_epoch(epoch=epoch + 1)
        if current_score > best_score:
            best_score = current_score
            patience_counter = 0
            # Copy parameters and buffers so later optimizer steps cannot modify the best state.
            best_model_state_dict = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
            best_train_nse_norm = avg_nse
            best_train_rmse_norm = avg_rmse
            best_val_nse_norm = val_nse
            best_val_rmse_norm = val_rmse
            best_train_rmse_orig = avg_rmse_orig
            best_train_nse_orig = avg_nse_orig
            best_val_rmse_orig = avg_val_rmse_orig
            best_val_nse_orig = avg_val_nse_orig
        else:
            patience_counter += 1
            if patience_counter >= config["train"]["early_stopping_patience"]:
                logger.info(
                    f"Early stopping after {config['train']['early_stopping_patience']} consecutive epochs without improvement in {score_name}."
                )
                logger.info(f"   Best {score_name} = {best_score:.4f}")
                break

    export_epoch_metrics(
        epoch_metrics_history, best_epoch, training_run_id, cumulative_time_s, logger
    )
    if not predict_only:
        logger.info(f"Training complete. Epochs completed = {len(epoch_metrics_history)}")
        if best_model_state_dict is not None:
            os.makedirs("checkpoints", exist_ok=True)
            best_model_path = f"checkpoints/ecc_runoff_best_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.pth"
            # Store the pooled standardized NSE and the actual selection score separately.
            ckpt = {
                "model_state_dict": best_model_state_dict,
                "config": config,
                "best_epoch": best_epoch,
                "best_selection_score": float(best_score),
                "best_val_nse": best_val_nse_norm,
                "best_train_rmse_orig": best_train_rmse_orig,
                "best_train_nse_orig": best_train_nse_orig,
                "best_val_rmse_orig": best_val_rmse_orig,
                "best_val_nse_orig": best_val_nse_orig,
            }
            torch.save(ckpt, best_model_path)
            logger.info(f"Saved the best model and its metadata to {best_model_path}")
            log_msg = f"   Metrics for the saved model (zero-based epoch index = {best_epoch})"
            if best_val_rmse_orig is not None:
                log_msg += f"\n      [Original scale] Train NSE={best_train_nse_orig:.4f} | Val NSE={best_val_nse_orig:.4f} | Train RMSE={best_train_rmse_orig:.4f} | Val RMSE={best_val_rmse_orig:.4f}"
            if best_train_nse_norm is not None:
                log_msg += f"\n      [Standardized scale] Train NSE={best_train_nse_norm:.4f} | Val NSE={best_val_nse_norm:.4f} | Train RMSE={best_train_rmse_norm:.4f} | Val RMSE={best_val_rmse_norm:.4f}"
            logger.info(log_msg)
    if best_model_state_dict is not None:
        model.load_state_dict(best_model_state_dict)
        model.to(device)
        if best_val_nse_orig is not None:
            logger.info(f"Loaded the best model from epoch {best_epoch + 1} for final testing.")
            logger.info(f"Overall validation NSE = {best_val_nse_orig:.4f}")
            logger.info(f"Composite validation NSE = {best_score:.4f}")
        else:
            logger.info("Loaded model weights for final testing.")
    model.eval()
    # Retain the original masked error calculation inside the inference timer.
    test_sse = 0.0
    test_count = 0
    all_predictions = []
    all_targets = []
    all_masks = []
    all_dates_collected = []
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    inference_start = time.perf_counter()
    with torch.no_grad():
        for batch_data in test_loader:
            if isinstance(batch_data, (list, tuple)) and len(batch_data) == 4:
                data, y_true, y_mask, batch_dates = batch_data
            elif isinstance(batch_data, (list, tuple)) and len(batch_data) == 3:
                data, y_true, y_mask = batch_data
                batch_dates = None
            else:
                data, y_true = batch_data
                y_mask = torch.ones_like(y_true, dtype=torch.bool)
                batch_dates = None
            data, y_true, y_mask = move_to_device((data, y_true, y_mask), device)
            y_pred = model(data)
            all_predictions.append(y_pred.cpu().numpy())
            all_targets.append(y_true.cpu().numpy())
            all_masks.append(y_mask.cpu().numpy())
            if batch_dates is not None:
                if isinstance(batch_dates, torch.Tensor):
                    bd = batch_dates.cpu().numpy().tolist()
                elif isinstance(batch_dates, np.ndarray):
                    bd = batch_dates.tolist()
                else:
                    bd = list(batch_dates)
                if not isinstance(bd, list):
                    bd = [bd]
                all_dates_collected.extend(bd)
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

    all_dates_list = align_issue_dates(all_dates_collected, test_dates, all_predictions, config)
    if target_stats is not None:
        original_predictions = inverse_normalize_targets(all_predictions, target_stats)
        original_targets = inverse_normalize_targets(all_targets, target_stats)
        logger.info("Restored predictions to the original streamflow scale.")
        logger.info(
            f"   Predicted streamflow range = [{original_predictions.min():.4f}, {original_predictions.max():.4f}]"
        )
        logger.info(
            f"   Observed streamflow range = [{original_targets.min():.4f}, {original_targets.max():.4f}]"
        )
    else:
        original_predictions = all_predictions
        original_targets = all_targets
    valid_mask = all_masks.astype(bool)
    valid_pred = original_predictions[valid_mask]
    valid_true = original_targets[valid_mask]
    if valid_pred.size > 0:
        mse = float(np.mean((valid_pred - valid_true) ** 2))
        test_rmse_orig = float(np.sqrt(mse))
        test_nse_orig = nse(torch.tensor(valid_pred), torch.tensor(valid_true)).item()
    else:
        test_rmse_orig = 0.0
        test_nse_orig = -1.0

    scale = "original" if target_stats is not None else "standardized"
    logger.info("Test NSE (%s) = %.6f | Test RMSE = %.6f", scale, test_nse_orig, test_rmse_orig)
    if target_stats is not None:
        test_station_nses = calculate_station_specific_nse(
            original_predictions, original_targets, all_masks
        )
        logger.info("-" * 60)
        logger.info("Test NSE by hydrological station (original scale)")
        for k, v in test_station_nses.items():
            station_name = hydro_station_ids[k]
            logger.info(f"   Station {station_name} | NSE = {v:.4f}")
        logger.info("-" * 60)
        logger.info("Test RMSE by hydrological station (original scale, m^3/s)")
        for j in range(original_targets.shape[1]):
            station_name = hydro_station_ids[j]
            valid_j = all_masks[:, j].astype(bool)
            p_j = np.asarray(original_predictions[valid_j, j], dtype=np.float64)
            o_j = np.asarray(original_targets[valid_j, j], dtype=np.float64)
            if o_j.size == 0:
                station_rmse = np.nan
            else:
                if not (np.all(np.isfinite(p_j)) and np.all(np.isfinite(o_j))):
                    raise ValueError(
                        f"Station {station_name} has NaN or infinite values in test samples marked as valid. RMSE cannot be computed reliably."
                    )
                station_rmse = float(np.sqrt(np.mean((p_j - o_j) ** 2)))
            logger.info(
                f"   Station {station_name} | RMSE = {station_rmse:.4f} m^3/s | N_valid = {o_j.size}"
            )
        logger.info("-" * 60)

    export_predictions(
        original_predictions,
        original_targets,
        all_masks,
        all_dates_list,
        best_model_path,
        predict_only,
        logger,
    )
    num_test_samples = len(all_predictions)
    avg_time_per_sample = test_inference_time / num_test_samples
    logger.info(
        f"Test-set inference time: {test_inference_time:.4f} s ({num_test_samples} samples, {avg_time_per_sample * 1000:.4f} ms/sample)"
    )

    export_edge_energy(
        model, test_dataset, test_dates, meteo_station_ids, hydro_station_ids, device, logger
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--train",
        action="store_true",
        help="Train a new model even if the reference checkpoint exists.",
    )
    mode.add_argument(
        "--checkpoint", type=Path, help="Skip training and evaluate an existing ECC checkpoint."
    )
    parser.add_argument(
        "--record-gradients",
        action="store_true",
        help="Summarize full-model gradient RMS before clipping.",
    )
    args = parser.parse_args()
    checkpoint = args.checkpoint
    if checkpoint is None and not args.train and PREDICT_ONLY:
        checkpoint = Path(CHECKPOINT_PATH)
    if checkpoint is not None and not checkpoint.is_file():
        parser.error(
            f"Checkpoint not found: {checkpoint}. Use --train to fit ECC from scratch "
            "or --checkpoint PATH to evaluate an existing ECC model."
        )
    if checkpoint is not None and args.record_gradients:
        parser.error("Gradient recording requires training. Use --train --record-gradients.")
    setup_seed(42)
    main(
        checkpoint=checkpoint, record_gradients=(args.record_gradients or ENABLE_GRADIENT_RECORDING)
    )
