"""Train or evaluate the multi-station LSTM from the LSTM directory."""

import datetime
import os
import random
import time

import numpy as np
import pandas as pd
import torch
import yaml
from lstm_model import (
    LSTMBaselineDataset,
    PureLSTMRunoff,
    inverse_normalize_targets_torch,
    move_to_device,
)
from torch import optim
from torch.utils.data import DataLoader
from utils.logger import get_logger
from utils.metrics import calculate_station_specific_nse, nse, rmse

# Set to False to train and test. True requires weights matching config/default.yaml.
PREDICT_ONLY = False
CHECKPOINT_PATH = "models/lstm_best_20261006_102157.pth"

seed = 42
os.environ["PYTHONHASHSEED"] = str(seed)
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    try:
        torch.use_deterministic_algorithms(True)
    except Exception as exc:
        get_logger().warning(f"Could not enforce deterministic algorithms: {exc}")


def main():
    """Train and evaluate the LSTM or evaluate an existing checkpoint."""
    logger = get_logger()
    config_path = os.path.join(os.path.dirname(__file__), "config", "default.yaml")
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    train_cfg = config.get("train", {})
    model_cfg = config.get("model", {})
    data_cfg = config.get("data", {})
    use_gpu = train_cfg.get("use_gpu", True)
    device = torch.device("cuda" if use_gpu and torch.cuda.is_available() else "cpu")
    logger.info(f"LSTM | Config: default.yaml | Device: {device}")
    if PREDICT_ONLY and not os.path.isfile(CHECKPOINT_PATH):
        raise FileNotFoundError(
            f"Missing {CHECKPOINT_PATH}. Set CHECKPOINT_PATH to matching weights "
            "or set PREDICT_ONLY = False in train_lstm.py to train a new model."
        )
    batch_size = int(train_cfg.get("batch_size", 256))
    hidden_size = int(model_cfg.get("hidden_size", 256))
    num_layers = int(model_cfg.get("num_layers", 2))
    dropout = float(model_cfg.get("dropout", 0.4))
    time_steps = int(model_cfg.get("time_steps", 15))
    learning_rate = float(train_cfg.get("learning_rate", 0.001))
    weight_decay = float(train_cfg.get("weight_decay", 0.0001))
    epochs = int(train_cfg.get("epochs", 200))
    patience = int(train_cfg.get("early_stopping_patience", 60))
    log_interval = int(train_cfg.get("log_interval", 10))
    data_path = str(data_cfg.get("data_path", "./data/processed"))
    try:
        train_x = np.load(f"{data_path}/train_node_features.npy")
        train_y = np.load(f"{data_path}/train_targets.npy")
        train_m = np.load(f"{data_path}/train_target_mask.npy")
        val_x = np.load(f"{data_path}/val_node_features.npy")
        val_y = np.load(f"{data_path}/val_targets.npy")
        val_m = np.load(f"{data_path}/val_target_mask.npy")
        test_x = np.load(f"{data_path}/test_node_features.npy")
        test_y = np.load(f"{data_path}/test_targets.npy")
        test_m = np.load(f"{data_path}/test_target_mask.npy")
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"Missing {exc.filename}. Copy the processed files from a graph baseline to {data_path}/."
        ) from exc
    try:
        target_stats = np.load(f"{data_path}/target_stats.npy", allow_pickle=True).item()
    except FileNotFoundError:
        target_stats = None
        logger.warning(
            "Missing target_stats.npy. Metrics and exports will use standardized values."
        )
    input_dim = train_x.shape[1] * train_x.shape[2]
    output_dim = train_y.shape[1]
    logger.info(f"Daily input size: {input_dim} | Stations predicted: {output_dim}")
    train_dataset = LSTMBaselineDataset(train_x, train_y, train_m, time_steps)
    val_dataset = LSTMBaselineDataset(val_x, val_y, val_m, time_steps)
    test_dataset = LSTMBaselineDataset(test_x, test_y, test_m, time_steps)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    model = PureLSTMRunoff(input_dim, hidden_size, num_layers, output_dim, dropout).to(device)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.8, patience=30, min_lr=1e-06
    )
    criterion = torch.nn.MSELoss(reduction="none").to(device)
    max_norm = float(train_cfg.get("max_grad_norm", 5.0))
    best_score = -float("inf")
    best_model_state_dict = None
    best_epoch = None
    best_train_nse_orig = None
    best_val_nse_orig = None
    best_train_rmse_orig = None
    best_val_rmse_orig = None
    patience_counter = 0

    training_timestamp = None
    if PREDICT_ONLY:
        logger.info(f"Loading weights from {CHECKPOINT_PATH}")
        ckpt = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=True)
        best_model_state_dict = ckpt["model_state_dict"]
        epochs = 0
    else:
        logger.info(f"Maximum training epochs: {epochs}")
    epoch_metrics_history = []
    cumulative_time_s = 0.0
    training_run_id = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")

    def synchronize_for_timing():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    for epoch in range(epochs):
        model.train()
        learning_rate_used = float(optimizer.param_groups[0]["lr"])
        synchronize_for_timing()
        train_start_time = time.perf_counter()
        total_sse = 0.0
        total_weight_sum = 0.0
        train_preds_full = []
        train_trues_full = []
        train_masks_full = []
        for batch_idx, (x, y_true, y_mask) in enumerate(train_loader):
            x, y_true, y_mask = move_to_device((x, y_true, y_mask), device)
            y_pred = model(x)
            # Only valid station-day pairs contribute to the mean squared error.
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
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
            optimizer.step()
            train_preds_full.append(y_pred.detach().cpu())
            train_trues_full.append(y_true.detach().cpu())
            train_masks_full.append(y_mask.detach().cpu())
        avg_loss = total_sse / (total_weight_sum + 1e-08) if total_weight_sum > 0 else 0.0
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
                if epoch % log_interval == 0:
                    station_nses = calculate_station_specific_nse(
                        denorm_preds, denorm_trues, all_train_masks
                    )
                    nse_str = " | ".join([f"H{k + 1}: {v:.3f}" for k, v in station_nses.items()])
                    logger.info(f"   [Train Detail] {nse_str}")
            else:
                avg_rmse_orig = avg_nse_orig = None
        else:
            avg_loss = avg_rmse = avg_nse = 0.0
            avg_rmse_orig = avg_nse_orig = None
        synchronize_for_timing()
        train_end_time = time.perf_counter()
        train_time_s = train_end_time - train_start_time
        val_start_time = train_end_time
        model.eval()
        val_sse, val_count = (0.0, 0)
        val_preds_full, val_trues_full, val_masks_full = ([], [], [])
        with torch.no_grad():
            for batch_idx, (x, y_true, y_mask) in enumerate(val_loader):
                x, y_true, y_mask = move_to_device((x, y_true, y_mask), device)
                y_pred = model(x)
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
                if epoch % log_interval == 0:
                    val_station_nses = calculate_station_specific_nse(
                        denorm_val_preds, denorm_val_trues, all_val_masks
                    )
                    nse_str = " | ".join(
                        [f"H{k + 1}: {v:.3f}" for k, v in val_station_nses.items()]
                    )
                    logger.info(f"   [Val Detail]   {nse_str}")
            else:
                avg_val_rmse_orig = avg_val_nse_orig = None
        synchronize_for_timing()
        val_end_time = time.perf_counter()
        val_time_s = val_end_time - val_start_time
        epoch_time_s = train_time_s + val_time_s
        cumulative_time_s += epoch_time_s
        # The scheduler tracks pooled validation NSE on standardized targets.
        scheduler.step(val_nse)
        if epoch % log_interval == 0:
            if avg_rmse_orig is not None:
                logger.info(
                    f"Epoch {epoch + 1} | Train Loss: {avg_loss:.4f} | Train RMSE(orig): {avg_rmse_orig:.4f} | Train NSE(orig): {avg_nse_orig:.4f}"
                )
            if avg_val_rmse_orig is not None:
                logger.info(
                    f"Epoch {epoch + 1} | Val Loss: {val_loss:.4f} | Val RMSE(orig): {avg_val_rmse_orig:.4f} | Val NSE(orig): {avg_val_nse_orig:.4f}"
                )
        # Early stopping and checkpoint selection use station NSEs in discharge units.
        avg_station_nse = None
        min_station_nse = None
        if avg_val_nse_orig is not None:
            val_station_nses = calculate_station_specific_nse(
                denorm_val_preds, denorm_val_trues, all_val_masks
            )
            nse_values = list(val_station_nses.values())
            avg_station_nse = sum(nse_values) / len(nse_values)
            min_station_nse = min(nse_values)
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
                "Gradient_Recording_Enabled": False,
            }
        )
        if current_score > best_score:
            best_score = current_score
            patience_counter = 0
            best_model_state_dict = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
            if "avg_rmse_orig" in locals():
                best_train_nse_orig = avg_nse_orig
                best_train_rmse_orig = avg_rmse_orig
            if "avg_val_rmse_orig" in locals():
                best_val_nse_orig = avg_val_nse_orig
                best_val_rmse_orig = avg_val_rmse_orig
        else:
            patience_counter += 1
            if patience_counter >= patience:
                logger.info(f"Early stopping after {patience} epochs without improvement.")
                break

    # The workbook counts epochs from one. Checkpoints retain zero-based indices.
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
        output_stem = f"LSTM_epoch_metrics_{training_run_id}"
        metrics_excel_path = os.path.join(timing_save_dir, output_stem + ".xlsx")
        metrics_df.to_excel(
            metrics_excel_path, index=False, sheet_name="Epoch_Metrics", engine="openpyxl"
        )
        logger.info(f"Epoch metrics saved to {metrics_excel_path}")
        logger.info(f"Total training and validation time: {cumulative_time_s / 60.0:.2f} min")
    if not PREDICT_ONLY and best_model_state_dict is not None:
        os.makedirs("models", exist_ok=True)
        training_timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        best_model_path = f"models/lstm_best_{training_timestamp}.pth"
        ckpt = {
            "model_state_dict": best_model_state_dict,
            "config": config,
            "best_epoch": best_epoch,
            "best_train_nse_orig": best_train_nse_orig,
            "best_val_nse_orig": best_val_nse_orig,
            "best_train_rmse_orig": best_train_rmse_orig,
            "best_val_rmse_orig": best_val_rmse_orig,
        }
        torch.save(ckpt, best_model_path)
        logger.info(f"Saved epoch {best_epoch + 1} to {best_model_path}")
    if best_model_state_dict is None:
        logger.warning("No validation score selected a checkpoint. Testing the final weights.")
    if best_model_state_dict is not None:
        model.load_state_dict(best_model_state_dict)
        model.to(device)

    # Keep evaluation in chronological order and pool only valid station-day pairs.
    model.eval()
    test_preds_full, test_trues_full, test_masks_full = ([], [], [])
    with torch.no_grad():
        for x, y_true, y_mask in test_loader:
            x = x.to(device)
            y_pred = model(x)
            test_preds_full.append(y_pred.detach().cpu())
            test_trues_full.append(y_true.detach().cpu())
            test_masks_full.append(y_mask.detach().cpu())
    all_test_preds = torch.cat(test_preds_full, dim=0)
    all_test_trues = torch.cat(test_trues_full, dim=0)
    all_test_masks = torch.cat(test_masks_full, dim=0).bool()
    if target_stats is not None:
        all_test_preds = inverse_normalize_targets_torch(all_test_preds, target_stats)
        all_test_trues = inverse_normalize_targets_torch(all_test_trues, target_stats)
    flat_test_preds = all_test_preds[all_test_masks]
    flat_test_trues = all_test_trues[all_test_masks]
    final_test_nse = nse(flat_test_preds, flat_test_trues).item()
    final_test_rmse = rmse(flat_test_preds, flat_test_trues).item()
    if target_stats is not None:
        logger.info(f"Test NSE: {final_test_nse:.6f} | Test RMSE: {final_test_rmse:.6f} m^3/s")
        # Preserve the original per-station precision for NSE and RMSE.
        station_count = all_test_trues.shape[1]
        station_nse_dict = {}
        for j in range(station_count):
            v_mask = all_test_masks[:, j].cpu().numpy()
            v_pred = all_test_preds[:, j].cpu().numpy()[v_mask]
            v_true = all_test_trues[:, j].cpu().numpy()[v_mask]
            if v_true.size > 0:
                mean_obs = np.mean(v_true)
                numerator = np.sum((v_true - v_pred) ** 2)
                denominator = np.sum((v_true - mean_obs) ** 2)
                station_nse_dict[j] = (
                    1.0 - numerator / denominator if denominator > 0 else float("nan")
                )
            else:
                station_nse_dict[j] = float("nan")
        test_station_rmses = {}
        for j in range(station_count):
            station_name = f"H{j + 1}"
            valid_j = all_test_masks[:, j]
            station_pred = all_test_preds[valid_j, j].detach().cpu().numpy().astype(np.float64)
            station_true = all_test_trues[valid_j, j].detach().cpu().numpy().astype(np.float64)
            n_valid = int(station_true.size)
            if n_valid == 0:
                station_rmse = np.nan
            else:
                if not (np.all(np.isfinite(station_pred)) and np.all(np.isfinite(station_true))):
                    raise ValueError(
                        f"Non-finite prediction or observation at a valid test position for {station_name}."
                    )
                station_rmse = float(np.sqrt(np.mean((station_pred - station_true) ** 2)))
            test_station_rmses[j] = station_rmse
            logger.info(
                f"{station_name} | NSE: {station_nse_dict[j]:.4f} | RMSE: {station_rmse:.4f} m^3/s | Valid pairs: {n_valid}"
            )
    else:
        logger.info(f"Standardized test NSE: {final_test_nse:.6f} | RMSE: {final_test_rmse:.6f}")

    # Date is the final input day. With a one-day lead, both values refer to the next day.
    try:
        test_dates = np.load(f"{data_path}/test_dates.npy", allow_pickle=True)
        all_dates_list = list(test_dates)
    except Exception as exc:
        logger.warning("Could not read test_dates.npy. Using sample indices instead. %s", exc)
        all_dates_list = [f"Sample_{i}" for i in range(len(all_test_preds))]
    if len(all_dates_list) != all_test_preds.shape[0]:
        diff = len(all_dates_list) - all_test_preds.shape[0]
        if diff > 0:
            all_dates_list = all_dates_list[diff:]
        else:
            pad = all_test_preds.shape[0] - len(all_dates_list)
            last = all_dates_list[-1] if len(all_dates_list) > 0 else "Unknown"
            all_dates_list = all_dates_list + [last] * pad

    def _fmt_date(x):
        try:
            ts = pd.to_datetime(x)
            return f"{ts.year}/{ts.month}/{ts.day}"
        except (TypeError, ValueError, OverflowError):
            return str(x).split()[0].replace("-", "/")

    all_dates_list = [_fmt_date(d) for d in all_dates_list]
    preds_np = all_test_preds.detach().cpu().numpy()
    trues_np = all_test_trues.detach().cpu().numpy()
    masks_np = all_test_masks.detach().cpu().numpy()
    num_hydro_stations = preds_np.shape[1]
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
    for i in range(len(preds_np)):
        row = [all_dates_list[i]]
        for j in range(num_hydro_stations):
            pred_val = float(preds_np[i, j])
            true_val = float(trues_np[i, j])
            error = abs(pred_val - true_val)
            is_valid = bool(masks_np[i, j])
            row.extend([pred_val, true_val, error, is_valid])
        excel_data.append(row)
    df = pd.DataFrame(excel_data, columns=column_names)
    if training_timestamp is None:
        suffix = datetime.datetime.now().strftime("predict_%Y%m%d_%H%M%S")
    else:
        suffix = training_timestamp
    excel_filename = f"lstm_test_results_{suffix}.xlsx"
    os.makedirs("results", exist_ok=True)
    excel_path = f"results/{excel_filename}"
    df.to_excel(excel_path, index=False)
    logger.info(f"Test forecasts saved to {excel_path}")


if __name__ == "__main__":
    main()
