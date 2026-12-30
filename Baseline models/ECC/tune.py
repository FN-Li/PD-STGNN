"""Tune the ECC baseline on the training and validation splits with Optuna."""

import copy
import gc
import os
import random

import numpy as np
import optuna
import torch
import torch.nn as nn
import yaml
from dataset.graph_builder import HydroGraphBuilder
from dataset.runoff_dataset import RunoffDataset
from models.ecc_model import ECCRunoffPredictor
from torch.utils.data import DataLoader

with open("config/default.yaml", "r", encoding="utf-8") as f:
    BASE_CONFIG = yaml.safe_load(f)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


GLOBAL_TARGET_STATS = None


def calculate_multi_station_nse(preds, trues, masks=None):
    """Return station scores for tuning. Insufficient or constant observations score -1."""
    num_stations = preds.shape[1]
    nse_list = []
    for i in range(num_stations):
        p = preds[:, i]
        t = trues[:, i]
        if masks is not None:
            m = masks[:, i].bool()
            p = p[m]
            t = t[m]
        if len(t) < 2:
            nse_list.append(-1.0)
            continue
        numerator = torch.sum((t - p) ** 2)
        denominator = torch.sum((t - torch.mean(t)) ** 2)
        if denominator == 0:
            nse = -1.0
        else:
            nse = 1.0 - (numerator / denominator).item()
        nse_list.append(nse)
    return nse_list


def _get_stats_for_col(target_stats, idx):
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
        mean, std = (float(s.get("mean", 0.0)), float(s.get("std", 1.0)))
    else:
        try:
            mean, std = (float(s[0]), float(s[1]))
        except Exception:
            mean, std = (0.0, 1.0)
    if std == 0 or np.isnan(std):
        std = 1.0
    return (mean, std)


def inverse_normalize_targets_torch(tensor, target_stats):
    """Restore discharge before computing the station-specific scores."""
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
        if isinstance(target_stats, dict) and f"hydro_{j}" in target_stats:
            is_log = target_stats[f"hydro_{j}"].get("log_transformed", False)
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


def objective(trial):
    """Train one configuration and return its best composite validation NSE."""
    gc.collect()
    torch.cuda.empty_cache()
    # Reset initialization and minibatch order at the start of every trial.
    set_seed(42)
    lr = trial.suggest_float("learning_rate", 5e-05, 0.003, log=True)
    hidden_channels = trial.suggest_categorical("hidden_channels", [64, 128, 256])
    num_layers = trial.suggest_categorical("num_layers", [2, 3])
    dropout = trial.suggest_float("dropout", 0.1, 0.5, step=0.1)
    weight_decay = trial.suggest_float("weight_decay", 1e-05, 0.001, log=True)
    batch_size = trial.suggest_categorical("batch_size", [32, 64])
    # Preserve the study memory limit, including when tuning on CPU.
    if hidden_channels == 256 and batch_size == 64:
        print(
            f"Skipping a memory-intensive configuration: hidden={hidden_channels}, batch={batch_size}"
        )
        raise optuna.TrialPruned("Estimated CUDA OOM")
    config = copy.deepcopy(BASE_CONFIG)
    config["train"]["learning_rate"] = lr
    config["train"]["weight_decay"] = weight_decay
    config["train"]["batch_size"] = batch_size
    config["model"]["hidden_channels"] = hidden_channels
    config["model"]["num_layers"] = num_layers
    config["model"]["dropout"] = dropout
    config["model"]["edge_mlp_hidden"] = [hidden_channels // 2, hidden_channels]
    config["train"]["max_grad_norm"] = 1.0
    train_loader = DataLoader(
        full_train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=torch.cuda.is_available(),
        collate_fn=full_train_dataset.collate_fn,
    )
    val_loader = DataLoader(
        full_val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=torch.cuda.is_available(),
        collate_fn=full_val_dataset.collate_fn,
    )
    model = None
    optimizer = None
    MAX_EPOCHS = 60
    try:
        model = ECCRunoffPredictor(config).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        criterion = torch.nn.MSELoss(reduction="none").to(device)
        best_final_score = -float("inf")
        for epoch in range(MAX_EPOCHS):
            model.train()
            for batch in train_loader:
                if isinstance(batch, (list, tuple)):
                    if len(batch) == 3:
                        data, y_true, y_mask = batch
                    else:
                        data, y_true = batch
                        y_mask = torch.ones_like(y_true, dtype=torch.bool)
                else:
                    data = batch
                    y_true = batch.y
                    y_mask = getattr(data, "target_mask", torch.ones_like(y_true, dtype=torch.bool))
                data = data.to(device)
                y_true = y_true.to(device)
                y_mask = y_mask.to(device)
                optimizer.zero_grad()
                out = model(data)
                mask_f = y_mask.to(dtype=out.dtype)
                per_elem = criterion(out, y_true)
                per_elem = per_elem * mask_f
                batch_sse_t = per_elem.sum()
                weighted_count = mask_f.sum()
                if weighted_count > 0:
                    loss_data = batch_sse_t / (weighted_count + 1e-08)
                else:
                    loss_data = torch.tensor(0.0, device=device, requires_grad=True)
                loss_data.backward()
                nn.utils.clip_grad_norm_(model.parameters(), config["train"]["max_grad_norm"])
                optimizer.step()
                del out, per_elem, loss_data
            model.eval()
            all_preds = []
            all_trues = []
            all_masks = []
            with torch.no_grad():
                for batch in val_loader:
                    if isinstance(batch, (list, tuple)):
                        if len(batch) == 3:
                            data, y_true, y_mask = batch
                        else:
                            data, y_true = batch
                            y_mask = torch.ones_like(y_true, dtype=torch.bool)
                    else:
                        data = batch
                        y_true = batch.y
                        y_mask = getattr(
                            data, "target_mask", torch.ones_like(y_true, dtype=torch.bool)
                        )
                    data = data.to(device)
                    y_true = y_true.to(device)
                    y_mask = y_mask.to(device)
                    all_preds.append(model(data))
                    all_trues.append(y_true)
                    all_masks.append(y_mask)
            val_preds_tensor = torch.cat(all_preds, dim=0)
            val_trues_tensor = torch.cat(all_trues, dim=0)
            val_masks_tensor = torch.cat(all_masks, dim=0)
            if GLOBAL_TARGET_STATS is not None:
                val_preds_real = inverse_normalize_targets_torch(
                    val_preds_tensor, GLOBAL_TARGET_STATS
                )
                val_trues_real = inverse_normalize_targets_torch(
                    val_trues_tensor, GLOBAL_TARGET_STATS
                )
            else:
                val_preds_real = val_preds_tensor
                val_trues_real = val_trues_tensor
            nse_list = calculate_multi_station_nse(val_preds_real, val_trues_real, val_masks_tensor)
            avg_nse = np.mean(nse_list)
            min_nse = np.min(nse_list)
            trial.set_user_attr("avg_nse", float(avg_nse))
            trial.set_user_attr("min_nse", float(min_nse))
            trial.set_user_attr("nse_details", str(nse_list))
            if epoch == 0 or (epoch + 1) % 15 == 0:
                print(
                    f"[{epoch}] Avg: {avg_nse:.4f} | Min: {min_nse:.4f} | Details: {[f'{x:.2f}' for x in nse_list]}"
                )
            current_score = 0.4 * min_nse + 0.6 * avg_nse
            # This study-specific cutoff returns a score of -1. The median pruner runs separately.
            if epoch > 30 and min_nse < 0.3 and (trial.number >= 5):
                print(
                    f"Stopping trial {trial.number} early. (Epoch {epoch}, Min NSE {min_nse:.4f} < 0.3)"
                )
                trial.report(-1.0, epoch)
                return -1.0
            trial.report(current_score, epoch)
            if trial.should_prune():
                raise optuna.exceptions.TrialPruned()
            if current_score > best_final_score:
                best_final_score = current_score
        return best_final_score
    except optuna.exceptions.TrialPruned:
        raise
    except torch.cuda.OutOfMemoryError as e:
        print(
            f"Pruning trial {trial.number} after CUDA ran out of memory: hidden={hidden_channels}, layers={num_layers}, batch={batch_size}"
        )
        raise optuna.exceptions.TrialPruned("CUDA out of memory") from e
    except Exception as e:
        print(f"Trial failed with error: {e}")
        raise
    finally:
        if "model" in locals():
            del model
        if "optimizer" in locals():
            del optimizer
        if torch.cuda.is_available():
            try:
                torch.cuda.synchronize()
            except RuntimeError:
                pass
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    print("Loading training and validation data...")
    data_path = BASE_CONFIG["data"]["data_path"]
    try:
        meteo_coords = np.load(f"{data_path}/meteo_coords.npy").tolist()
        hydro_coords = np.load(f"{data_path}/hydro_coords.npy").tolist()
        meteo_station_ids = np.load(f"{data_path}/meteo_station_ids.npy").tolist()
        hydro_station_ids = np.load(f"{data_path}/hydro_station_ids.npy").tolist()
    except FileNotFoundError:
        raise FileNotFoundError("Missing station metadata. Run prepare_data.py first.")
    graph_builder = HydroGraphBuilder(
        meteo_coords=meteo_coords,
        hydro_coords=hydro_coords,
        meteo_station_ids=meteo_station_ids,
        hydro_station_ids=hydro_station_ids,
        add_self_loops=BASE_CONFIG["data"].get("add_self_loops", True),
        meteo_to_hydro_mode=BASE_CONFIG["data"].get(
            "meteo_to_hydro_connection", "distance_elevation"
        ),
        meteo_max_distance_km=BASE_CONFIG["data"].get("meteo_max_distance_km", 50.0),
        meteo_topology_file=BASE_CONFIG["data"].get("meteo_topology_file", None),
        hydro_to_hydro_mode=BASE_CONFIG["data"].get(
            "hydro_to_hydro_connection", "distance_elevation"
        ),
        hydro_max_distance_km=BASE_CONFIG["data"].get("hydro_max_distance_km", 200.0),
        hydro_topology_file=BASE_CONFIG["data"].get("hydro_topology_file", None),
        edge_features=BASE_CONFIG["data"].get("edge_features", None),
    )
    try:
        train_x = np.load(f"{data_path}/train_node_features.npy")
        train_y = np.load(f"{data_path}/train_targets.npy")
        train_mask = np.load(f"{data_path}/train_feature_mask.npy")
        train_target_mask = np.load(f"{data_path}/train_target_mask.npy")
        val_x = np.load(f"{data_path}/val_node_features.npy")
        val_y = np.load(f"{data_path}/val_targets.npy")
        val_mask = np.load(f"{data_path}/val_feature_mask.npy")
        val_target_mask = np.load(f"{data_path}/val_target_mask.npy")
        if os.path.exists(f"{data_path}/target_stats.npy"):
            GLOBAL_TARGET_STATS = np.load(f"{data_path}/target_stats.npy", allow_pickle=True).item()
    except FileNotFoundError:
        raise FileNotFoundError(f"Missing arrays in {data_path}. Run prepare_data.py first.")
    full_train_dataset = RunoffDataset(
        config=BASE_CONFIG,
        graph_builder=graph_builder,
        node_features_list=train_x,
        targets=train_y,
        feature_mask_list=train_mask,
        target_mask_list=train_target_mask,
    )
    full_val_dataset = RunoffDataset(
        config=BASE_CONFIG,
        graph_builder=graph_builder,
        node_features_list=val_x,
        targets=val_y,
        feature_mask_list=val_mask,
        target_mask_list=val_target_mask,
    )
    sampler = optuna.samplers.TPESampler(seed=42)
    study = optuna.create_study(
        direction="maximize",
        sampler=sampler,
        pruner=optuna.pruners.MedianPruner(n_warmup_steps=20, n_startup_trials=5),
    )
    print("Starting the ECC hyperparameter search.")
    study.optimize(objective, n_trials=60)
    print("-" * 50)
    print(f"Best composite validation NSE: {study.best_value:.4f}")
    best_config = copy.deepcopy(BASE_CONFIG)
    params = study.best_params
    best_config["train"]["learning_rate"] = params["learning_rate"]
    best_config["train"]["weight_decay"] = params["weight_decay"]
    best_config["train"]["batch_size"] = params["batch_size"]
    best_config["model"]["hidden_channels"] = params["hidden_channels"]
    best_config["model"]["num_layers"] = params["num_layers"]
    best_config["model"]["dropout"] = params["dropout"]
    best_config["model"]["edge_mlp_hidden"] = [
        params["hidden_channels"] // 2,
        params["hidden_channels"],
    ]
    # The search writes a separate file. It never overwrites the training configuration.
    output_yaml = "config/best_config_optuna.yaml"
    os.makedirs(os.path.dirname(output_yaml), exist_ok=True)
    with open(output_yaml, "w", encoding="utf-8") as f:
        yaml.dump(best_config, f, allow_unicode=True)
    print("Saved the best configuration to config/best_config_optuna.yaml")
