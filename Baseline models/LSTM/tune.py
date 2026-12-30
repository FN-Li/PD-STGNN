"""Tune the LSTM on the training and validation splits with Optuna."""

import copy
import gc
import os
import random

import numpy as np
import optuna
import torch
import yaml
from lstm_model import (
    LSTMBaselineDataset,
    PureLSTMRunoff,
    inverse_normalize_targets_torch,
)
from torch import nn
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
    """Return -1 for stations with fewer than two valid observations or zero variance."""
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


def objective(trial):
    """Return the best composite validation NSE reached by a trial."""
    gc.collect()
    torch.cuda.empty_cache()
    set_seed(42)
    lr = trial.suggest_float("learning_rate", 5e-05, 0.003, log=True)
    hidden_size = trial.suggest_categorical("hidden_size", [64, 128, 256])
    num_layers = trial.suggest_categorical("num_layers", [2, 3])
    dropout = trial.suggest_float("dropout", 0.1, 0.5, step=0.1)
    weight_decay = trial.suggest_float("weight_decay", 1e-05, 0.001, log=True)
    batch_size = trial.suggest_categorical("batch_size", [32, 64])
    max_grad_norm = 1.0
    train_loader = DataLoader(
        full_train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        full_val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=torch.cuda.is_available(),
    )
    model = None
    optimizer = None
    MAX_EPOCHS = 60
    try:
        input_dim = num_stations_global * num_features_global
        output_dim = num_hydro
        model = PureLSTMRunoff(input_dim, hidden_size, num_layers, output_dim, dropout).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        criterion = torch.nn.MSELoss(reduction="none").to(device)
        best_final_score = -float("inf")
        for epoch in range(MAX_EPOCHS):
            model.train()
            for x, y_true, y_mask in train_loader:
                x, y_true, y_mask = (x.to(device), y_true.to(device), y_mask.to(device))
                optimizer.zero_grad()
                out = model(x)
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
                nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                optimizer.step()
                del out, per_elem, loss_data
            model.eval()
            all_preds = []
            all_trues = []
            all_masks = []
            with torch.no_grad():
                for x, y_true, y_mask in val_loader:
                    x = x.to(device)
                    y_true = y_true.to(device)
                    y_mask = y_mask.to(device)
                    all_preds.append(model(x))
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
            # Keep the original cutoff in addition to Optuna's median pruner.
            if epoch > 30 and min_nse < 0.3 and (trial.number >= 5):
                print(
                    f"Trial {trial.number} stopped at epoch {epoch}. Minimum NSE = {min_nse:.4f}."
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
    except Exception as e:
        print(f"Trial failed with error: {e}")
        raise
    finally:
        if "model" in locals():
            del model
        if "optimizer" in locals():
            del optimizer
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    print("Loading preprocessed training and validation data.")
    data_path = BASE_CONFIG["data"]["data_path"]
    try:
        train_x = np.load(f"{data_path}/train_node_features.npy")
        train_y = np.load(f"{data_path}/train_targets.npy")
        train_mask = np.load(f"{data_path}/train_target_mask.npy")
        val_x = np.load(f"{data_path}/val_node_features.npy")
        val_y = np.load(f"{data_path}/val_targets.npy")
        val_mask = np.load(f"{data_path}/val_target_mask.npy")
        if os.path.exists(f"{data_path}/target_stats.npy"):
            GLOBAL_TARGET_STATS = np.load(f"{data_path}/target_stats.npy", allow_pickle=True).item()
    except FileNotFoundError:
        raise FileNotFoundError(
            f"Missing preprocessed data in {data_path}. Copy the processed files from a graph baseline."
        )
    num_hydro = train_y.shape[1]
    num_stations_global = train_x.shape[1]
    num_features_global = train_x.shape[2]
    seq_len = int(BASE_CONFIG["model"].get("time_steps", 15))
    full_train_dataset = LSTMBaselineDataset(train_x, train_y, train_mask, seq_len)
    full_val_dataset = LSTMBaselineDataset(val_x, val_y, val_mask, seq_len)
    sampler = optuna.samplers.TPESampler(seed=42)
    study = optuna.create_study(
        direction="maximize",
        sampler=sampler,
        pruner=optuna.pruners.MedianPruner(n_warmup_steps=20, n_startup_trials=5),
    )
    study.optimize(objective, n_trials=60)
    print("-" * 50)
    print(f"Best composite validation NSE: {study.best_value:.4f}")
    # Save search results separately. Only manual edits change config/default.yaml.
    best_config = copy.deepcopy(BASE_CONFIG)
    params = study.best_params
    best_config["train"]["learning_rate"] = params["learning_rate"]
    best_config["train"]["weight_decay"] = params["weight_decay"]
    best_config["train"]["batch_size"] = params["batch_size"]
    best_config["model"]["hidden_size"] = params["hidden_size"]
    best_config["model"]["num_layers"] = params["num_layers"]
    best_config["model"]["dropout"] = params["dropout"]
    output_yaml = "results/best_config_optuna.yaml"
    os.makedirs(os.path.dirname(output_yaml), exist_ok=True)
    with open(output_yaml, "w", encoding="utf-8") as f:
        yaml.dump(best_config, f, allow_unicode=True)
    print(f"Saved the best configuration to {output_yaml}.")
