"""
Align daily station observations and construct lead-time targets.
Save chronological splits, observation masks and training-set scaling statistics.
"""

import numpy as np
import pandas as pd
import os
from datetime import datetime
import yaml
from utils.logger import get_logger

def normalize_features(node_features, feature_mask, feature_names=None, eps=1e-8):
    """
    Fit one scaler per input channel across all valid training entries.
    Clip streamflow at zero before applying log1p and standardizing.
    """
    node_features = node_features.astype(np.float32)
    normalized_features = node_features.copy()
    T, N, F = node_features.shape

    feature_stats = {}
    logger = get_logger()
    for k in range(F):
        mask_k = feature_mask[..., k]
        # Fit with valid entries only.
        # Transform the entire channel, including filled values.
        valid_vals = node_features[..., k][mask_k]

        is_runoff = False
        if feature_names is not None and k < len(feature_names):
            if 'runoff' in feature_names[k]:
                is_runoff = True

        if valid_vals.size > 0:
            if is_runoff:
                valid_vals_log = np.log1p(np.maximum(valid_vals, 0.0))
                mean_val = float(np.mean(valid_vals_log))
                std_val = float(np.std(valid_vals_log))
                if std_val < eps:
                    std_val = eps
                    
                col_log = np.log1p(np.maximum(node_features[..., k], 0.0))
                normalized_features[..., k] = (col_log - mean_val) / std_val
                feature_stats[f'feat_{k}'] = {'mean': mean_val, 'std': std_val, 'log_transformed': True}
            else:
                # Elevation and station ID channels are standardized too.
                # The resulting ID values can differ from the original zeros and ones.
                mean_val = float(np.nanmean(valid_vals))
                std_val = float(np.nanstd(valid_vals))
                if std_val < eps:
                    std_val = eps
                normalized_features[..., k] = (node_features[..., k] - mean_val) / std_val
                feature_stats[f'feat_{k}'] = {'mean': mean_val, 'std': std_val, 'log_transformed': False}
        else:
            normalized_features[..., k] = 0.0
            feature_stats[f'feat_{k}'] = {'mean': 0.0, 'std': 1.0, 'log_transformed': False}


    if np.isnan(normalized_features).any():
        normalized_features = np.nan_to_num(normalized_features, nan=0.0)

    return normalized_features, feature_stats

def normalize_targets(targets, target_mask, eps=1e-8):
    """
    Standardize log1p streamflow separately for each hydrological station.
    Use its valid training targets to fit the statistics needed for inversion.
    """
    targets = targets.astype(np.float32)

    normalized_targets = targets.copy()
    target_stats = {}
    T, H = targets.shape
    logger = get_logger()

    for j in range(H):
        valid_data = targets[target_mask[:, j], j]
        if valid_data.size > 0:
            valid_data_log = np.log1p(np.maximum(valid_data, 0.0))

            mean_val = float(np.mean(valid_data_log))
            std_val = float(np.std(valid_data_log))
            if std_val < eps:
                std_val = eps

            col_log = np.log1p(np.maximum(targets[:, j], 0.0))
            normalized_targets[:, j] = (col_log - mean_val) / std_val

            target_stats[f'hydro_{j}'] = {'mean': mean_val, 'std': std_val, 'log_transformed': True}
        else:
            # No valid training targets for this station. Use a zero-filled
            # training column and fallback statistics (mean 0, standard deviation 1).
            normalized_targets[:, j] = 0.0
            target_stats[f'hydro_{j}'] = {'mean': 0.0, 'std': 1.0, 'log_transformed': True}

    return normalized_targets, target_stats
            
def load_station_metadata(raw_data_path):
    """Preserve station row order for node indices and hydrological target columns."""

    meteo_stations = pd.read_csv(os.path.join(raw_data_path, "meteorological_stations.csv"))
    hydro_stations = pd.read_csv(os.path.join(raw_data_path, "hydrological_stations.csv"))

    meteo_coords = meteo_stations[['lat', 'lon', 'elevation']].values.tolist()
    hydro_coords = hydro_stations[['lat', 'lon', 'elevation']].values.tolist()
    
    return meteo_coords, hydro_coords, meteo_stations, hydro_stations

def load_time_series_data(raw_data_path, meteo_stations, hydro_stations, config):
    """
    Align node inputs and future streamflow targets on the shared date sequence.
    Return the original observation masks and the unshifted input dates.
    """
    meteo_data = pd.read_csv(
        os.path.join(raw_data_path, "meteorological_data.csv"),
        usecols=[
            'date',
            'station_id',
            'precip',
            'temp',
            'humidity'
        ],
        parse_dates=['date'],
        na_values=['', ' ']
    )

    hydro_data = pd.read_csv(
        os.path.join(raw_data_path, "hydrological_data.csv"),
        usecols=[
            'date',
            'station_id',
            'runoff'
        ],
        parse_dates=['date'],
        na_values=['', ' ']
    )

    for col in meteo_data.columns:
        if col not in ['date', 'station_id']:
            meteo_data[col] = pd.to_numeric(meteo_data[col], errors='coerce')
    for col in hydro_data.columns:
        if col not in ['date', 'station_id']:
            hydro_data[col] = pd.to_numeric(hydro_data[col], errors='coerce')
    
    # Keep dates present in both tables.
    # A step spans one calendar day only if these dates are consecutive.
    all_dates = sorted(set(meteo_data['date']) & set(hydro_data['date']))
    if len(all_dates) == 0:
        raise ValueError("The meteorological and hydrological data have no dates in common.")

    lead_time = config['data'].get('predict_lead_time', 0)
    num_samples = len(all_dates) - lead_time
    if num_samples <= 0:
        raise ValueError(f"The number of shared dates ({len(all_dates)}) must exceed the forecast lead time (lead_time={lead_time}).")
    
    num_meteo = len(meteo_stations)
    num_hydro = len(hydro_stations)

    meteo_feature_map = {
        'precip': 'precip',
        'temp': 'temp',
        'humidity': 'humidity',
        'elev': 'elevation'
    }

    hydro_feature_map = {
        'runoff': 'runoff',
        'elev': 'elevation'
    }

    all_config_features = config['data']['node_features']

    known_csv_keys = set(meteo_feature_map.keys()) | set(hydro_feature_map.keys())
    
    physical_features = []
    for f in all_config_features:
        if f in known_csv_keys or f.startswith('id_'):
            physical_features.append(f)
        else:
            pass
    print(f"Preprocessing | Configured features = {len(all_config_features)} | Stored features = {len(physical_features)}")

    total_features_count = len(physical_features) 
    
    # Reserve the last num_hydro columns for one-hot station IDs.
    # Meteorological nodes have all-zero ID vectors before standardization.
    num_original_features = total_features_count - num_hydro

    node_features = np.full((num_samples, num_meteo + num_hydro, total_features_count), np.nan, dtype=np.float32)
    feature_mask = np.zeros((num_samples, num_meteo + num_hydro, total_features_count), dtype=bool)
    targets = np.full((num_samples, num_hydro), np.nan, dtype=np.float32)
    target_mask = np.zeros((num_samples, num_hydro), dtype=bool)

    # Store input dates. Each target comes from lead_time
    # steps later in the shared date sequence.
    sample_dates = all_dates[:num_samples]
    for i, station_id in enumerate(meteo_stations['station_id']):

        station_meteo = meteo_data[meteo_data['station_id'] == station_id]  

        physical_feature_names = physical_features[:num_original_features]
        
        for j, feature_name in enumerate(physical_feature_names):

            if feature_name == 'elev':  
                elev = meteo_stations[meteo_stations['station_id'] == station_id]['elevation'].iloc[0]
                node_features[:, i, j] = elev
                feature_mask[:, i, j] = True 
            elif feature_name in meteo_feature_map: 
                feature_col = meteo_feature_map[feature_name]
                if feature_col in station_meteo.columns:
                    for t, date in enumerate(sample_dates):
                        val = station_meteo[station_meteo['date'] == date][feature_col]
                        if len(val) > 0:
                            v = val.iloc[0]
                            if pd.notna(v):
                                node_features[t, i, j] = v
                                feature_mask[t, i, j] = True

        node_features[:, i, num_original_features:] = 0.0
        feature_mask[:, i, num_original_features:] = True

    target_col = 'runoff'
    
    for i, station_id in enumerate(hydro_stations['station_id']):
        station_hydro = hydro_data[hydro_data['station_id'] == station_id]
        hydro_idx = num_meteo + i

        physical_feature_names = physical_features[:num_original_features]
        
        for j, feature_name in enumerate(physical_feature_names):
            if feature_name == 'elev':
                elev = hydro_stations[hydro_stations['station_id'] == station_id]['elevation'].iloc[0]
                node_features[:, hydro_idx, j] = elev
                feature_mask[:, hydro_idx, j] = True

            elif feature_name in hydro_feature_map:
                feature_col = hydro_feature_map[feature_name]
                if feature_col in station_hydro.columns:
                    for t, date in enumerate(sample_dates):
                        val = station_hydro[station_hydro['date'] == date][feature_col]
                        if len(val) > 0:
                            v = val.iloc[0]
                            if pd.notna(v):
                                node_features[t, hydro_idx, j] = v
                                feature_mask[t, hydro_idx, j] = True

        node_features[:, hydro_idx, num_original_features:] = 0.0

        target_id_col = num_original_features + i
        node_features[:, hydro_idx, target_id_col] = 1.0
        feature_mask[:, hydro_idx, num_original_features:] = True

        if target_col in station_hydro.columns:
            
            for t in range(num_samples):
                target_date_idx = t + lead_time
                target_date = all_dates[target_date_idx]
                
                val_series = station_hydro[station_hydro['date'] == target_date][target_col]
                
                if len(val_series) > 0:
                    v = val_series.iloc[0]
                    if pd.notna(v):
                        targets[t, i] = v
                        target_mask[t, i] = True
    
    # Impute the full series before splitting. Missing inputs can use observations after the forecast issue date.
    node_features = fill_missing_values_with_mask(node_features, feature_mask)
    # Fill target gaps to keep the array numeric.
    # The original target mask excludes imputed values from loss and evaluation.
    targets = fill_missing_values_with_mask_2d(targets, target_mask)

    print(f"Node features contain NaN after imputation = {np.isnan(node_features).any()}")
    print("Imputation complete. Standardization statistics will be computed from the training set after the split.")
    print(f"Loaded observations for {len(all_dates)} time steps.")
    print(f"   Number of features per node = {node_features.shape[2]}")

    assert node_features.shape == feature_mask.shape, f"Feature and mask shapes differ. Features = {node_features.shape}, mask = {feature_mask.shape}."
    assert targets.shape == target_mask.shape, f"Target and mask shapes differ. Targets = {targets.shape}, mask = {target_mask.shape}."

    assert node_features.shape[0] == targets.shape[0], f"Time step counts differ. Features = {node_features.shape[0]}, targets = {targets.shape[0]}."

    return node_features, targets, sample_dates, feature_mask, target_mask, physical_features

def fill_missing_values_with_mask(data, mask):
    """
    Fill each gap with the mean of the nearest observations on either side.
    At a boundary, average up to two observations on the available side.
    Use zero if the node has no observations for that feature.
    """
    assert data.ndim == 3, f"fill_missing_values_with_mask requires 3D data. Received data.ndim = {data.ndim}."
    assert mask.ndim == 3, f"fill_missing_values_with_mask requires a 3D mask. Received mask.ndim = {mask.ndim}."

    T, N, F = data.shape

    for j in range(N):
        for k in range(F):
            obs_idx = np.where(mask[:, j, k])[0]
            if obs_idx.size == 0:

                data[:, j, k] = 0.0
                continue

            for t in range(T):
                if mask[t, j, k]:
                    continue

                prev_candidates = obs_idx[obs_idx < t]
                next_candidates = obs_idx[obs_idx > t]

                prev_idx = prev_candidates[-1] if prev_candidates.size > 0 else None
                next_idx = next_candidates[0] if next_candidates.size > 0 else None

                if prev_idx is not None and next_idx is not None:
                    v_prev = data[prev_idx, j, k]
                    v_next = data[next_idx, j, k]
                    data[t, j, k] = np.nanmean([v_prev, v_next])
                elif prev_idx is None and next_idx is not None:
                    next_two = next_candidates[:2]
                    if next_two.size >= 2:
                        v1 = data[next_two[0], j, k]
                        v2 = data[next_two[1], j, k]
                        data[t, j, k] = np.nanmean([v1, v2])
                    else:
                        data[t, j, k] = data[next_two[0], j, k]
                elif prev_idx is not None and next_idx is None:
                    prev_two = prev_candidates[-2:]
                    if prev_two.size >= 2:
                        v1 = data[prev_two[0], j, k]
                        v2 = data[prev_two[1], j, k]
                        data[t, j, k] = np.nanmean([v1, v2])
                    else:
                        data[t, j, k] = data[prev_candidates[-1], j, k]
                else:
                    data[t, j, k] = 0.0

    if np.isnan(data).any():
        print("Warning | fill_missing_values_with_mask replaced all remaining NaN values with zero.")
        data = np.nan_to_num(data, nan=0.0)

    return data

def fill_missing_values_with_mask_2d(data, mask):

    assert data.ndim == 2, f"fill_missing_values_with_mask_2d requires 2D data. Received data.ndim = {data.ndim}."
    assert mask.ndim == 2, f"fill_missing_values_with_mask_2d requires a 2D mask. Received mask.ndim = {mask.ndim}."

    T, H = data.shape

    for h in range(H):
        obs_idx = np.where(mask[:, h])[0]
        if obs_idx.size == 0:

            data[:, h] = 0.0
            continue

        for t in range(T):
            if mask[t, h]:
                continue

            prev_candidates = obs_idx[obs_idx < t]
            next_candidates = obs_idx[obs_idx > t]

            prev_idx = prev_candidates[-1] if prev_candidates.size > 0 else None
            next_idx = next_candidates[0] if next_candidates.size > 0 else None

            if prev_idx is not None and next_idx is not None:
                v_prev = data[prev_idx, h]
                v_next = data[next_idx, h]
                data[t, h] = np.nanmean([v_prev, v_next])
            elif prev_idx is None and next_idx is not None:

                next_two = next_candidates[:2]
                if next_two.size >= 2:
                    v1 = data[next_two[0], h]
                    v2 = data[next_two[1], h]
                    data[t, h] = np.nanmean([v1, v2])
                else:
                    data[t, h] = data[next_two[0], h]
            elif prev_idx is not None and next_idx is None:

                prev_two = prev_candidates[-2:]
                if prev_two.size >= 2:
                    v1 = data[prev_two[0], h]
                    v2 = data[prev_two[1], h]
                    data[t, h] = np.nanmean([v1, v2])
                else:
                    data[t, h] = data[prev_idx, h]
            else:
                data[t, h] = 0.0

    if np.isnan(data).any():
        print("Warning | fill_missing_values_with_mask_2d replaced all remaining NaN values with zero.")
        data = np.nan_to_num(data, nan=0.0)

    return data
def split_data_by_time(node_features, targets, feature_mask, target_mask, dates, split_ratio):
    """
    Split aligned input and target rows chronologically
    before building windows within each split.
    """
    n_samples = len(node_features)
    train_end = int(n_samples * split_ratio['train'])
    val_end = int(n_samples * (split_ratio['train'] + split_ratio['val']))

    X_train = node_features[:train_end]
    X_val = node_features[train_end:val_end]
    X_test = node_features[val_end:]

    y_train = targets[:train_end]
    y_val = targets[train_end:val_end]
    y_test = targets[val_end:]

    mask_train = feature_mask[:train_end]
    mask_val = feature_mask[train_end:val_end]
    mask_test = feature_mask[val_end:]

    target_mask_train = target_mask[:train_end]
    target_mask_val = target_mask[train_end:val_end]
    target_mask_test = target_mask[val_end:]

    train_dates = dates[:train_end]
    val_dates = dates[train_end:val_end]
    test_dates = dates[val_end:]
    
    return X_train, y_train, X_val, y_val, X_test, y_test, \
           mask_train, mask_val, mask_test, \
           target_mask_train, target_mask_val, target_mask_test, \
           train_dates, val_dates, test_dates

def save_data(data_path, X_train, y_train, X_val, y_val, X_test, y_test, 
              meteo_coords, hydro_coords, meteo_station_ids, hydro_station_ids,
              mask_train, mask_val, mask_test,
              target_mask_train, target_mask_val, target_mask_test,
              train_dates, val_dates, test_dates, feature_stats=None, target_stats=None):

    os.makedirs(data_path, exist_ok=True)

    np.save(f"{data_path}/train_node_features.npy", X_train)
    np.save(f"{data_path}/val_node_features.npy", X_val)
    np.save(f"{data_path}/test_node_features.npy", X_test)

    np.save(f"{data_path}/train_targets.npy", y_train)
    np.save(f"{data_path}/val_targets.npy", y_val)
    np.save(f"{data_path}/test_targets.npy", y_test)

    np.save(f"{data_path}/train_feature_mask.npy", mask_train)
    np.save(f"{data_path}/val_feature_mask.npy", mask_val)
    np.save(f"{data_path}/test_feature_mask.npy", mask_test)

    np.save(f"{data_path}/train_target_mask.npy", target_mask_train)
    np.save(f"{data_path}/val_target_mask.npy", target_mask_val)
    np.save(f"{data_path}/test_target_mask.npy", target_mask_test)

    np.save(f"{data_path}/meteo_coords.npy", np.array(meteo_coords))
    np.save(f"{data_path}/hydro_coords.npy", np.array(hydro_coords))

    np.save(f"{data_path}/meteo_station_ids.npy", np.array(meteo_station_ids))
    np.save(f"{data_path}/hydro_station_ids.npy", np.array(hydro_station_ids))

    np.save(f"{data_path}/train_dates.npy", np.array(train_dates, dtype=object))
    np.save(f"{data_path}/val_dates.npy", np.array(val_dates, dtype=object))
    np.save(f"{data_path}/test_dates.npy", np.array(test_dates, dtype=object))

    if feature_stats is not None:
        np.save(f"{data_path}/feature_stats.npy", feature_stats)
    if target_stats is not None:
        np.save(f"{data_path}/target_stats.npy", target_stats)
    
    print(f"Saved preprocessed data, masks and standardization statistics to {data_path}")

def apply_feature_stats(X, stats):

    Xn = X.copy().astype(np.float32)

    if Xn.ndim == 2:
        Xn = Xn.reshape(Xn.shape[0], Xn.shape[1], 1)
    T, N, F = Xn.shape
    for k in range(F):
        s = stats.get(f'feat_{k}', {'mean': 0.0, 'std': 1.0, 'log_transformed': False})
        mean = float(s.get('mean', 0.0))
        std = float(s.get('std', 1.0))
        is_log = s.get('log_transformed', False)
        
        if std == 0:
            std = 1.0
            
        col_data = Xn[..., k]
        if is_log:
            col_data = np.maximum(col_data, 0.0)
            col_data = np.log1p(col_data)
        Xn[..., k] = (col_data - mean) / std
        
    Xn = np.nan_to_num(Xn, nan=0.0)
    return Xn if X.ndim == 3 else Xn.reshape(Xn.shape[0], Xn.shape[1])
    
def apply_target_stats(y, stats):

    yn = y.copy().astype(np.float32)
    if yn.ndim == 1:
        yn = yn.reshape(-1, 1)
    T, H = yn.shape
    for j in range(H):
        s = stats.get(f'hydro_{j}', {'mean': 0.0, 'std': 1.0})
        mean = float(s.get('mean', 0.0)); std = float(s.get('std', 1.0))

        is_log = s.get('log_transformed', False)

        col_data = yn[:, j]
        
        if is_log:
            col_data = np.maximum(col_data, 0.0) 
            col_data = np.log1p(col_data)
            
        if std == 0:
            std = 1.0
            
        yn[:, j] = (col_data - mean) / std
        
    yn = np.nan_to_num(yn, nan=0.0)
    return yn.ravel() if y.ndim == 1 else yn   

def main():

    logger = get_logger()
    logger.info(f"RUN START pid={os.getpid()} time={datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    with open('config/default.yaml', 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    raw_data_path = "data/raw"
    data_path = "data/processed"
    # This single file triggers cache reuse. Rebuild the processed data after changing
    # raw inputs, station order, features, forecast lead time or split ratios.
    if os.path.exists(f"{data_path}/train_node_features.npy"):
        print("Preprocessed data already exist. Skipping preprocessing.")
        return
    split_ratio = config.get('split_ratio', {'train': 0.7, 'val': 0.15, 'test': 0.15})
    
    meteo_coords, hydro_coords, meteo_stations_df, hydro_stations_df = load_station_metadata(raw_data_path)

    meteo_station_ids = meteo_stations_df['station_id'].tolist()
    hydro_station_ids = hydro_stations_df['station_id'].tolist()
    
    (
        node_features,
        targets,
        dates,
        feature_mask,
        target_mask,
        physical_features
    ) = load_time_series_data(
        raw_data_path,
        meteo_stations_df,
        hydro_stations_df,
        config
    )
    
    X_train, y_train, X_val, y_val, X_test, y_test, \
    mask_train, mask_val, mask_test, \
    target_mask_train, target_mask_val, target_mask_test, \
    train_dates, val_dates, test_dates = split_data_by_time(
        node_features, targets, feature_mask, target_mask, dates, split_ratio
    )

    assert X_train.ndim == 3 and X_val.ndim == 3 and X_test.ndim == 3, "node features must be 3D (T,N,F)"
    assert y_train.ndim == 2 and y_val.ndim == 2 and y_test.ndim == 2, "targets must be 2D (T,H)"
    assert mask_train.shape == X_train.shape and mask_val.shape == X_val.shape and mask_test.shape == X_test.shape, "feature masks must match X shapes"
    assert target_mask_train.shape == y_train.shape and target_mask_val.shape == y_val.shape and target_mask_test.shape == y_test.shape, "target masks must match y shapes"

    if mask_train.dtype != np.bool_:
        mask_train = mask_train.astype(bool)
        mask_val = mask_val.astype(bool)
        mask_test = mask_test.astype(bool)
    if target_mask_train.dtype != np.bool_:
        target_mask_train = target_mask_train.astype(bool)
        target_mask_val = target_mask_val.astype(bool)
        target_mask_test = target_mask_test.astype(bool)

    obs_rate = target_mask_train.sum(axis=0) / max(1, target_mask_train.shape[0])
    print(f"train target obs rate per station — min:{float(obs_rate.min()):.3f} mean:{float(obs_rate.mean()):.3f} median:{float(np.median(obs_rate)):.3f} max:{float(obs_rate.max()):.3f}")
    low_obs_idx = np.where(obs_rate < 0.1)[0]
    if low_obs_idx.size > 0:
        print(f"{low_obs_idx.size} hydro stations have very low obs rate (<10%): indices {low_obs_idx.tolist()}")


    # Fit input and target statistics on the training split only.
    # Reuse them for validation and testing.
    X_train_norm, feature_stats = normalize_features(X_train, mask_train, feature_names=physical_features)
    X_train = X_train_norm

    X_val = apply_feature_stats(X_val, feature_stats)
    X_test = apply_feature_stats(X_test, feature_stats)

    y_train, target_stats = normalize_targets(
        y_train,
        target_mask_train
    )

    y_val = apply_target_stats(
        y_val,
        target_stats
    )

    y_test = apply_target_stats(
        y_test,
        target_stats
    )

    assert X_train.shape[0] == len(train_dates)
    assert X_val.shape[0] == len(val_dates)
    assert X_test.shape[0] == len(test_dates)
    assert y_train.shape[0] == X_train.shape[0]
    
    save_data(data_path, X_train, y_train, X_val, y_val, X_test, y_test,
              meteo_coords, hydro_coords,
              meteo_station_ids, hydro_station_ids,
              mask_train, mask_val, mask_test,
              target_mask_train, target_mask_val, target_mask_test,
              train_dates, val_dates, test_dates,
              feature_stats=feature_stats, target_stats=target_stats)
if __name__ == "__main__":
    main()