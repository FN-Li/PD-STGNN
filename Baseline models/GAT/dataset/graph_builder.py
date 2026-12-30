"""Build directed station graphs in a reproducible edge order."""

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data
from utils.logger import get_logger

logger = get_logger()


def _parse_bool_flag(v):
    if isinstance(v, str):
        return v.strip().lower() in ("true", "1", "yes", "y", "t")
    if isinstance(v, (int, float)):
        return bool(v)
    return bool(v)


def haversine_km(lat1, lon1, lat2, lon2):
    """Calculate great-circle distance in kilometers from coordinates in degrees."""
    lat1_r, lon1_r, lat2_r, lon2_r = map(np.radians, (lat1, lon1, lat2, lon2))
    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = np.sin(dlat * 0.5) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon * 0.5) ** 2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1.0 - a))
    return 6371.0 * c


class HydroGraphBuilder:
    """Assign meteorological nodes first and hydrological nodes second, in metadata order."""

    def __init__(
        self,
        meteo_coords,
        hydro_coords,
        meteo_station_ids=None,
        hydro_station_ids=None,
        add_self_loops=True,
        meteo_to_hydro_mode="distance_elevation",
        meteo_max_distance_km=50,
        meteo_topology_file=None,
        hydro_to_hydro_mode="distance_elevation",
        hydro_max_distance_km=200,
        hydro_topology_file=None,
    ):
        self.meteo_coords = np.array(meteo_coords, dtype=np.float32)
        self.hydro_coords = np.array(hydro_coords, dtype=np.float32)
        self.num_meteo = len(meteo_coords)
        self.num_hydro = len(hydro_coords)
        self.num_nodes = self.num_meteo + self.num_hydro
        self.add_self_loops = add_self_loops
        self.meteo_to_hydro_mode = meteo_to_hydro_mode
        self.meteo_max_distance_km = meteo_max_distance_km
        self.meteo_topology_file = meteo_topology_file
        self.hydro_to_hydro_mode = hydro_to_hydro_mode
        self.hydro_max_distance_km = hydro_max_distance_km
        self.hydro_topology_file = hydro_topology_file
        all_elevs = np.concatenate([self.meteo_coords[:, 2], self.hydro_coords[:, 2]])
        max_elev = np.max(all_elevs)
        min_elev = np.min(all_elevs)
        self.max_elev_diff = float(max_elev - min_elev) + 100.0
        self.max_dist_norm = max(meteo_max_distance_km, hydro_max_distance_km, 1.0)
        if meteo_station_ids is not None:
            self.meteo_id_to_idx = {id_: idx for idx, id_ in enumerate(meteo_station_ids)}
        else:
            self.meteo_id_to_idx = {f"M{i:03d}": i for i in range(self.num_meteo)}
        if hydro_station_ids is not None:
            self.hydro_id_to_idx = {id_: idx for idx, id_ in enumerate(hydro_station_ids)}
        else:
            self.hydro_id_to_idx = {f"H{i:03d}": i for i in range(self.num_hydro)}

    def _create_meteo_to_hydro_topology(self):
        topology = {}
        if self.meteo_to_hydro_mode == "full":
            for i in range(self.num_meteo):
                for j in range(self.num_hydro):
                    topology[f"meteo_{i}_to_hydro_{j}"] = True
        elif self.meteo_to_hydro_mode == "distance_elevation":
            for i in range(self.num_meteo):
                meteo = self.meteo_coords[i]
                valid_hydro_stations = []
                for j in range(self.num_hydro):
                    hydro = self.hydro_coords[j]
                    dist = haversine_km(meteo[0], meteo[1], hydro[0], hydro[1])
                    if meteo[2] > hydro[2] and dist <= self.meteo_max_distance_km:
                        valid_hydro_stations.append((j, dist))
                if valid_hydro_stations:
                    closest_hydro = min(valid_hydro_stations, key=lambda x: x[1])[0]
                    for j in range(self.num_hydro):
                        topology[f"meteo_{i}_to_hydro_{j}"] = j == closest_hydro
                else:
                    for j in range(self.num_hydro):
                        topology[f"meteo_{i}_to_hydro_{j}"] = False
        elif self.meteo_to_hydro_mode == "custom_file":
            if self.meteo_topology_file is None:
                raise ValueError("custom_file mode requires meteo_topology_file.")
            topology.update(self._load_custom_meteo_to_hydro_topology(self.meteo_topology_file))
        return topology

    def _create_hydro_to_hydro_topology(self):
        topology = {}
        if self.hydro_to_hydro_mode == "full":
            for i in range(self.num_hydro):
                for j in range(self.num_hydro):
                    if i != j:
                        topology[f"hydro_{i}_to_hydro_{j}"] = True
                    else:
                        topology[f"hydro_{i}_to_hydro_{j}"] = False
        elif self.hydro_to_hydro_mode == "distance_elevation":
            for i in range(self.num_hydro):
                hydro_i = self.hydro_coords[i]
                for j in range(self.num_hydro):
                    if i != j:
                        hydro_j = self.hydro_coords[j]
                        dist = haversine_km(hydro_i[0], hydro_i[1], hydro_j[0], hydro_j[1])
                        elev_diff = hydro_i[2] - hydro_j[2]
                        if elev_diff > 0 and dist <= self.hydro_max_distance_km:
                            topology[f"hydro_{i}_to_hydro_{j}"] = True
                        else:
                            topology[f"hydro_{i}_to_hydro_{j}"] = False
                    else:
                        topology[f"hydro_{i}_to_hydro_{j}"] = False
        elif self.hydro_to_hydro_mode == "custom_file":
            if self.hydro_topology_file is None:
                raise ValueError("custom_file mode requires hydro_topology_file.")
            topology.update(self._load_custom_hydro_to_hydro_topology(self.hydro_topology_file))
        return topology

    def _load_custom_meteo_to_hydro_topology(self, meteo_topology_file):
        df = pd.read_csv(meteo_topology_file)
        topology = {}
        for _, row in df.iterrows():
            meteo_idx = self._get_station_index(row["meteo_station_id"], "meteo")
            hydro_idx = self._get_station_index(row["hydro_station_id"], "hydro")
            if meteo_idx is not None and hydro_idx is not None:
                topology[f"meteo_{meteo_idx}_to_hydro_{hydro_idx}"] = _parse_bool_flag(
                    row.get("connects", row.get("connect", True))
                )
            else:
                logger.warning(
                    "Unrecognized station ID: %s or %s",
                    row.get("meteo_station_id"),
                    row.get("hydro_station_id"),
                )
        for i in range(self.num_meteo):
            for j in range(self.num_hydro):
                key = f"meteo_{i}_to_hydro_{j}"
                if key not in topology:
                    topology[key] = False
        return topology

    def _load_custom_hydro_to_hydro_topology(self, hydro_topology_file):
        df = pd.read_csv(hydro_topology_file)
        topology = {}
        for _, row in df.iterrows():
            src_idx = self._get_station_index(row["source_station_id"], "hydro")
            tgt_idx = self._get_station_index(row["target_station_id"], "hydro")
            if src_idx is not None and tgt_idx is not None:
                topology[f"hydro_{src_idx}_to_hydro_{tgt_idx}"] = _parse_bool_flag(
                    row.get("connects", row.get("connect", True))
                )
            else:
                logger.warning(
                    "Unrecognized station ID: %s or %s",
                    row.get("source_station_id"),
                    row.get("target_station_id"),
                )
        for i in range(self.num_hydro):
            for j in range(self.num_hydro):
                if i != j:
                    key = f"hydro_{i}_to_hydro_{j}"
                    if key not in topology:
                        topology[key] = False
        return topology

    def _get_station_index(self, station_id, station_type):
        if station_type == "meteo":
            return self.meteo_id_to_idx.get(station_id, None)
        else:
            return self.hydro_id_to_idx.get(station_id, None)

    def build_graph(self, node_features):
        """Build weather-to-gauge edges, upstream-to-downstream edges and self-loops."""
        # Keep the original six attributes for dataset compatibility. The baseline
        # GATConv receives edge_index and node features only.
        if getattr(node_features, "shape", None) is None:
            raise ValueError(
                "node_features must be array-like with shape (num_nodes, num_features)"
            )
        if int(node_features.shape[0]) != self.num_nodes:
            raise ValueError(
                f"node_features length mismatch: got {node_features.shape[0]}, expected {self.num_nodes}"
            )
        x = torch.tensor(node_features, dtype=torch.float)
        edge_index = []
        edge_attr = []
        meteo_to_hydro_topo = self._create_meteo_to_hydro_topology()
        hydro_to_hydro_topo = self._create_hydro_to_hydro_topology()
        for i in range(self.num_meteo):
            for j in range(self.num_hydro):
                connection_key = f"meteo_{i}_to_hydro_{j}"
                should_connect = meteo_to_hydro_topo.get(connection_key, True)
                if should_connect:
                    src = i
                    tgt = self.num_meteo + j
                    edge_index.append([src, tgt])
                    meteo = self.meteo_coords[i]
                    hydro = self.hydro_coords[j]
                    dist = haversine_km(meteo[0], meteo[1], hydro[0], hydro[1])
                    elev_diff = meteo[2] - hydro[2]
                    norm_dist = dist / self.max_dist_norm
                    norm_elev = elev_diff / self.max_elev_diff
                    slope = elev_diff / (dist * 1000.0 + 1e-06)
                    inv_dist = 1.0 / (dist + 0.1)
                    norm_river_len = 0.0
                    is_self = 0.0
                    edge_attr.append(
                        [norm_dist, norm_elev, slope, inv_dist, norm_river_len, is_self]
                    )
        for i in range(self.num_hydro):
            for j in range(self.num_hydro):
                if i != j:
                    connection_key = f"hydro_{i}_to_hydro_{j}"
                    should_connect = hydro_to_hydro_topo.get(connection_key, False)
                    if should_connect:
                        src = self.num_meteo + i
                        tgt = self.num_meteo + j
                        edge_index.append([src, tgt])
                        hydro_i = self.hydro_coords[i]
                        hydro_j = self.hydro_coords[j]
                        dist = haversine_km(hydro_i[0], hydro_i[1], hydro_j[0], hydro_j[1])
                        elev_diff = hydro_i[2] - hydro_j[2]
                        # This legacy proxy is neither measured channel length nor a GAT input.
                        river_length = dist * 0.8
                        norm_dist = dist / self.max_dist_norm
                        norm_elev = elev_diff / self.max_elev_diff
                        slope = elev_diff / (dist * 1000.0 + 1e-06)
                        inv_dist = 1.0 / (dist + 0.1)
                        norm_river_len = river_length / self.max_dist_norm
                        is_self = 0.0
                        edge_attr.append(
                            [norm_dist, norm_elev, slope, inv_dist, norm_river_len, is_self]
                        )
        if self.add_self_loops:
            for i in range(self.num_nodes):
                edge_index.append([i, i])
                edge_attr.append([0.0, 0.0, 0.0, 1.0, 0.0, 1.0])
        if len(edge_index) != len(edge_attr):
            logger.warning(
                "edge_index (%d) and edge_attr (%d) length mismatch. Trimming to the shorter length.",
                len(edge_index),
                len(edge_attr),
            )
            m = min(len(edge_index), len(edge_attr))
            edge_index = edge_index[:m]
            edge_attr = edge_attr[:m]
        if len(edge_index) == 0:
            edge_index = torch.empty((2, 0), dtype=torch.long)
        else:
            edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
        if len(edge_attr) == 0:
            edge_attr = torch.empty((0, 6), dtype=torch.float)
        else:
            edge_attr = torch.tensor(edge_attr, dtype=torch.float)
        return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)

    @property
    def hydro_node_indices(self):
        return list(range(self.num_meteo, self.num_nodes))
