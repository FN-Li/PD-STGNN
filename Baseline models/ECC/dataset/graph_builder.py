"""Build a directed station graph and cache its connectivity and static ECC attributes."""

import os

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data
from utils.logger import get_logger

logger = get_logger()
DEFAULT_EDGE_FEATURES = ["norm_dist_euclidean", "is_meteo_to_hydro", "is_hydro_to_hydro", "is_self"]


def _parse_bool_flag(v):
    if isinstance(v, str):
        return v.strip().lower() in ("true", "1", "yes", "y", "t")
    if isinstance(v, (int, float)):
        return bool(v)
    return bool(v)


def haversine_km(lat1, lon1, lat2, lon2):
    """Return the great-circle distance in km for coordinates in degrees."""
    lat1_r, lon1_r, lat2_r, lon2_r = map(np.radians, (lat1, lon1, lat2, lon2))
    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = np.sin(dlat * 0.5) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon * 0.5) ** 2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1.0 - a))
    return 6371.0 * c


class HydroGraphBuilder:
    """Index weather stations first, followed by gauges in metadata row order."""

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
        edge_features=None,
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
        self.edge_features = edge_features or DEFAULT_EDGE_FEATURES
        self.edge_attr_dim = len(self.edge_features)
        # The historical field norm_dist_euclidean is a scaled Haversine distance.
        # Both distance settings determine its scale, including in custom_file mode.
        self.max_dist_norm = max(meteo_max_distance_km, hydro_max_distance_km, 1.0)
        self.meteo_station_ids = (
            list(meteo_station_ids)
            if meteo_station_ids is not None
            else [f"M{i:03d}" for i in range(self.num_meteo)]
        )
        self.hydro_station_ids = (
            list(hydro_station_ids)
            if hydro_station_ids is not None
            else [f"H{i:03d}" for i in range(self.num_hydro)]
        )
        self.meteo_id_to_idx = {id_: idx for idx, id_ in enumerate(self.meteo_station_ids)}
        self.hydro_id_to_idx = {id_: idx for idx, id_ in enumerate(self.hydro_station_ids)}
        self.hydro_edge_info = {}
        if hydro_topology_file:
            self.hydro_edge_info = self._load_hydro_edge_info(hydro_topology_file)
        logger.info(f"Edge features ({self.edge_attr_dim}): {self.edge_features}")
        self._cached_edge_index = None
        self._cached_edge_attr = None
        self._cached_edge_records = None
        # The study uses the two CSV topology files. Explicitly configured alternative
        # modes retain the original connection rules.
        self.meteo_to_hydro_topo = self._create_meteo_to_hydro_topology()
        self.hydro_to_hydro_topo = self._create_hydro_to_hydro_topology()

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
                raise ValueError("custom_file mode requires meteo_topology_file")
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
                raise ValueError("custom_file mode requires hydro_topology_file")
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
                    "Unknown station ID: %s or %s",
                    row.get("meteo_station_id"),
                    row.get("hydro_station_id"),
                )
        for i in range(self.num_meteo):
            for j in range(self.num_hydro):
                key = f"meteo_{i}_to_hydro_{j}"
                if key not in topology:
                    topology[key] = False
        return topology

    def _load_hydro_edge_info(self, hydro_topology_file):
        df = pd.read_csv(hydro_topology_file)
        edge_info = {}
        for _, row in df.iterrows():
            src_idx = self._get_station_index(row["source_station_id"], "hydro")
            tgt_idx = self._get_station_index(row["target_station_id"], "hydro")
            if src_idx is None or tgt_idx is None:
                logger.warning(
                    "Invalid hydro station id: %s or %s",
                    row.get("source_station_id"),
                    row.get("target_station_id"),
                )
                continue
            edge_info[src_idx, tgt_idx] = {
                "connects": _parse_bool_flag(row.get("connects", row.get("connect", True)))
            }
        return edge_info

    def _load_custom_hydro_to_hydro_topology(self, hydro_topology_file):
        if self.hydro_edge_info:
            topology = {}
            for i in range(self.num_hydro):
                for j in range(self.num_hydro):
                    topology[f"hydro_{i}_to_hydro_{j}"] = (
                        False
                        if i == j
                        else bool(self.hydro_edge_info.get((i, j), {}).get("connects", False))
                    )
            return topology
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
                    "Invalid hydro station id: %s or %s",
                    row.get("source_station_id"),
                    row.get("target_station_id"),
                )
        for i in range(self.num_hydro):
            for j in range(self.num_hydro):
                topology.setdefault(f"hydro_{i}_to_hydro_{j}", False)
        return topology

    def _get_station_index(self, station_id, station_type):
        if station_type == "meteo":
            return self.meteo_id_to_idx.get(station_id, None)
        else:
            return self.hydro_id_to_idx.get(station_id, None)

    def _node_meta(self, index):
        if index < self.num_meteo:
            return (self.meteo_station_ids[index], "meteo")
        hydro_idx = index - self.num_meteo
        return (self.hydro_station_ids[hydro_idx], "hydro")

    def _edge_attr_from_dict(self, feat_dict):
        missing = [name for name in self.edge_features if name not in feat_dict]
        if missing:
            raise ValueError(f"Missing edge features: {missing}")
        return [float(feat_dict[name]) for name in self.edge_features]

    def _edge_record(self, src, tgt, edge_type, dist, edge_attr):
        source_station_id, source_type = self._node_meta(src)
        target_station_id, target_type = self._node_meta(tgt)
        row = {
            "source_index": src,
            "target_index": tgt,
            "source_station_id": source_station_id,
            "target_station_id": target_station_id,
            "source_type": source_type,
            "target_type": target_type,
            "edge_type": edge_type,
            "euclidean_distance_km": dist,
        }
        for idx, name in enumerate(self.edge_features):
            row[f"edge_attr_{idx}_{name}"] = edge_attr[idx]
        return row

    def build_graph(self, node_features):
        """Create edges in the original station order, then reuse them across windows."""
        x = torch.tensor(node_features, dtype=torch.float)
        if self._cached_edge_index is None or self._cached_edge_attr is None:
            edge_index = []
            edge_attr = []
            edge_records = []
            meteo_to_hydro_topo = self.meteo_to_hydro_topo
            hydro_to_hydro_topo = self.hydro_to_hydro_topo
            for i in range(self.num_meteo):
                for j in range(self.num_hydro):
                    if not meteo_to_hydro_topo.get(f"meteo_{i}_to_hydro_{j}", True):
                        continue
                    src = i
                    tgt = self.num_meteo + j
                    meteo = self.meteo_coords[i]
                    hydro = self.hydro_coords[j]
                    dist = float(haversine_km(meteo[0], meteo[1], hydro[0], hydro[1]))
                    feat_dict = {
                        "norm_dist_euclidean": dist / self.max_dist_norm,
                        "is_meteo_to_hydro": 1.0,
                        "is_hydro_to_hydro": 0.0,
                        "is_self": 0.0,
                    }
                    attr = self._edge_attr_from_dict(feat_dict)
                    edge_index.append([src, tgt])
                    edge_attr.append(attr)
                    edge_records.append(self._edge_record(src, tgt, "meteo_to_hydro", dist, attr))
            for i in range(self.num_hydro):
                for j in range(self.num_hydro):
                    if i == j or not hydro_to_hydro_topo.get(f"hydro_{i}_to_hydro_{j}", False):
                        continue
                    src = self.num_meteo + i
                    tgt = self.num_meteo + j
                    hydro_i = self.hydro_coords[i]
                    hydro_j = self.hydro_coords[j]
                    dist = float(haversine_km(hydro_i[0], hydro_i[1], hydro_j[0], hydro_j[1]))
                    feat_dict = {
                        "norm_dist_euclidean": dist / self.max_dist_norm,
                        "is_meteo_to_hydro": 0.0,
                        "is_hydro_to_hydro": 1.0,
                        "is_self": 0.0,
                    }
                    attr = self._edge_attr_from_dict(feat_dict)
                    edge_index.append([src, tgt])
                    edge_attr.append(attr)
                    edge_records.append(self._edge_record(src, tgt, "hydro_to_hydro", dist, attr))
            # Each node has its own zero-distance edge with a distinct type flag.
            if self.add_self_loops:
                for i in range(self.num_nodes):
                    feat_dict = {
                        "norm_dist_euclidean": 0.0,
                        "is_meteo_to_hydro": 0.0,
                        "is_hydro_to_hydro": 0.0,
                        "is_self": 1.0,
                    }
                    attr = self._edge_attr_from_dict(feat_dict)
                    edge_index.append([i, i])
                    edge_attr.append(attr)
                    edge_records.append(self._edge_record(i, i, "self", 0.0, attr))
            if len(edge_index) != len(edge_attr):
                raise ValueError(
                    f"edge_index ({len(edge_index)}) and edge_attr ({len(edge_attr)}) length mismatch"
                )
            if len(edge_index) == 0:
                edge_index = torch.empty((2, 0), dtype=torch.long)
            else:
                edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
            if len(edge_attr) == 0:
                edge_attr = torch.empty((0, self.edge_attr_dim), dtype=torch.float32)
            else:
                edge_attr = torch.tensor(edge_attr, dtype=torch.float32)
            if edge_attr.shape[1] != self.edge_attr_dim:
                raise ValueError(
                    f"edge_attr dim mismatch: got {edge_attr.shape[1]}, expected {self.edge_attr_dim}"
                )
            self._last_edge_records = edge_records
            self._cached_edge_index = edge_index
            self._cached_edge_attr = edge_attr
            self._cached_edge_records = edge_records
        return Data(x=x, edge_index=self._cached_edge_index, edge_attr=self._cached_edge_attr)

    def export_edge_table(self, save_path):
        """Write one row per directed edge in exactly the order used by the ECC layer."""
        if self._cached_edge_records is None:
            dummy_features = np.zeros((self.num_nodes, 1), dtype=np.float32)
            self.build_graph(dummy_features)
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        columns = [
            "source_index",
            "target_index",
            "source_station_id",
            "target_station_id",
            "source_type",
            "target_type",
            "edge_type",
            "euclidean_distance_km",
        ] + [f"edge_attr_{i}_{name}" for i, name in enumerate(self.edge_features)]
        pd.DataFrame(self._cached_edge_records or [], columns=columns).to_csv(
            save_path, index=False, encoding="utf-8-sig"
        )

    @property
    def hydro_node_indices(self):
        return list(range(self.num_meteo, self.num_nodes))
