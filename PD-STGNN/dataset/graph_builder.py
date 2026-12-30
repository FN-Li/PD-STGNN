import os
import torch
import numpy as np
from torch_geometric.data import Data
import pandas as pd
from utils.logger import get_logger

logger = get_logger()

DEFAULT_EDGE_FEATURES = [
    "norm_dist_euclidean",
    "norm_dist_river",
    "norm_elev",
    "atmo_slope",
    "river_slope",
    "inv_dist",
    "is_meteo_to_hydro",
    "is_hydro_to_hydro",
    "is_self",
    "has_real_river_info",
    "is_direct_reach",
    "norm_hop_count",
]

def _parse_bool_flag(v):
    if isinstance(v, str):
        return v.strip().lower() in ('true', '1', 'yes', 'y', 't')
    if isinstance(v, (int, float)):
        return bool(v)
    return bool(v)
def _parse_optional_positive_float(v):

    if v is None or pd.isna(v):
        return None
    try:
        value = float(v)
    except (TypeError, ValueError):
        return None
    if value <= 0 or np.isnan(value):
        return None
    return value


def _parse_float_or_zero(v):

    if v is None or pd.isna(v):
        return 0.0
    try:
        value = float(v)
    except (TypeError, ValueError):
        return 0.0
    if np.isnan(value):
        return 0.0
    return value

def haversine_km(lat1, lon1, lat2, lon2):

    lat1_r, lon1_r, lat2_r, lon2_r = map(np.radians, (lat1, lon1, lat2, lon2))
    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = np.sin(dlat * 0.5) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * (np.sin(dlon * 0.5) ** 2)
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1.0 - a))
    return 6371.0 * c


class HydroGraphBuilder:
    """
    Build directed meteorological-to-hydrological and hydrological-to-hydrological
    edges from the topology tables. Add self-loops separately when enabled.
    """
    def __init__(
        self,
        meteo_coords,
        hydro_coords,
        meteo_station_ids=None,
        hydro_station_ids=None,
        add_self_loops=True,
        *,
        meteo_topology_file,
        hydro_topology_file,
        distance_normalization_km,
        edge_features=None
    ):
        self.meteo_coords = np.array(meteo_coords, dtype=np.float32)
        self.hydro_coords = np.array(hydro_coords, dtype=np.float32)
        self.num_meteo = len(meteo_coords)
        self.num_hydro = len(hydro_coords)
        self.num_nodes = self.num_meteo + self.num_hydro
        self.add_self_loops = add_self_loops
        
        if not meteo_topology_file or not hydro_topology_file:
            raise ValueError(
                "Provide both topology files for meteorological-to-hydrological and hydrological-to-hydrological connections."
            )

        self.edge_features = edge_features or DEFAULT_EDGE_FEATURES
        self.edge_attr_dim = len(self.edge_features)
        # Scale signed elevation differences by the elevation
        # range across all stations plus 100 m.
        all_elevs = np.concatenate([self.meteo_coords[:, 2], self.hydro_coords[:, 2]])
        self.max_elev_diff = float(np.max(all_elevs) - np.min(all_elevs)) + 100.0
        self.max_dist_norm = float(
            distance_normalization_km
        )

        if (
            not np.isfinite(self.max_dist_norm)
            or self.max_dist_norm <= 0
        ):
            raise ValueError(
                "distance_normalization_km must be finite and positive."
            )

        self.meteo_station_ids = list(meteo_station_ids) if meteo_station_ids is not None else [
            f"M{i:03d}" for i in range(self.num_meteo)
        ]
        self.hydro_station_ids = list(hydro_station_ids) if hydro_station_ids is not None else [
            f"H{i:03d}" for i in range(self.num_hydro)
        ]
        self.meteo_id_to_idx = {id_: idx for idx, id_ in enumerate(self.meteo_station_ids)}
        self.hydro_id_to_idx = {id_: idx for idx, id_ in enumerate(self.hydro_station_ids)}

        self.hydro_edge_info = self._load_hydro_edge_info(
            hydro_topology_file
        )

        # Scale river length and hop count separately by their maxima across
        # connected station pairs with valid data. Use a minimum divisor of one.
        valid_river_lengths = [
            info["river_length_km"]
            for info in self.hydro_edge_info.values()
            if info.get("connects") and info.get("river_length_km") is not None
        ]
        self.max_river_length_km = max(valid_river_lengths) if valid_river_lengths else self.max_dist_norm
        self.max_river_length_km = max(float(self.max_river_length_km), 1.0)

        valid_hop_counts = [
            info["hop_count"]
            for info in self.hydro_edge_info.values()
            if info.get("connects") and info.get("hop_count", 0.0) > 0
        ]
        self.max_hop_count = max(valid_hop_counts) if valid_hop_counts else 1.0
        self.max_hop_count = max(float(self.max_hop_count), 1.0)
        logger.info(f"Edge features ({self.edge_attr_dim}): {self.edge_features}")

        self._cached_edge_index = None
        self._cached_edge_attr = None
        self._cached_edge_records = None
        self.meteo_to_hydro_topo = (
            self._load_custom_meteo_to_hydro_topology(
                meteo_topology_file
            )
        )

        self.hydro_to_hydro_topo = (
            self._load_custom_hydro_to_hydro_topology(
                hydro_topology_file
            )
        )
    
    def _load_custom_meteo_to_hydro_topology(self, meteo_topology_file):
        
        df = pd.read_csv(meteo_topology_file)
        
        topology = {}

        for _, row in df.iterrows():

            meteo_idx = self._get_station_index(row['meteo_station_id'], 'meteo')
            hydro_idx = self._get_station_index(row['hydro_station_id'], 'hydro')

            if meteo_idx is not None and hydro_idx is not None:
                topology[f"meteo_{meteo_idx}_to_hydro_{hydro_idx}"] = _parse_bool_flag(row.get('connects', row.get('connect', True)))
            else:
                logger.warning("Invalid station ID in the pair (meteorological = %s, hydrological = %s).", row.get('meteo_station_id'), row.get('hydro_station_id'))
        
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
            src_idx = self._get_station_index(row['source_station_id'], 'hydro')
            tgt_idx = self._get_station_index(row['target_station_id'], 'hydro')
            if src_idx is None or tgt_idx is None:
                logger.warning("Invalid hydro station id: %s or %s", row.get('source_station_id'), row.get('target_station_id'))
                continue

            edge_info[(src_idx, tgt_idx)] = {
                "connects": _parse_bool_flag(row.get('connects', row.get('connect', True))),
                "river_length_km": _parse_optional_positive_float(row.get('river_length_km')),
                "is_direct_reach": _parse_float_or_zero(row.get('is_direct_reach')),
                "hop_count": _parse_float_or_zero(row.get('hop_count')),
            }

        return edge_info

    def _load_custom_hydro_to_hydro_topology(self, hydro_topology_file):
        """
        Use connects to select edges. A single graph edge can span multiple reaches,
        with is_direct_reach indicating whether the connection is direct.
        """
        if self.hydro_edge_info:
            topology = {}
            for i in range(self.num_hydro):
                for j in range(self.num_hydro):
                    topology[f"hydro_{i}_to_hydro_{j}"] = False if i == j else bool(
                        self.hydro_edge_info.get((i, j), {}).get("connects", False)
                    )
            return topology

        df = pd.read_csv(hydro_topology_file)
        topology = {}
        for _, row in df.iterrows():
            src_idx = self._get_station_index(row['source_station_id'], 'hydro')
            tgt_idx = self._get_station_index(row['target_station_id'], 'hydro')
            if src_idx is not None and tgt_idx is not None:
                topology[f"hydro_{src_idx}_to_hydro_{tgt_idx}"] = _parse_bool_flag(
                    row.get('connects', row.get('connect', True))
                )
            else:
                logger.warning("Invalid hydro station id: %s or %s", row.get('source_station_id'), row.get('target_station_id'))

        for i in range(self.num_hydro):
            for j in range(self.num_hydro):
                topology.setdefault(f"hydro_{i}_to_hydro_{j}", False)
        return topology
    def _get_station_index(self, station_id, station_type):

        if station_type == 'meteo':
            return self.meteo_id_to_idx.get(station_id, None)
        else:  # 'hydro'
            return self.hydro_id_to_idx.get(station_id, None)


    def _node_meta(self, index):
        if index < self.num_meteo:
            return self.meteo_station_ids[index], "meteo"
        hydro_idx = index - self.num_meteo
        return self.hydro_station_ids[hydro_idx], "hydro"

    def _edge_attr_from_dict(self, feat_dict):

        missing = [name for name in self.edge_features if name not in feat_dict]
        if missing:
            raise ValueError(f"Missing edge features: {missing}")
        return [float(feat_dict[name]) for name in self.edge_features]

    def _edge_record(self, src, tgt, edge_type, dist, elev_diff, atmo_slope, river_slope, river_length_km,
                     has_real_river_info, is_direct_reach, hop_count, norm_hop_count, edge_attr):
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
            "river_length_km": river_length_km,
            "elev_diff_m": elev_diff,
            "atmo_slope": atmo_slope if edge_type == "meteo_to_hydro" else 0.0,
            "river_slope": river_slope if edge_type == "hydro_to_hydro" else 0.0,
            "has_real_river_info": has_real_river_info,
            "is_direct_reach": is_direct_reach,
            "hop_count": hop_count,
            "norm_hop_count": norm_hop_count,
        }
        for idx, name in enumerate(self.edge_features):
            row[f"edge_attr_{idx}_{name}"] = edge_attr[idx]
        return row

    def build_graph(self, node_features):
        """
        Build a PyG graph from the supplied node features.
        Compute directed edges and static attributes once and reuse them across calls.
        """
        x = torch.tensor(node_features, dtype=torch.float)

        # Reuse edge indices and static edge attributes across time steps.
        # Node features vary by date.
        if self._cached_edge_index is None or self._cached_edge_attr is None:

            edge_index = []
            edge_attr = []
            edge_records = []

            meteo_to_hydro_topo = self.meteo_to_hydro_topo
            hydro_to_hydro_topo = self.hydro_to_hydro_topo

            for i in range(self.num_meteo):
                for j in range(self.num_hydro):
                    if not meteo_to_hydro_topo.get(f"meteo_{i}_to_hydro_{j}", False):
                        continue

                    src = i
                    tgt = self.num_meteo + j
                    meteo = self.meteo_coords[i]
                    hydro = self.hydro_coords[j]

                    # Use Haversine distance d in km for both edge types.
                    # norm_dist_euclidean stores d / max_dist_norm.
                    # inv_dist uses the unscaled distance, 1 / (1 + d).
                    dist = float(haversine_km(meteo[0], meteo[1], hydro[0], hydro[1]))
                    elev_diff = float(meteo[2] - hydro[2])

                    # Use source minus target elevation in metres.
                    # Divide by geographic distance for meteorological edges
                    # or by river length for hydrological edges, both in metres.
                    atmo_slope = elev_diff / (dist * 1000.0 + 1e-6)
                    feat_dict = {
                        "norm_dist_euclidean": dist / self.max_dist_norm,
                        "norm_elev": elev_diff / self.max_elev_diff,
                        "atmo_slope": atmo_slope,
                        "river_slope": 0.0,
                        "inv_dist": 1.0 / (dist + 1.0),
                        "norm_dist_river": 0.0, # No river length for meteorological edges.
                        "is_meteo_to_hydro": 1.0,
                        "is_hydro_to_hydro": 0.0,
                        "is_self": 0.0,
                        "has_real_river_info": 0.0,
                        "is_direct_reach": 0.0,
                        "norm_hop_count": 0.0,
                    }
                    attr = self._edge_attr_from_dict(feat_dict)
                    edge_index.append([src, tgt])
                    edge_attr.append(attr)
                    edge_records.append(self._edge_record(
                        src, tgt, "meteo_to_hydro", dist, elev_diff, atmo_slope, 0.0, None,
                        0.0, 0.0, 0.0, 0.0, attr
                    ))

            for i in range(self.num_hydro):
                for j in range(self.num_hydro):
                    if i == j or not hydro_to_hydro_topo.get(f"hydro_{i}_to_hydro_{j}", False):
                        continue

                    src = self.num_meteo + i
                    tgt = self.num_meteo + j
                    hydro_i = self.hydro_coords[i]
                    hydro_j = self.hydro_coords[j]
                    dist = float(haversine_km(hydro_i[0], hydro_i[1], hydro_j[0], hydro_j[1]))
                    elev_diff = float(hydro_i[2] - hydro_j[2])
                    info = self.hydro_edge_info.get((i, j), {})
                    river_length = info.get("river_length_km")

                    # Keep the edge if river length is unavailable.
                    # Set normalized river length and river slope to zero
                    # and flag the missing length with has_real_river_info = 0.
                    has_real_river_info = 1.0 if river_length is not None else 0.0

                    if river_length is None:
                        river_length_used = 0.0
                        river_slope = 0.0
                        norm_dist_river = 0.0
                    else:
                        river_length_used = float(river_length)
                        river_slope = elev_diff / (river_length_used * 1000.0 + 1e-6)
                        norm_dist_river = river_length_used / self.max_river_length_km

                    is_direct_reach = float(info.get("is_direct_reach", 0.0))
                    hop_count = float(info.get("hop_count", 0.0))
                    norm_hop_count = hop_count / self.max_hop_count

                    feat_dict = {
                        "norm_dist_euclidean": dist / self.max_dist_norm,

                        "norm_elev": elev_diff / self.max_elev_diff,
                        "atmo_slope": 0.0,
                        "river_slope": river_slope,
                        "inv_dist": 1.0 / (dist + 1.0),
                        "norm_dist_river": norm_dist_river,
                        "is_meteo_to_hydro": 0.0,
                        "is_hydro_to_hydro": 1.0,
                        "is_self": 0.0,
                        "has_real_river_info": has_real_river_info,
                        "is_direct_reach": is_direct_reach,
                        "norm_hop_count": norm_hop_count,
                    }
                    attr = self._edge_attr_from_dict(feat_dict)
                    edge_index.append([src, tgt])
                    edge_attr.append(attr)
                    edge_records.append(self._edge_record(
                        src, tgt, "hydro_to_hydro", dist, elev_diff, 0.0, river_slope,
                        river_length_used,has_real_river_info, is_direct_reach, hop_count, norm_hop_count, attr
                    ))

            # Add one self-loop per node, including meteorological nodes.
            # Zero distance gives inv_dist = 1.
            if self.add_self_loops:
                for i in range(self.num_nodes):
                    feat_dict = {
                        "norm_dist_euclidean": 0.0,
                        "norm_elev": 0.0,
                        "atmo_slope": 0.0,
                        "river_slope": 0.0,
                        "inv_dist": 1.0,
                        "norm_dist_river": 0.0,
                        "is_meteo_to_hydro": 0.0,
                        "is_hydro_to_hydro": 0.0,
                        "is_self": 1.0,
                        "has_real_river_info": 0.0,
                        "is_direct_reach": 0.0,
                        "norm_hop_count": 0.0,
                    }
                    attr = self._edge_attr_from_dict(feat_dict)
                    edge_index.append([i, i])
                    edge_attr.append(attr)
                    edge_records.append(self._edge_record(
                        i, i, "self", 0.0, 0.0, 0.0, 0.0,
                        0.0, 0.0, 0.0, 0.0, 0.0, attr
                    ))

            if len(edge_index) != len(edge_attr):
                raise ValueError(f"edge_index ({len(edge_index)}) and edge_attr ({len(edge_attr)}) length mismatch")

            if len(edge_index) == 0:
                edge_index = torch.empty((2, 0), dtype=torch.long)
            else:
                edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()

            if len(edge_attr) == 0:
                edge_attr = torch.empty((0, self.edge_attr_dim), dtype=torch.float32)
            else:
                edge_attr = torch.tensor(edge_attr, dtype=torch.float32)

            if edge_attr.shape[1] != self.edge_attr_dim:
                raise ValueError(f"edge_attr dim mismatch: got {edge_attr.shape[1]}, expected {self.edge_attr_dim}")

            self._cached_edge_index = edge_index
            self._cached_edge_attr = edge_attr
            self._cached_edge_records = edge_records

        return Data(x=x, edge_index=self._cached_edge_index, edge_attr=self._cached_edge_attr)

    def export_edge_table(self, save_path):
        if self._cached_edge_records is None:
            dummy_features = np.zeros((self.num_nodes, 1), dtype=np.float32)
            self.build_graph(dummy_features)

        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)

        columns = [
            "source_index", "target_index", "source_station_id", "target_station_id",
            "source_type", "target_type", "edge_type",
            "euclidean_distance_km", "river_length_km", "elev_diff_m",
            "atmo_slope", "river_slope",
            "has_real_river_info", "is_direct_reach", "hop_count", "norm_hop_count",
        ] + [f"edge_attr_{i}_{name}" for i, name in enumerate(self.edge_features)]

        pd.DataFrame(self._cached_edge_records or [], columns=columns).to_csv(
            save_path, index=False, encoding="utf-8-sig"
        )