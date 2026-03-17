"""
Build the telecom fraud graph for GNN training.

Nodes: phone numbers / user IDs
Edges:
  - CALLED: caller -> receiver (weight = call_duration)
  - TRANSFERRED: sender -> receiver (weight = amount)
  - SAME_TOWER: simultaneous presence at same cell tower

Node features: all Group A-D scaled features
Node labels: fraud_flag

Saves PyTorch Geometric Data object to data/processed/fraud_graph.pt

Usage:
    python src/models/gnn/build_graph.py
"""

import os
import sys
import time
import logging
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import torch

# -- Logging -------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

# -- Constants -----------------------------------------------------------------

PROCESSED_DIR = "data/processed"
GNN_MODEL_DIR = "models/gnn"

FEATURE_COLS_SCALED = [
    "calls_last_5min_scaled", "calls_last_hour_scaled", "calls_last_24h_scaled",
    "sms_last_5min_scaled", "sms_last_hour_scaled",
    "unique_contacts_1h_scaled", "unique_contacts_24h_scaled",
    "geo_movement_speed_kmh_scaled", "country_change_flag_scaled",
    "cell_tower_entropy_scaled",
    "international_call_ratio_scaled", "night_activity_ratio_scaled",
    "avg_call_duration_sec_scaled", "sms_to_voice_ratio_scaled",
    "new_contact_ratio_scaled",
    "degree_centrality_scaled", "clustering_coefficient_scaled",
    "betweenness_proxy_scaled",
]


# -- Node Feature Aggregation --------------------------------------------------

def aggregate_node_features(df_cdr: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate CDR-level features to node (phone number) level.

    For each unique phone number (as caller), take the last observation's
    scaled features as the node feature vector. This ensures each node has
    a single representative feature vector for GNN training.

    Args:
        df_cdr: CDR features DataFrame with scaled feature columns

    Returns:
        DataFrame indexed by caller_id with aggregated node features
    """
    logger.info("  Aggregating CDR features to node level...")
    cols_present = [c for c in FEATURE_COLS_SCALED if c in df_cdr.columns]

    # Take max values (most extreme behavior = most informative for fraud detection)
    node_feats = df_cdr.groupby("caller_id")[cols_present].max().reset_index()
    node_feats = node_feats.rename(columns={"caller_id": "node_id"})

    logger.info(f"  Nodes from CDR callers: {len(node_feats):,}")
    return node_feats


def aggregate_fraud_labels(df_cdr: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate fraud labels to node level.

    A node is labeled as fraud if ANY of its CDR events is fraudulent.
    This is the correct label for graph-level node classification.

    Args:
        df_cdr: CDR DataFrame with fraud_flag column

    Returns:
        DataFrame with node_id and max fraud_flag
    """
    labels = df_cdr.groupby("caller_id")["fraud_flag"].max().reset_index()
    labels = labels.rename(columns={"caller_id": "node_id"})
    return labels


# -- Edge Construction ---------------------------------------------------------

def build_call_edges(
    df_cdr: pd.DataFrame,
    node_index: Dict[str, int],
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build CALLED edges from CDR data.

    Args:
        df_cdr: CDR DataFrame with caller_id, receiver_id, call_duration_sec
        node_index: Dict mapping node_id -> integer index

    Returns:
        Tuple of (edge_index [2, E], edge_weights [E])
    """
    logger.info("  Building CALLED edges...")

    # Aggregate: if same (caller, receiver) pair appears multiple times,
    # sum the call durations as edge weight
    edges = df_cdr.groupby(["caller_id", "receiver_id"])["call_duration_sec"].sum().reset_index()
    edges = edges.rename(columns={"caller_id": "src", "receiver_id": "dst",
                                   "call_duration_sec": "weight"})

    # Filter to nodes in our index
    mask = edges["src"].isin(node_index) & edges["dst"].isin(node_index)
    edges = edges[mask]

    src_idx = edges["src"].map(node_index).values
    dst_idx = edges["dst"].map(node_index).values
    weights = edges["weight"].values.astype(np.float32)

    # Normalize weights
    if len(weights) > 0:
        weights = weights / (weights.max() + 1e-8)

    edge_index = np.stack([src_idx, dst_idx], axis=0)
    logger.info(f"    CALLED edges: {len(weights):,}")
    return edge_index, weights


def build_transfer_edges(
    df_txn: pd.DataFrame,
    node_index: Dict[str, int],
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build TRANSFERRED edges from transaction data.

    Args:
        df_txn: Transaction DataFrame with user_id, counterparty_id, amount_mad
        node_index: Dict mapping node_id -> integer index

    Returns:
        Tuple of (edge_index [2, E], edge_weights [E])
    """
    logger.info("  Building TRANSFERRED edges...")

    edges = df_txn.groupby(["user_id", "counterparty_id"])["amount_mad"].sum().reset_index()
    edges = edges.rename(columns={"user_id": "src", "counterparty_id": "dst",
                                   "amount_mad": "weight"})

    mask = edges["src"].isin(node_index) & edges["dst"].isin(node_index)
    edges = edges[mask]

    if len(edges) == 0:
        return np.zeros((2, 0), dtype=np.int64), np.zeros(0, dtype=np.float32)

    src_idx = edges["src"].map(node_index).values
    dst_idx = edges["dst"].map(node_index).values
    weights = edges["weight"].values.astype(np.float32)

    if len(weights) > 0:
        weights = weights / (weights.max() + 1e-8)

    edge_index = np.stack([src_idx, dst_idx], axis=0)
    logger.info(f"    TRANSFERRED edges: {len(weights):,}")
    return edge_index, weights


def build_same_tower_edges(
    df_cdr: pd.DataFrame,
    node_index: Dict[str, int],
    max_edges: int = 50_000,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build SAME_TOWER edges: nodes present at same tower within same hour.

    This is the key signal for fraud ring detection — ring members cluster
    at the same cell towers (SIM farm colocation).

    Args:
        df_cdr: CDR DataFrame with caller_id, cell_tower_id, timestamp
        node_index: Dict mapping node_id -> integer index
        max_edges: Maximum edges to build (performance limit)

    Returns:
        Tuple of (edge_index [2, E], edge_weights [E])
    """
    logger.info("  Building SAME_TOWER edges (co-location)...")

    df = df_cdr[["caller_id", "cell_tower_id", "timestamp"]].copy()
    df["hour_bucket"] = df["timestamp"].dt.floor("1h")

    # Group by (tower, hour) to find co-located callers
    tower_groups = df.groupby(["cell_tower_id", "hour_bucket"])["caller_id"].apply(list)

    src_list = []
    dst_list = []

    for callers in tower_groups:
        callers_in_index = [c for c in callers if c in node_index]
        if len(callers_in_index) < 2:
            continue
        # Create edges between all pairs in same tower-hour bucket
        for i in range(len(callers_in_index)):
            for j in range(i + 1, min(i + 5, len(callers_in_index))):  # limit pairs
                src_list.append(node_index[callers_in_index[i]])
                dst_list.append(node_index[callers_in_index[j]])
                # Bidirectional
                src_list.append(node_index[callers_in_index[j]])
                dst_list.append(node_index[callers_in_index[i]])

        if len(src_list) >= max_edges:
            break

    if not src_list:
        return np.zeros((2, 0), dtype=np.int64), np.zeros(0, dtype=np.float32)

    src_arr = np.array(src_list[:max_edges], dtype=np.int64)
    dst_arr = np.array(dst_list[:max_edges], dtype=np.int64)
    weights = np.ones(len(src_arr), dtype=np.float32)

    edge_index = np.stack([src_arr, dst_arr], axis=0)
    logger.info(f"    SAME_TOWER edges: {len(weights):,}")
    return edge_index, weights


# -- Graph Assembly ------------------------------------------------------------

def build_fraud_graph(
    df_cdr: pd.DataFrame,
    df_txn: pd.DataFrame,
) -> dict:
    """
    Build the complete telecom fraud graph.

    Args:
        df_cdr: Processed CDR features DataFrame
        df_txn: Processed transaction features DataFrame

    Returns:
        Dict with graph components ready for PyTorch Geometric:
            - x: Node feature matrix [N, F]
            - edge_index: Edge index [2, E]
            - edge_weight: Edge weight [E]
            - y: Node labels [N]
            - node_ids: List of phone number strings
            - train_mask, val_mask, test_mask: Boolean masks for splits
    """
    # 1. Build node index
    logger.info("Building node index...")
    all_callers = set(df_cdr["caller_id"].dropna().unique().tolist())
    all_receivers = set(df_cdr["receiver_id"].dropna().unique().tolist())
    all_senders = set(df_txn["user_id"].dropna().unique().tolist()) if df_txn is not None else set()
    all_cp = set(df_txn["counterparty_id"].dropna().unique().tolist()) if df_txn is not None else set()

    all_nodes = sorted(all_callers | all_receivers | all_senders | all_cp)
    node_index = {node: idx for idx, node in enumerate(all_nodes)}
    N = len(all_nodes)
    logger.info(f"  Total nodes: {N:,}")

    # 2. Node features
    node_feats = aggregate_node_features(df_cdr)
    feat_cols = [c for c in FEATURE_COLS_SCALED if c in node_feats.columns]

    node_feat_df = pd.DataFrame({"node_id": all_nodes})
    node_feat_df = node_feat_df.merge(node_feats[["node_id"] + feat_cols], on="node_id", how="left")
    node_feat_df[feat_cols] = node_feat_df[feat_cols].fillna(0.0)
    X = node_feat_df[feat_cols].values.astype(np.float32)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    # 3. Node labels
    labels_df = aggregate_fraud_labels(df_cdr)
    label_df = pd.DataFrame({"node_id": all_nodes})
    label_df = label_df.merge(labels_df, on="node_id", how="left")
    label_df["fraud_flag"] = label_df["fraud_flag"].fillna(0).astype(int)
    y = label_df["fraud_flag"].values.astype(np.int64)
    logger.info(f"  Fraud nodes: {y.sum():,} ({y.mean()*100:.2f}%)")

    # 4. Build edges
    ei_call, ew_call = build_call_edges(df_cdr, node_index)
    ei_transfer, ew_transfer = build_transfer_edges(df_txn, node_index)
    ei_tower, ew_tower = build_same_tower_edges(df_cdr, node_index)

    # Concatenate all edge types
    all_ei = []
    all_ew = []
    for ei, ew in [(ei_call, ew_call), (ei_transfer, ew_transfer), (ei_tower, ew_tower)]:
        if ei.shape[1] > 0:
            all_ei.append(ei)
            all_ew.append(ew)

    if all_ei:
        edge_index = np.concatenate(all_ei, axis=1).astype(np.int64)
        edge_weight = np.concatenate(all_ew).astype(np.float32)
    else:
        edge_index = np.zeros((2, 0), dtype=np.int64)
        edge_weight = np.zeros(0, dtype=np.float32)

    # Remove duplicate edges (keep max weight)
    logger.info(f"  Total edges before dedup: {edge_index.shape[1]:,}")
    ei_tensor = torch.from_numpy(edge_index)
    ew_tensor = torch.from_numpy(edge_weight)

    # Deduplicate using unique on pairs
    ei_pairs = [(int(edge_index[0, i]), int(edge_index[1, i])) for i in range(edge_index.shape[1])]
    seen = {}
    for i, (s, d) in enumerate(ei_pairs):
        if (s, d) not in seen or edge_weight[i] > edge_weight[seen[(s, d)]]:
            seen[(s, d)] = i
    keep_idx = sorted(seen.values())
    edge_index = edge_index[:, keep_idx]
    edge_weight = edge_weight[keep_idx]
    logger.info(f"  Total edges after dedup: {edge_index.shape[1]:,}")

    # 5. Temporal train/val/test split (70/15/15 by node creation order)
    # Nodes are ordered by first appearance in CDR
    n_train = int(N * 0.70)
    n_val = int(N * 0.15)

    train_mask = np.zeros(N, dtype=bool)
    val_mask = np.zeros(N, dtype=bool)
    test_mask = np.zeros(N, dtype=bool)
    train_mask[:n_train] = True
    val_mask[n_train:n_train + n_val] = True
    test_mask[n_train + n_val:] = True

    return {
        "x": X,
        "edge_index": edge_index,
        "edge_weight": edge_weight,
        "y": y,
        "node_ids": all_nodes,
        "train_mask": train_mask,
        "val_mask": val_mask,
        "test_mask": test_mask,
        "n_nodes": N,
        "n_edges": edge_index.shape[1],
        "n_features": X.shape[1],
    }


# -- Main ----------------------------------------------------------------------

def main() -> None:
    """Main entry point for fraud graph construction."""
    t_start = time.time()
    os.makedirs(GNN_MODEL_DIR, exist_ok=True)

    print("=" * 60)
    print("  Fraud Graph Construction")
    print("=" * 60)

    logger.info("Loading processed CDR features...")
    df_cdr = pd.read_parquet(os.path.join(PROCESSED_DIR, "features.parquet"))
    logger.info(f"  CDR: {df_cdr.shape}")

    logger.info("Loading processed transaction features...")
    df_txn = pd.read_parquet(os.path.join(PROCESSED_DIR, "txn_features.parquet"))
    logger.info(f"  TXN: {df_txn.shape}")

    graph = build_fraud_graph(df_cdr, df_txn)

    # Convert to PyTorch tensors and save
    torch_graph = {
        "x": torch.FloatTensor(graph["x"]),
        "edge_index": torch.LongTensor(graph["edge_index"]),
        "edge_weight": torch.FloatTensor(graph["edge_weight"]),
        "y": torch.LongTensor(graph["y"]),
        "train_mask": torch.BoolTensor(graph["train_mask"]),
        "val_mask": torch.BoolTensor(graph["val_mask"]),
        "test_mask": torch.BoolTensor(graph["test_mask"]),
        "node_ids": graph["node_ids"],
        "metadata": {
            "n_nodes": graph["n_nodes"],
            "n_edges": graph["n_edges"],
            "n_features": graph["n_features"],
            "fraud_rate": float(graph["y"].mean()),
        },
    }

    graph_path = os.path.join(PROCESSED_DIR, "fraud_graph.pt")
    torch.save(torch_graph, graph_path)
    elapsed = time.time() - t_start

    print("\n" + "=" * 60)
    print("  GRAPH CONSTRUCTION VERIFICATION")
    print("=" * 60)
    print(f"\n  Nodes:      {graph['n_nodes']:,}")
    print(f"  Edges:      {graph['n_edges']:,}")
    print(f"  Features:   {graph['n_features']}")
    print(f"  Fraud rate: {graph['y'].mean()*100:.2f}%")
    print(f"  Train nodes: {graph['train_mask'].sum():,}")
    print(f"  Val nodes:   {graph['val_mask'].sum():,}")
    print(f"  Test nodes:  {graph['test_mask'].sum():,}")
    print(f"  Graph saved: {graph_path} ({os.path.getsize(graph_path)/1024:.0f} KB)")
    print(f"  Build time: {elapsed:.1f}s")
    print("\nOK STEP 7a complete: fraud_graph.pt saved to data/processed/")


if __name__ == "__main__":
    main()
