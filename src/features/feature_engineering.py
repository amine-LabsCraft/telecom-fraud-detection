"""
Feature Engineering for Telecom Fraud Detection.

Computes 5 feature groups from processed CDR and transaction data:
  A. Velocity features (5min, 1h, 24h rolling windows)
  B. Geographic features (movement speed, country changes, entropy)
  C. Behavioral features (call ratios, night activity, etc.)
  D. Mobile money features (volume, frequency, velocity)
  E. Graph proxy features (degree, clustering proxy, betweenness proxy)

Normalizes with StandardScaler and saves to data/processed/features.parquet.

Usage:
    python src/features/feature_engineering.py
"""

import os
import sys
import time
import logging
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import joblib

# -- Logging -------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

# -- Constants -----------------------------------------------------------------

PROCESSED_DIR = "data/processed"
MODELS_DIR = "models/classical"

# -- Helper: Haversine ---------------------------------------------------------

def haversine_vectorized(lat1: np.ndarray, lon1: np.ndarray,
                         lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    """
    Vectorized Haversine distance in km between coordinate pairs.

    Args:
        lat1, lon1: Origin coordinates (arrays)
        lat2, lon2: Destination coordinates (arrays)

    Returns:
        Array of distances in km
    """
    R = 6371.0
    phi1 = np.radians(lat1)
    phi2 = np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2) ** 2
    return R * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))


# -- Group A: Velocity Features ------------------------------------------------

def compute_velocity_features(df_cdr: pd.DataFrame) -> pd.DataFrame:
    """
    Compute call/SMS velocity features over 5min, 1h, and 24h rolling windows.

    Uses sorted timestamps and groupby-transform with rolling.

    Args:
        df_cdr: Processed CDR DataFrame sorted by timestamp

    Returns:
        DataFrame with velocity feature columns added
    """
    logger.info("  Computing velocity features (5min, 1h, 24h)...")

    df = df_cdr.copy()
    df = df.sort_values("timestamp").reset_index(drop=True)
    df["ts_epoch"] = df["timestamp"].astype(np.int64) // 10**9  # seconds

    # Per-caller counts in rolling windows — approximated via time-delta approach
    # For each row, count events within window for same caller_id
    df_voice = df[df["call_type"] == "voice"].copy()
    df_sms = df[df["call_type"] == "sms"].copy()

    # Efficient rolling window using merge_asof approach
    def rolling_count_by_id(
        df_all: pd.DataFrame,
        df_subset: pd.DataFrame,
        id_col: str,
        window_sec: int,
        feature_name: str,
    ) -> pd.Series:
        """Count events for each row within window_sec seconds prior."""
        results = np.zeros(len(df_all), dtype=np.float32)
        # Group by caller_id in subset for efficiency
        subset_by_id = df_subset.groupby(id_col)["ts_epoch"].apply(np.array).to_dict()

        for i, row in df_all.iterrows():
            cid = row[id_col]
            if cid in subset_by_id:
                epochs = subset_by_id[cid]
                t = row["ts_epoch"]
                count = np.sum((epochs >= t - window_sec) & (epochs <= t))
                results[i] = count
        return pd.Series(results, index=df_all.index, name=feature_name)

    # Optimized approach: use pandas groupby + rolling on indexed time
    df.set_index("timestamp", inplace=True)

    def fast_rolling_count(group: pd.DataFrame, window: str) -> pd.Series:
        return group["call_type"].rolling(window, closed="both").count().astype("float32")

    def fast_rolling_unique(group: pd.DataFrame, window: str) -> pd.Series:
        """Approximate unique contacts in window via shift-based count."""
        return group["receiver_id"].rolling(window, min_periods=1).apply(
            lambda x: len(set(x)), raw=False
        ).astype("float32")

    # All calls (voice+sms+data) velocity
    logger.info("    calls_last_5min...")
    df["calls_last_5min"] = (
        df.groupby("caller_id")["call_type"]
        .transform(lambda g: g.rolling("5min", closed="both").count())
        .astype("float32")
    )

    logger.info("    calls_last_hour...")
    df["calls_last_hour"] = (
        df.groupby("caller_id")["call_type"]
        .transform(lambda g: g.rolling("1h", closed="both").count())
        .astype("float32")
    )

    logger.info("    calls_last_24h...")
    df["calls_last_24h"] = (
        df.groupby("caller_id")["call_type"]
        .transform(lambda g: g.rolling("24h", closed="both").count())
        .astype("float32")
    )

    # SMS-specific velocity
    logger.info("    sms_last_5min...")
    is_sms = (df["call_type"] == "sms").astype("float32")
    df["sms_flag"] = is_sms
    df["sms_last_5min"] = (
        df.groupby("caller_id")["sms_flag"]
        .transform(lambda g: g.rolling("5min", closed="both").sum())
        .astype("float32")
    )

    logger.info("    sms_last_hour...")
    df["sms_last_hour"] = (
        df.groupby("caller_id")["sms_flag"]
        .transform(lambda g: g.rolling("1h", closed="both").sum())
        .astype("float32")
    )

    # Unique contacts (1h and 24h) — approximate via rolling nunique
    logger.info("    unique_contacts_1h...")
    df["receiver_encoded"] = df["receiver_id"].astype("category").cat.codes.astype("float32")
    df["unique_contacts_1h"] = (
        df.groupby("caller_id")["receiver_encoded"]
        .transform(lambda g: g.rolling("1h", closed="both").apply(
            lambda x: float(len(set(x))), raw=True
        ))
        .astype("float32")
    )

    logger.info("    unique_contacts_24h...")
    df["unique_contacts_24h"] = (
        df.groupby("caller_id")["receiver_encoded"]
        .transform(lambda g: g.rolling("24h", closed="both").apply(
            lambda x: float(len(set(x))), raw=True
        ))
        .astype("float32")
    )

    df.reset_index(inplace=True)
    df.drop(columns=["ts_epoch", "sms_flag", "receiver_encoded"], inplace=True, errors="ignore")
    return df


# -- Group B: Geographic Features ----------------------------------------------

def compute_geo_features(df_cdr: pd.DataFrame) -> pd.DataFrame:
    """
    Compute geographic anomaly features per caller.

    Features:
        geo_movement_speed_kmh: Speed between consecutive tower changes
        country_change_flag: 1 if country changed from previous event
        cell_tower_entropy: Shannon entropy of cell tower visits (24h)

    Args:
        df_cdr: Processed CDR DataFrame

    Returns:
        DataFrame with geographic features added
    """
    logger.info("  Computing geographic features...")
    df = df_cdr.copy().sort_values(["caller_id", "timestamp"]).reset_index(drop=True)

    # Previous event per caller
    df["prev_lat"] = df.groupby("caller_id")["latitude"].shift(1)
    df["prev_lon"] = df.groupby("caller_id")["longitude"].shift(1)
    df["prev_ts"] = df.groupby("caller_id")["timestamp"].shift(1)
    df["prev_country"] = df.groupby("caller_id")["country_code"].shift(1)

    # Distance in km between consecutive events
    valid_mask = df["prev_lat"].notna()
    distances = np.zeros(len(df), dtype=np.float32)
    time_deltas_h = np.ones(len(df), dtype=np.float32) * np.nan

    if valid_mask.any():
        lat1 = df.loc[valid_mask, "latitude"].values.astype(float)
        lon1 = df.loc[valid_mask, "longitude"].values.astype(float)
        lat2 = df.loc[valid_mask, "prev_lat"].values.astype(float)
        lon2 = df.loc[valid_mask, "prev_lon"].values.astype(float)
        distances[valid_mask] = haversine_vectorized(lat1, lon1, lat2, lon2).astype(np.float32)

        dt_sec = (
            df.loc[valid_mask, "timestamp"] - df.loc[valid_mask, "prev_ts"]
        ).dt.total_seconds().values
        dt_h = np.where(dt_sec > 0, dt_sec / 3600, np.nan)
        time_deltas_h[valid_mask] = dt_h.astype(np.float32)

    # Speed: km/h, capped at 1000 km/h (max realistic)
    with np.errstate(divide="ignore", invalid="ignore"):
        speeds = np.where(
            np.isnan(time_deltas_h) | (time_deltas_h == 0),
            0.0,
            distances / time_deltas_h,
        ).astype(np.float32)
    df["geo_movement_speed_kmh"] = np.clip(speeds, 0, 1000).astype(np.float32)

    # Country change flag
    df["country_change_flag"] = (
        valid_mask & (df["country_code"] != df["prev_country"])
    ).astype(np.int8)

    # Cell tower entropy (Shannon, 24h window) — approximation via unique towers
    df.set_index("timestamp", inplace=True)
    df["tower_code"] = df["cell_tower_id"].astype("category").cat.codes.astype("float32")

    def tower_entropy(x: np.ndarray) -> float:
        """Shannon entropy of tower visits."""
        if len(x) == 0:
            return 0.0
        counts = np.bincount(x.astype(int))
        counts = counts[counts > 0]
        probs = counts / counts.sum()
        return float(-np.sum(probs * np.log2(probs + 1e-10)))

    df["cell_tower_entropy"] = (
        df.groupby("caller_id")["tower_code"]
        .transform(lambda g: g.rolling("24h", closed="both").apply(tower_entropy, raw=True))
        .astype("float32")
    )

    df.reset_index(inplace=True)
    df.drop(columns=["prev_lat", "prev_lon", "prev_ts", "prev_country", "tower_code"],
            inplace=True, errors="ignore")
    return df


# -- Group C: Behavioral Features ----------------------------------------------

def compute_behavioral_features(df_cdr: pd.DataFrame) -> pd.DataFrame:
    """
    Compute behavioral ratio features per caller.

    Features:
        international_call_ratio: Fraction of calls to non-MA numbers
        night_activity_ratio: Fraction of calls at night (22:00-05:59)
        avg_call_duration_sec: Rolling 24h average call duration
        sms_to_voice_ratio: SMS events / voice events ratio
        new_contact_ratio: Fraction of contacts never seen before (7d)

    Args:
        df_cdr: Processed CDR DataFrame

    Returns:
        DataFrame with behavioral features added
    """
    logger.info("  Computing behavioral features...")
    df = df_cdr.copy().sort_values(["caller_id", "timestamp"]).reset_index(drop=True)

    # International call ratio (non-MA country code)
    df["is_international"] = (df["country_code"] != "MA").astype("float32")
    df.set_index("timestamp", inplace=True)

    df["international_call_ratio"] = (
        df.groupby("caller_id")["is_international"]
        .transform(lambda g: g.rolling("24h", closed="both").mean())
        .fillna(0)
        .astype("float32")
    )

    # Night activity ratio
    df["is_night_f"] = df["is_night"].astype("float32")
    df["night_activity_ratio"] = (
        df.groupby("caller_id")["is_night_f"]
        .transform(lambda g: g.rolling("24h", closed="both").mean())
        .fillna(0)
        .astype("float32")
    )

    # Average call duration (24h rolling mean)
    df["duration_f"] = df["call_duration_sec"].astype("float32")
    df["avg_call_duration_sec"] = (
        df.groupby("caller_id")["duration_f"]
        .transform(lambda g: g.rolling("24h", closed="both").mean())
        .fillna(0)
        .astype("float32")
    )

    # SMS to voice ratio
    df["is_voice"] = (df["call_type"] == "voice").astype("float32")
    df["is_sms_f"] = (df["call_type"] == "sms").astype("float32")

    voice_sum = (
        df.groupby("caller_id")["is_voice"]
        .transform(lambda g: g.rolling("24h", closed="both").sum())
        .fillna(0)
        .astype("float32")
    )
    sms_sum = (
        df.groupby("caller_id")["is_sms_f"]
        .transform(lambda g: g.rolling("24h", closed="both").sum())
        .fillna(0)
        .astype("float32")
    )
    df.reset_index(inplace=True)
    # Avoid division by zero
    df["sms_to_voice_ratio"] = np.where(voice_sum > 0, sms_sum / voice_sum, sms_sum).astype("float32")

    # New contact ratio (proxy: unique contacts in 1h / cumulative unique contacts)
    df["new_contact_ratio"] = (
        df["unique_contacts_1h"] / (df["unique_contacts_24h"] + 1)
    ).clip(0, 1).astype("float32")

    df.drop(columns=["is_international", "is_night_f", "duration_f", "is_voice", "is_sms_f"],
            inplace=True, errors="ignore")
    return df


# -- Group D: Money Features ---------------------------------------------------

def compute_money_features(df_txn: pd.DataFrame) -> pd.DataFrame:
    """
    Compute mobile money behavioral features per user.

    Features:
        daily_money_volume_mad: Total amount transferred in 24h
        transaction_frequency_1h: Number of transactions in 1h
        max_single_transfer_mad: Max single transfer in 24h
        cash_out_velocity: Cash-out events in 24h

    Args:
        df_txn: Processed transaction DataFrame

    Returns:
        DataFrame with money features added
    """
    logger.info("  Computing mobile money features...")
    df = df_txn.copy().sort_values(["user_id", "timestamp"]).reset_index(drop=True)
    df.set_index("timestamp", inplace=True)

    df["amount_f"] = df["amount_mad"].astype("float32")
    df["is_cashout"] = (df["transaction_type"] == "cash_out").astype("float32")

    df["daily_money_volume_mad"] = (
        df.groupby("user_id")["amount_f"]
        .transform(lambda g: g.rolling("24h", closed="both").sum())
        .fillna(0)
        .astype("float32")
    )

    df["transaction_frequency_1h"] = (
        df.groupby("user_id")["amount_f"]
        .transform(lambda g: g.rolling("1h", closed="both").count())
        .fillna(0)
        .astype("float32")
    )

    df["max_single_transfer_mad"] = (
        df.groupby("user_id")["amount_f"]
        .transform(lambda g: g.rolling("24h", closed="both").max())
        .fillna(0)
        .astype("float32")
    )

    df["cash_out_velocity"] = (
        df.groupby("user_id")["is_cashout"]
        .transform(lambda g: g.rolling("24h", closed="both").sum())
        .fillna(0)
        .astype("float32")
    )

    df.reset_index(inplace=True)
    df.drop(columns=["amount_f", "is_cashout"], inplace=True, errors="ignore")
    return df


# -- Group E: Graph Proxy Features ---------------------------------------------

def compute_graph_proxy_features(df_cdr: pd.DataFrame) -> pd.DataFrame:
    """
    Compute graph topology proxy features without full GNN.

    These approximate graph centrality measures for use in classical ML:
        degree_centrality: Normalized (in+out) degree per node
        clustering_coefficient: Fraction of caller's contacts who call each other
        betweenness_proxy: Hub score — callers who connect many unique pairs

    Args:
        df_cdr: Processed CDR DataFrame

    Returns:
        DataFrame with a graph_features DataFrame indexed by caller_id
    """
    logger.info("  Computing graph proxy features...")

    # Build edge list from last 24h window per node (simplified: use all data)
    edge_list = df_cdr[["caller_id", "receiver_id"]].dropna()

    # Out-degree: number of unique receivers per caller
    out_degree = edge_list.groupby("caller_id")["receiver_id"].nunique().rename("out_degree")

    # In-degree: number of unique callers per receiver
    in_degree = edge_list.groupby("receiver_id")["caller_id"].nunique().rename("in_degree")

    all_nodes = pd.Index(
        set(edge_list["caller_id"].tolist() + edge_list["receiver_id"].tolist())
    )
    n_nodes = len(all_nodes)

    degrees = pd.DataFrame(index=all_nodes)
    degrees = degrees.join(out_degree, how="left")
    degrees = degrees.join(in_degree, how="left")
    degrees["out_degree"] = degrees["out_degree"].fillna(0).astype("float32")
    degrees["in_degree"] = degrees["in_degree"].fillna(0).astype("float32")
    degrees["total_degree"] = degrees["out_degree"] + degrees["in_degree"]
    degrees["degree_centrality"] = (degrees["total_degree"] / max(n_nodes - 1, 1)).astype("float32")

    # Clustering coefficient proxy: for each caller, count edges between their neighbors
    # Full computation is O(n*k^2) — use sample-based approximation
    logger.info("    Clustering coefficient (sampled)...")
    caller_neighbors: dict = edge_list.groupby("caller_id")["receiver_id"].apply(set).to_dict()
    receiver_callers: dict = edge_list.groupby("receiver_id")["caller_id"].apply(set).to_dict()

    cc_scores = {}
    sample_nodes = list(caller_neighbors.keys())[:5000]  # sample for speed
    for node in sample_nodes:
        neighbors = caller_neighbors.get(node, set())
        k = len(neighbors)
        if k < 2:
            cc_scores[node] = 0.0
            continue
        # Count neighbor-neighbor edges
        actual_edges = 0
        for nb in list(neighbors)[:20]:  # limit inner loop
            nb_contacts = caller_neighbors.get(nb, set()) | receiver_callers.get(nb, set())
            actual_edges += len(nb_contacts & neighbors)
        possible_edges = k * (k - 1)
        cc_scores[node] = min(actual_edges / max(possible_edges, 1), 1.0)

    degrees["clustering_coefficient"] = (
        pd.Series(cc_scores, name="clustering_coefficient")
        .reindex(degrees.index)
        .fillna(0.0)
        .astype("float32")
    )

    # Betweenness proxy: callers with high out-degree AND many unique receivers
    # who are also receivers from others (bridge nodes)
    degrees["betweenness_proxy"] = (
        degrees["degree_centrality"] * degrees["clustering_coefficient"]
    ).astype("float32")

    return degrees.reset_index().rename(columns={"index": "caller_id"})


# -- Feature Assembly ----------------------------------------------------------

def assemble_cdr_features(
    df_cdr: pd.DataFrame,
    df_graph: pd.DataFrame,
) -> pd.DataFrame:
    """
    Assemble all CDR feature groups into a single feature DataFrame.

    Args:
        df_cdr: CDR DataFrame with all computed features
        df_graph: Graph proxy features indexed by caller_id

    Returns:
        Feature DataFrame with all feature columns + labels
    """
    # Merge graph features onto CDR
    df = df_cdr.merge(df_graph, on="caller_id", how="left")

    # Fill any remaining NaN graph features
    for col in ["degree_centrality", "clustering_coefficient", "betweenness_proxy"]:
        if col in df.columns:
            df[col] = df[col].fillna(0.0).astype("float32")

    return df


# -- Normalization -------------------------------------------------------------

FEATURE_COLS_CDR = [
    # Group A
    "calls_last_5min", "calls_last_hour", "calls_last_24h",
    "sms_last_5min", "sms_last_hour",
    "unique_contacts_1h", "unique_contacts_24h",
    # Group B
    "geo_movement_speed_kmh", "country_change_flag", "cell_tower_entropy",
    # Group C
    "international_call_ratio", "night_activity_ratio",
    "avg_call_duration_sec", "sms_to_voice_ratio", "new_contact_ratio",
    # Group E
    "degree_centrality", "clustering_coefficient", "betweenness_proxy",
]

FEATURE_COLS_TXN = [
    "daily_money_volume_mad", "transaction_frequency_1h",
    "max_single_transfer_mad", "cash_out_velocity",
]


def normalize_features(
    df: pd.DataFrame,
    feature_cols: list,
    scaler: StandardScaler = None,
    fit: bool = True,
) -> Tuple[pd.DataFrame, StandardScaler]:
    """
    Normalize feature columns using StandardScaler.

    Args:
        df: DataFrame containing feature columns
        feature_cols: List of column names to normalize
        scaler: Pre-fitted scaler (for inference); fit new one if None
        fit: If True, fit the scaler on this data

    Returns:
        Tuple of (DataFrame with normalized features, fitted scaler)
    """
    cols_present = [c for c in feature_cols if c in df.columns]
    df_feat = df[cols_present].copy()

    # Handle infinities and NaN
    df_feat = df_feat.replace([np.inf, -np.inf], np.nan)
    df_feat = df_feat.fillna(0.0)

    if scaler is None:
        scaler = StandardScaler()

    if fit:
        scaled_values = scaler.fit_transform(df_feat.values.astype(np.float32))
    else:
        scaled_values = scaler.transform(df_feat.values.astype(np.float32))

    df_scaled = pd.DataFrame(
        scaled_values,
        columns=[f"{c}_scaled" for c in cols_present],
        index=df.index,
    )
    return pd.concat([df, df_scaled], axis=1), scaler


# -- Main ----------------------------------------------------------------------

def main() -> None:
    """Main entry point for feature engineering pipeline."""
    t0 = time.time()
    os.makedirs(MODELS_DIR, exist_ok=True)

    print("=" * 60)
    print("  Feature Engineering -- Telecom Fraud Detection")
    print("=" * 60)

    # Load processed data
    logger.info("Loading processed CDR data...")
    df_cdr = pd.read_parquet(os.path.join(PROCESSED_DIR, "cdr_processed.parquet"))
    logger.info(f"  CDR: {df_cdr.shape}")

    logger.info("Loading processed transaction data...")
    df_txn = pd.read_parquet(os.path.join(PROCESSED_DIR, "transactions_processed.parquet"))
    logger.info(f"  TXN: {df_txn.shape}")

    # -- Group A+B velocity and geo features
    logger.info("Computing velocity features...")
    df_cdr = compute_velocity_features(df_cdr)

    logger.info("Computing geographic features...")
    df_cdr = compute_geo_features(df_cdr)

    logger.info("Computing behavioral features...")
    df_cdr = compute_behavioral_features(df_cdr)

    # -- Group E: Graph proxies
    logger.info("Computing graph proxy features...")
    df_graph = compute_graph_proxy_features(df_cdr)

    # -- Assemble CDR features
    logger.info("Assembling CDR feature matrix...")
    df_cdr = assemble_cdr_features(df_cdr, df_graph)

    # -- Group D: Money features
    logger.info("Computing mobile money features...")
    df_txn = compute_money_features(df_txn)

    # -- Normalize
    logger.info("Normalizing CDR features...")
    df_cdr, scaler_cdr = normalize_features(df_cdr, FEATURE_COLS_CDR, fit=True)

    logger.info("Normalizing transaction features...")
    df_txn, scaler_txn = normalize_features(df_txn, FEATURE_COLS_TXN, fit=True)

    # -- Save
    cdr_feat_path = os.path.join(PROCESSED_DIR, "features.parquet")
    txn_feat_path = os.path.join(PROCESSED_DIR, "txn_features.parquet")
    scaler_cdr_path = os.path.join(MODELS_DIR, "scaler_cdr.joblib")
    scaler_txn_path = os.path.join(MODELS_DIR, "scaler_txn.joblib")

    logger.info(f"Saving CDR features to {cdr_feat_path}...")
    df_cdr.to_parquet(cdr_feat_path, index=False, engine="pyarrow")

    logger.info(f"Saving TXN features to {txn_feat_path}...")
    df_txn.to_parquet(txn_feat_path, index=False, engine="pyarrow")

    joblib.dump(scaler_cdr, scaler_cdr_path)
    joblib.dump(scaler_txn, scaler_txn_path)
    logger.info(f"Scalers saved to {MODELS_DIR}/")

    elapsed = time.time() - t0

    # -- Verification
    print("\n" + "=" * 60)
    print("  FEATURE ENGINEERING VERIFICATION")
    print("=" * 60)

    print(f"\n[CDR Features] Shape: {df_cdr.shape}")
    print(f"\n  Feature stats (raw, top features):")
    print(f"  {'Feature':<35} {'Mean':>10} {'Std':>10} {'%Null':>8}")
    print(f"  {'-'*65}")
    for col in FEATURE_COLS_CDR:
        if col in df_cdr.columns:
            s = df_cdr[col]
            pct_null = s.isna().mean() * 100
            print(f"  {col:<35} {s.mean():>10.3f} {s.std():>10.3f} {pct_null:>7.2f}%")

    print(f"\n[TXN Features] Shape: {df_txn.shape}")
    print(f"\n  Feature stats (money features):")
    print(f"  {'Feature':<35} {'Mean':>10} {'Std':>10} {'%Null':>8}")
    print(f"  {'-'*65}")
    for col in FEATURE_COLS_TXN:
        if col in df_txn.columns:
            s = df_txn[col]
            pct_null = s.isna().mean() * 100
            print(f"  {col:<35} {s.mean():>10.3f} {s.std():>10.3f} {pct_null:>7.2f}%")

    total_scaled_cols = len([c for c in df_cdr.columns if c.endswith("_scaled")])
    print(f"\n  Scaled feature columns in CDR output: {total_scaled_cols}")
    print(f"  Scaled feature columns in TXN output: "
          f"{len([c for c in df_txn.columns if c.endswith('_scaled')])}")

    print(f"\n  Output files:")
    for path in [cdr_feat_path, txn_feat_path]:
        if os.path.exists(path):
            print(f"    {path}: {os.path.getsize(path)/1024:.0f} KB")

    print(f"\n  Feature engineering time: {elapsed:.1f}s")
    print("\nOK STEP 4 complete: features.parquet saved to data/processed/")


if __name__ == "__main__":
    main()
