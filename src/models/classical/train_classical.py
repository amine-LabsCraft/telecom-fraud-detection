"""
Classical Anomaly Detection Models for Telecom Fraud.

Trains three unsupervised models on CDR features:
  1. IsolationForest (contamination=0.02, n_estimators=200)
  2. LocalOutlierFactor (n_neighbors=20, contamination=0.02)
  3. OneClassSVM (nu=0.02, kernel='rbf', gamma='scale')

Ensemble: weighted average of normalized anomaly scores.
Models saved to models/classical/ via joblib.

Usage:
    python src/models/classical/train_classical.py
"""

import os
import sys
import time
import logging
from typing import Tuple, Dict

import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
)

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

# Ensemble weights (IF performs best empirically for telecom fraud)
ENSEMBLE_WEIGHTS = {
    "isolation_forest": 0.50,
    "lof": 0.30,
    "ocsvm": 0.20,
}


# -- Data Loading --------------------------------------------------------------

def load_features(
    sample_size: int = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Load CDR features and labels for anomaly detection training.

    Args:
        sample_size: If provided, sample this many rows (for speed in testing)

    Returns:
        Tuple of (X_train_normal, X_all, y_all)
        X_train_normal: Feature matrix of normal-only samples for training
        X_all: All features for evaluation
        y_all: All labels (0=normal, 1=fraud)
    """
    logger.info("Loading features from data/processed/features.parquet...")
    df = pd.read_parquet(os.path.join(PROCESSED_DIR, "features.parquet"))

    if sample_size and len(df) > sample_size:
        df = df.sample(n=sample_size, random_state=42)
        logger.info(f"  Sampled {sample_size:,} rows")

    # Select feature columns that exist in the DataFrame
    cols_present = [c for c in FEATURE_COLS_SCALED if c in df.columns]
    missing = [c for c in FEATURE_COLS_SCALED if c not in df.columns]
    if missing:
        logger.warning(f"  Missing feature cols: {missing}")

    X = df[cols_present].values.astype(np.float32)
    y = df["fraud_flag"].values.astype(int)

    # Replace any remaining NaN/inf
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    # Normal-only training set (unsupervised: models trained on normal only)
    normal_mask = y == 0
    X_train = X[normal_mask]

    logger.info(f"  Total samples: {len(X):,} | Normal: {normal_mask.sum():,} | Fraud: {(~normal_mask).sum():,}")
    return X_train, X, y


# -- Model Training ------------------------------------------------------------

def train_isolation_forest(X_train: np.ndarray) -> IsolationForest:
    """
    Train IsolationForest anomaly detector.

    Args:
        X_train: Normal-class feature matrix for training

    Returns:
        Fitted IsolationForest model
    """
    logger.info("  Training IsolationForest (contamination=0.02, n_estimators=200)...")
    model = IsolationForest(
        contamination=0.02,
        n_estimators=200,
        max_samples="auto",
        max_features=1.0,
        bootstrap=False,
        n_jobs=-1,
        random_state=42,
        verbose=0,
    )
    model.fit(X_train)
    return model


def train_lof(X_train: np.ndarray) -> LocalOutlierFactor:
    """
    Train LocalOutlierFactor anomaly detector.

    Note: LOF with novelty=True allows scoring new samples.

    Args:
        X_train: Normal-class feature matrix for training

    Returns:
        Fitted LocalOutlierFactor model
    """
    logger.info("  Training LocalOutlierFactor (n_neighbors=20, contamination=0.02)...")
    model = LocalOutlierFactor(
        n_neighbors=20,
        contamination=0.02,
        novelty=True,  # Enables predict/score_samples on new data
        n_jobs=-1,
        algorithm="auto",
    )
    model.fit(X_train)
    return model


def train_ocsvm(X_train: np.ndarray) -> OneClassSVM:
    """
    Train OneClassSVM anomaly detector.

    Uses a subsample for training due to O(n^2) complexity.

    Args:
        X_train: Normal-class feature matrix for training

    Returns:
        Fitted OneClassSVM model
    """
    logger.info("  Training OneClassSVM (nu=0.02, kernel=rbf)...")
    # OCSVM is slow on large datasets; use representative subsample
    max_samples = min(len(X_train), 10_000)
    rng = np.random.default_rng(42)
    idx = rng.choice(len(X_train), size=max_samples, replace=False)
    X_sub = X_train[idx]

    model = OneClassSVM(
        nu=0.02,
        kernel="rbf",
        gamma="scale",
        cache_size=500,
    )
    model.fit(X_sub)
    return model


# -- Scoring -------------------------------------------------------------------

def compute_anomaly_scores(
    models: Dict,
    X: np.ndarray,
) -> Dict[str, np.ndarray]:
    """
    Compute normalized anomaly scores [0, 1] from each model.

    Higher score = more anomalous (more likely fraud).
    IsolationForest and LOF return negative scores for anomalies;
    we negate and min-max normalize to [0, 1].

    Args:
        models: Dict mapping model_name -> fitted model
        X: Feature matrix to score

    Returns:
        Dict mapping model_name -> anomaly score array [0, 1]
    """
    scores = {}
    scaler = MinMaxScaler()

    for name, model in models.items():
        logger.info(f"  Scoring with {name}...")
        if hasattr(model, "score_samples"):
            raw = model.score_samples(X)
        elif hasattr(model, "decision_function"):
            raw = model.decision_function(X)
        else:
            raw = -model.predict(X).astype(float)

        # Negate: low scores = anomaly -> high fraud score
        raw_neg = -raw.reshape(-1, 1)
        # Min-max normalize to [0, 1]
        normalized = scaler.fit_transform(raw_neg).flatten()
        scores[name] = normalized.astype(np.float32)

    return scores


def compute_ensemble_score(
    scores: Dict[str, np.ndarray],
    weights: Dict[str, float] = None,
) -> np.ndarray:
    """
    Compute weighted ensemble anomaly score.

    Args:
        scores: Dict of model_name -> score arrays
        weights: Dict of model_name -> weight (must sum to 1.0)

    Returns:
        Ensemble score array [0, 1]
    """
    if weights is None:
        weights = ENSEMBLE_WEIGHTS

    ensemble = np.zeros(len(list(scores.values())[0]), dtype=np.float32)
    for name, score in scores.items():
        w = weights.get(name, 1.0 / len(scores))
        ensemble += w * score

    return ensemble


# -- Evaluation ----------------------------------------------------------------

def evaluate_model(
    scores: np.ndarray,
    y_true: np.ndarray,
    model_name: str,
    threshold: float = 0.5,
) -> Dict:
    """
    Evaluate anomaly detection performance.

    Args:
        scores: Anomaly scores [0, 1]
        y_true: Ground truth labels (0=normal, 1=fraud)
        model_name: Name for logging
        threshold: Decision threshold for binary classification

    Returns:
        Dict of evaluation metrics
    """
    y_pred = (scores >= threshold).astype(int)
    anomaly_rate = y_pred.mean()

    # Metrics
    auc = roc_auc_score(y_true, scores) if len(np.unique(y_true)) > 1 else 0.0
    ap = average_precision_score(y_true, scores) if len(np.unique(y_true)) > 1 else 0.0
    f1 = f1_score(y_true, y_pred, zero_division=0)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)

    return {
        "model": model_name,
        "auc_roc": auc,
        "avg_precision": ap,
        "f1": f1,
        "precision": prec,
        "recall": rec,
        "anomaly_rate": anomaly_rate,
        "threshold": threshold,
    }


# -- Main ----------------------------------------------------------------------

def main() -> None:
    """Main entry point for classical model training."""
    t_start = time.time()
    os.makedirs(MODELS_DIR, exist_ok=True)

    print("=" * 60)
    print("  Classical Anomaly Detection -- Training")
    print("=" * 60)

    # Load data
    X_train, X_all, y_all = load_features()

    # Train models
    print("\n[Training Phase]")
    models = {}

    t0 = time.time()
    models["isolation_forest"] = train_isolation_forest(X_train)
    t_if = time.time() - t0
    logger.info(f"    IsolationForest trained in {t_if:.1f}s")

    t0 = time.time()
    models["lof"] = train_lof(X_train)
    t_lof = time.time() - t0
    logger.info(f"    LOF trained in {t_lof:.1f}s")

    t0 = time.time()
    models["ocsvm"] = train_ocsvm(X_train)
    t_svm = time.time() - t0
    logger.info(f"    OneClassSVM trained in {t_svm:.1f}s")

    # Score all samples
    print("\n[Scoring Phase]")
    scores = compute_anomaly_scores(models, X_all)
    scores["ensemble"] = compute_ensemble_score(scores)

    # Evaluate each model
    print("\n[Evaluation Phase]")
    results = []
    for name, score in scores.items():
        metrics = evaluate_model(score, y_all, name, threshold=0.5)
        results.append(metrics)

    # Save models and scores
    print("\n[Saving Models]")
    model_paths = {}
    for name, model in models.items():
        path = os.path.join(MODELS_DIR, f"{name}.joblib")
        joblib.dump(model, path)
        size_mb = os.path.getsize(path) / 1e6
        logger.info(f"  Saved {name}: {path} ({size_mb:.1f} MB)")
        model_paths[name] = path

    # Save ensemble scores
    scores_df = pd.DataFrame(scores)
    scores_df["fraud_flag"] = y_all
    scores_path = os.path.join(PROCESSED_DIR, "anomaly_scores.parquet")
    scores_df.to_parquet(scores_path, index=False, engine="pyarrow")
    logger.info(f"  Saved anomaly scores: {scores_path}")

    # Save training config
    config = {
        "models": list(models.keys()),
        "weights": ENSEMBLE_WEIGHTS,
        "feature_cols": FEATURE_COLS_SCALED,
        "train_size": len(X_train),
        "total_size": len(X_all),
    }
    joblib.dump(config, os.path.join(MODELS_DIR, "ensemble_config.joblib"))

    elapsed = time.time() - t_start

    # -- Verification Output
    print("\n" + "=" * 60)
    print("  MODEL VERIFICATION REPORT")
    print("=" * 60)

    print(f"\n[Model Sizes and Training Times]")
    training_times = {
        "isolation_forest": t_if,
        "lof": t_lof,
        "ocsvm": t_svm,
    }
    for name, model in models.items():
        path = os.path.join(MODELS_DIR, f"{name}.joblib")
        size_mb = os.path.getsize(path) / 1e6
        t = training_times.get(name, 0)
        print(f"  {name:<20}: {size_mb:.1f} MB | {t:.1f}s training")

    print(f"\n[Anomaly Detection Performance]")
    print(f"  {'Model':<22} {'AUC-ROC':>8} {'Avg-P':>8} {'F1':>8} {'Prec':>8} {'Rec':>8} {'Alert%':>8}")
    print(f"  {'-'*70}")
    for r in results:
        print(
            f"  {r['model']:<22} {r['auc_roc']:>8.4f} {r['avg_precision']:>8.4f} "
            f"{r['f1']:>8.4f} {r['precision']:>8.4f} {r['recall']:>8.4f} "
            f"{r['anomaly_rate']*100:>7.2f}%"
        )

    print(f"\n[Anomaly Score Distribution (fraud vs. normal)]")
    for name, score in scores.items():
        fraud_mean = score[y_all == 1].mean() if (y_all == 1).any() else 0.0
        normal_mean = score[y_all == 0].mean()
        sep = fraud_mean - normal_mean
        print(f"  {name:<22}: fraud_mean={fraud_mean:.4f} | normal_mean={normal_mean:.4f} | sep={sep:.4f}")

    print(f"\n  Total training time: {elapsed:.1f}s")
    print("\nOK STEP 5 complete: Classical models saved to models/classical/")


if __name__ == "__main__":
    main()
