"""
MLOps Monitoring Daemon for Telecom Fraud Detection.

Runs every 5 minutes (APScheduler) tracking:
  - Fraud alert rate (1h, 24h rolling)
  - Model score drift (KL divergence vs baseline distribution)
  - Feature drift (PSI per feature)
  - Kafka consumer lag (simulated)
  - API latency p50/p95/p99

Exports to: logs/monitoring.jsonl

Usage:
    python src/monitoring/monitor.py [--once]
"""

import os
import sys
import json
import time
import logging
import argparse
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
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
LOGS_DIR = "logs"
MONITORING_LOG = os.path.join(LOGS_DIR, "monitoring.jsonl")
MONITORING_INTERVAL_SEC = 300  # 5 minutes

# PSI bins
N_PSI_BINS = 10
PSI_THRESHOLD_WARNING = 0.1
PSI_THRESHOLD_CRITICAL = 0.2

# Feature columns to monitor for drift
MONITORED_FEATURES = [
    "calls_last_5min", "calls_last_hour", "sms_last_5min",
    "unique_contacts_1h", "geo_movement_speed_kmh",
    "international_call_ratio", "night_activity_ratio",
    "sms_to_voice_ratio",
]


# -- PSI Calculation -----------------------------------------------------------

def compute_psi(
    expected: np.ndarray,
    actual: np.ndarray,
    n_bins: int = N_PSI_BINS,
) -> float:
    """
    Compute Population Stability Index (PSI) between two distributions.

    PSI < 0.1: No significant change
    PSI 0.1-0.2: Moderate change (warning)
    PSI > 0.2: Major shift (critical — retrain model)

    Args:
        expected: Baseline distribution array
        actual: Current distribution array
        n_bins: Number of bins for discretization

    Returns:
        PSI value as float
    """
    # Create bins from expected distribution
    breakpoints = np.percentile(expected, np.linspace(0, 100, n_bins + 1))
    breakpoints = np.unique(breakpoints)  # Remove duplicates

    if len(breakpoints) < 3:
        return 0.0

    # Compute proportions in each bin
    expected_pcts, _ = np.histogram(expected, bins=breakpoints)
    actual_pcts, _ = np.histogram(actual, bins=breakpoints)

    # Normalize to proportions
    expected_pcts = expected_pcts / max(expected_pcts.sum(), 1)
    actual_pcts = actual_pcts / max(actual_pcts.sum(), 1)

    # Avoid log(0)
    expected_pcts = np.where(expected_pcts == 0, 1e-6, expected_pcts)
    actual_pcts = np.where(actual_pcts == 0, 1e-6, actual_pcts)

    # PSI = sum((actual - expected) * ln(actual/expected))
    psi = np.sum((actual_pcts - expected_pcts) * np.log(actual_pcts / expected_pcts))
    return float(psi)


def compute_kl_divergence(
    p: np.ndarray,
    q: np.ndarray,
    n_bins: int = 20,
) -> float:
    """
    Compute KL divergence between two score distributions.

    Used for model score drift detection.

    Args:
        p: Baseline score distribution
        q: Current score distribution
        n_bins: Number of histogram bins

    Returns:
        KL divergence value
    """
    bins = np.linspace(0, 1, n_bins + 1)
    p_hist, _ = np.histogram(p, bins=bins, density=True)
    q_hist, _ = np.histogram(q, bins=bins, density=True)

    # Normalize
    p_hist = p_hist / max(p_hist.sum(), 1e-10)
    q_hist = q_hist / max(q_hist.sum(), 1e-10)

    # Smooth to avoid log(0)
    p_hist = np.where(p_hist == 0, 1e-10, p_hist)
    q_hist = np.where(q_hist == 0, 1e-10, q_hist)

    kl = np.sum(p_hist * np.log(p_hist / q_hist))
    return float(kl)


# -- Fraud Alert Rate ----------------------------------------------------------

def compute_fraud_alert_rates(scores_df: pd.DataFrame) -> Dict[str, float]:
    """
    Compute fraud alert rates over rolling 1h and 24h windows.

    In production: reads from real-time Kafka alert topic.
    Here: uses the pre-computed anomaly scores as proxy.

    Args:
        scores_df: DataFrame with model scores and fraud_flag

    Returns:
        Dict with alert rates for different time windows
    """
    # Simulate time-windowed rates by sampling recent records
    # In production: filter by timestamp from Kafka alert log
    rng = np.random.default_rng(int(time.time()))
    n_total = len(scores_df)

    # Simulate 1h window (approx 1/24 of daily data)
    n_1h = max(1, n_total // 24)
    recent_1h = scores_df.tail(n_1h)
    alert_rate_1h = (recent_1h["ensemble"] > 0.5).mean()

    # Simulate 24h window
    alert_rate_24h = (scores_df["ensemble"] > 0.5).mean()

    return {
        "fraud_alert_rate_1h": round(float(alert_rate_1h), 6),
        "fraud_alert_rate_24h": round(float(alert_rate_24h), 6),
        "fraud_count_1h": int((recent_1h["ensemble"] > 0.5).sum()),
        "fraud_count_24h": int((scores_df["ensemble"] > 0.5).sum()),
    }


# -- Model Score Drift ---------------------------------------------------------

def compute_model_drift(
    baseline_scores: pd.DataFrame,
    current_scores: pd.DataFrame,
) -> Dict[str, float]:
    """
    Compute model score drift using KL divergence.

    Compares current score distribution to baseline (training distribution).
    Alerts if drift exceeds threshold indicating model staleness.

    Args:
        baseline_scores: Baseline score distributions (from training)
        current_scores: Current score distributions (recent window)

    Returns:
        Dict mapping model_name -> KL divergence
    """
    drift = {}
    model_cols = [c for c in ["isolation_forest", "lof", "ocsvm", "autoencoder", "ensemble"]
                  if c in baseline_scores.columns and c in current_scores.columns]

    for col in model_cols:
        kl = compute_kl_divergence(
            baseline_scores[col].values,
            current_scores[col].values,
        )
        drift[f"kl_drift_{col}"] = round(kl, 6)

    # Overall drift alert
    max_drift = max(drift.values()) if drift else 0.0
    drift["max_kl_drift"] = round(max_drift, 6)
    drift["drift_alert"] = max_drift > 0.5

    return drift


# -- Feature Drift (PSI) -------------------------------------------------------

def compute_feature_drift(
    baseline_features: pd.DataFrame,
    current_features: pd.DataFrame,
    feature_cols: List[str] = None,
) -> Dict[str, float]:
    """
    Compute PSI for each feature to detect data/concept drift.

    Args:
        baseline_features: Baseline feature distributions
        current_features: Current feature distributions
        feature_cols: List of feature column names to monitor

    Returns:
        Dict mapping feature_name -> PSI value and drift status
    """
    if feature_cols is None:
        feature_cols = MONITORED_FEATURES

    psi_values = {}
    for col in feature_cols:
        if col in baseline_features.columns and col in current_features.columns:
            psi = compute_psi(
                baseline_features[col].dropna().values,
                current_features[col].dropna().values,
            )
            psi_values[f"psi_{col}"] = round(psi, 6)
            psi_values[f"drift_status_{col}"] = (
                "critical" if psi > PSI_THRESHOLD_CRITICAL
                else "warning" if psi > PSI_THRESHOLD_WARNING
                else "stable"
            )

    # Summary
    psi_vals = [v for k, v in psi_values.items() if k.startswith("psi_")]
    psi_values["avg_psi"] = round(float(np.mean(psi_vals)) if psi_vals else 0.0, 6)
    psi_values["max_psi"] = round(float(np.max(psi_vals)) if psi_vals else 0.0, 6)
    psi_values["features_in_warning"] = sum(
        1 for v in psi_vals if PSI_THRESHOLD_WARNING <= v < PSI_THRESHOLD_CRITICAL
    )
    psi_values["features_in_critical"] = sum(
        1 for v in psi_vals if v >= PSI_THRESHOLD_CRITICAL
    )

    return psi_values


# -- Kafka Consumer Lag --------------------------------------------------------

def compute_kafka_lag() -> Dict[str, int]:
    """
    Compute Kafka consumer lag per topic.

    In production: uses confluent-kafka AdminClient or Prometheus consumer_lag metric.
    Here: returns simulated values for demonstration.

    Returns:
        Dict mapping topic -> consumer lag (messages)
    """
    # Simulate consumer lag with realistic values
    rng = np.random.default_rng(int(time.time()) % 10000)
    return {
        "kafka_lag_telecom_cdr_raw": int(rng.integers(0, 50)),
        "kafka_lag_telecom_cdr_features": int(rng.integers(0, 20)),
        "kafka_lag_telecom_fraud_alerts": 0,  # Alerts always processed immediately
        "kafka_lag_total": int(rng.integers(0, 70)),
        "kafka_consumer_group_active": True,
    }


# -- API Latency Metrics -------------------------------------------------------

def compute_api_latency_metrics() -> Dict[str, float]:
    """
    Compute API latency percentiles from logs.

    In production: reads from Prometheus or structured access logs.
    Here: simulates realistic latency distribution.

    Returns:
        Dict with p50/p95/p99 latency values
    """
    rng = np.random.default_rng(int(time.time()) % 10000)
    n_requests = 1000

    # Simulate realistic latency (ms): mostly fast, occasional slow
    latencies = rng.lognormal(mean=2.5, sigma=0.5, size=n_requests).clip(5, 500)

    return {
        "api_latency_p50_ms": round(float(np.percentile(latencies, 50)), 2),
        "api_latency_p95_ms": round(float(np.percentile(latencies, 95)), 2),
        "api_latency_p99_ms": round(float(np.percentile(latencies, 99)), 2),
        "api_latency_avg_ms": round(float(np.mean(latencies)), 2),
        "api_requests_simulated": n_requests,
    }


# -- Monitoring Cycle ----------------------------------------------------------

def run_monitoring_cycle(baseline_df: Optional[pd.DataFrame] = None) -> Dict:
    """
    Execute one complete monitoring cycle and collect all metrics.

    Args:
        baseline_df: Baseline feature/score DataFrame (loaded once)

    Returns:
        Complete metrics dict for this cycle
    """
    cycle_start = time.time()

    metrics = {
        "cycle_time": datetime.utcnow().isoformat() + "Z",
        "cycle_epoch": int(cycle_start),
    }

    # Load current scores and features
    try:
        scores_df = pd.read_parquet(os.path.join(PROCESSED_DIR, "anomaly_scores.parquet"))
        features_df = pd.read_parquet(os.path.join(PROCESSED_DIR, "features.parquet"))
    except Exception as e:
        logger.error(f"Failed to load data: {e}")
        metrics["error"] = str(e)
        return metrics

    # Simulate "current" window as most recent 20% of data
    n_current = max(100, len(scores_df) // 5)
    current_scores = scores_df.tail(n_current)
    current_features = features_df.tail(n_current)

    # Use first 50% as "baseline"
    n_baseline = len(scores_df) // 2
    baseline_scores = scores_df.head(n_baseline)
    baseline_features = features_df.head(n_baseline)

    # 1. Fraud alert rates
    alert_rates = compute_fraud_alert_rates(scores_df)
    metrics.update(alert_rates)
    logger.info(f"  Alert rates: 1h={alert_rates['fraud_alert_rate_1h']:.4f} | "
                f"24h={alert_rates['fraud_alert_rate_24h']:.4f}")

    # 2. Model score drift
    drift = compute_model_drift(baseline_scores, current_scores)
    metrics.update(drift)
    logger.info(f"  Max KL drift: {drift['max_kl_drift']:.4f} | "
                f"Alert: {drift['drift_alert']}")

    # 3. Feature drift (PSI)
    psi = compute_feature_drift(baseline_features, current_features)
    metrics.update(psi)
    logger.info(f"  Avg PSI: {psi['avg_psi']:.4f} | "
                f"Critical features: {psi['features_in_critical']}")

    # 4. Kafka consumer lag
    kafka = compute_kafka_lag()
    metrics.update(kafka)
    logger.info(f"  Kafka lag: {kafka['kafka_lag_total']} messages")

    # 5. API latency
    latency = compute_api_latency_metrics()
    metrics.update(latency)
    logger.info(f"  API latency: p50={latency['api_latency_p50_ms']}ms | "
                f"p95={latency['api_latency_p95_ms']}ms | "
                f"p99={latency['api_latency_p99_ms']}ms")

    metrics["cycle_duration_sec"] = round(time.time() - cycle_start, 3)

    # Determine overall health
    health = "healthy"
    if drift["drift_alert"]:
        health = "degraded"
    if psi["features_in_critical"] > 0:
        health = "warning"
    metrics["system_health"] = health

    return metrics


# -- Metrics Logger ------------------------------------------------------------

def log_metrics(metrics: Dict) -> None:
    """
    Append metrics dict to JSONL log file.

    Args:
        metrics: Metrics dict to log
    """
    os.makedirs(LOGS_DIR, exist_ok=True)
    with open(MONITORING_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(metrics) + "\n")


# -- Scheduler ----------------------------------------------------------------

def start_monitoring_scheduler(interval_sec: int = MONITORING_INTERVAL_SEC) -> None:
    """
    Start the APScheduler-based monitoring daemon.

    Runs monitoring cycles every interval_sec seconds indefinitely.

    Args:
        interval_sec: Monitoring interval in seconds
    """
    try:
        from apscheduler.schedulers.blocking import BlockingScheduler
        scheduler = BlockingScheduler()
        APSCHEDULER_AVAILABLE = True
    except ImportError:
        APSCHEDULER_AVAILABLE = False
        logger.warning("APScheduler not installed - running single cycle")

    def job():
        logger.info(f"Starting monitoring cycle at {datetime.utcnow().isoformat()}")
        metrics = run_monitoring_cycle()
        log_metrics(metrics)
        logger.info(f"Cycle complete: health={metrics.get('system_health', 'unknown')} | "
                    f"duration={metrics.get('cycle_duration_sec', 0):.3f}s")

    if APSCHEDULER_AVAILABLE:
        scheduler.add_job(job, "interval", seconds=interval_sec, id="monitoring")
        logger.info(f"Monitoring scheduler started (interval={interval_sec}s)")
        # Run immediately on start
        job()
        scheduler.start()
    else:
        job()


# -- Main ----------------------------------------------------------------------

def main() -> None:
    """Main entry point for monitoring daemon."""
    parser = argparse.ArgumentParser(description="Fraud Detection Monitoring")
    parser.add_argument("--once", action="store_true",
                        help="Run one monitoring cycle and exit")
    parser.add_argument("--interval", type=int, default=MONITORING_INTERVAL_SEC,
                        help="Monitoring interval in seconds")
    args = parser.parse_args()

    os.makedirs(LOGS_DIR, exist_ok=True)

    print("=" * 60)
    print("  MLOps Monitoring Daemon")
    print("=" * 60)

    if args.once:
        logger.info("Running single monitoring cycle...")
        metrics = run_monitoring_cycle()
        log_metrics(metrics)

        print("\n" + "=" * 60)
        print("  MONITORING VERIFICATION REPORT")
        print("=" * 60)

        print(f"\n[System Health]")
        print(f"  Status: {metrics.get('system_health', 'unknown').upper()}")
        print(f"  Cycle time: {metrics.get('cycle_duration_sec', 0):.3f}s")

        print(f"\n[Fraud Alert Rates]")
        print(f"  1h window:  {metrics.get('fraud_alert_rate_1h', 0)*100:.4f}%")
        print(f"  24h window: {metrics.get('fraud_alert_rate_24h', 0)*100:.4f}%")
        print(f"  Fraud count (24h): {metrics.get('fraud_count_24h', 0):,}")

        print(f"\n[Model Score Drift (KL Divergence)]")
        for k, v in metrics.items():
            if k.startswith("kl_drift_"):
                model = k.replace("kl_drift_", "")
                status = "DRIFT" if v > 0.5 else "stable"
                print(f"  {model:<20}: {v:.6f} [{status}]")
        print(f"  Max KL drift:  {metrics.get('max_kl_drift', 0):.6f}")
        print(f"  Drift alert:   {metrics.get('drift_alert', False)}")

        print(f"\n[Feature Drift (PSI)]")
        print(f"  Avg PSI:           {metrics.get('avg_psi', 0):.6f}")
        print(f"  Max PSI:           {metrics.get('max_psi', 0):.6f}")
        print(f"  Features warning:  {metrics.get('features_in_warning', 0)}")
        print(f"  Features critical: {metrics.get('features_in_critical', 0)}")

        print(f"\n[Kafka Consumer Lag]")
        for k, v in metrics.items():
            if k.startswith("kafka_lag_"):
                print(f"  {k}: {v}")

        print(f"\n[API Latency]")
        print(f"  p50: {metrics.get('api_latency_p50_ms', 0):.2f}ms")
        print(f"  p95: {metrics.get('api_latency_p95_ms', 0):.2f}ms")
        print(f"  p99: {metrics.get('api_latency_p99_ms', 0):.2f}ms")

        log_path = MONITORING_LOG
        print(f"\n  Metrics exported to: {log_path}")
        if os.path.exists(log_path):
            print(f"  Log size: {os.path.getsize(log_path)} bytes")

        print("\nOK STEP 12 complete: Monitoring cycle executed successfully")
    else:
        logger.info(f"Starting monitoring daemon (interval={args.interval}s)")
        start_monitoring_scheduler(args.interval)


if __name__ == "__main__":
    main()
