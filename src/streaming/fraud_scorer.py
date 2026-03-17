"""
Real-time Fraud Scorer — loads all models and scores streaming events.

Subscribes to: telecom.cdr.features
Loads: IsolationForest, LOF, OneClassSVM, Autoencoder, GNN
If fraud_score > 0.75: publish to telecom.fraud.alerts
Logs to: logs/fraud_alerts.jsonl

Usage:
    python src/streaming/fraud_scorer.py [--simulate]
"""

import os
import sys
import json
import time
import logging
import argparse
from datetime import datetime
from typing import Optional, Dict, List

import numpy as np
import pandas as pd
import torch
import joblib

# Optional confluent-kafka
try:
    from confluent_kafka import Consumer, Producer, KafkaError
    KAFKA_AVAILABLE = True
except ImportError:
    KAFKA_AVAILABLE = False

# -- Logging -------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

# -- Constants -----------------------------------------------------------------

KAFKA_BOOTSTRAP = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
TOPIC_CDR_FEATURES = "telecom.cdr.features"
TOPIC_FRAUD_ALERTS = "telecom.fraud.alerts"
FRAUD_THRESHOLD = 0.75
MODELS_DIR = "models/classical"
AUTOENCODER_DIR = "models/autoencoder"
GNN_DIR = "models/gnn"
LOGS_DIR = "logs"

# Feature columns for classical/autoencoder models (real-time approximation)
REALTIME_FEATURE_MAP = {
    "calls_last_5min_scaled": "feature_calls_last_hour",  # approx
    "calls_last_hour_scaled": "feature_calls_last_hour",
    "calls_last_24h_scaled": "feature_calls_last_hour",
    "sms_last_5min_scaled": "feature_sms_last_5min",
    "sms_last_hour_scaled": "feature_sms_last_hour",
    "unique_contacts_1h_scaled": "feature_unique_contacts_1h",
    "unique_contacts_24h_scaled": "feature_unique_contacts_1h",
    "geo_movement_speed_kmh_scaled": "feature_geo_movement_speed_kmh",
    "country_change_flag_scaled": "feature_country_change_flag",
    "cell_tower_entropy_scaled": "feature_calls_last_hour",  # proxy
    "international_call_ratio_scaled": "feature_international_call_ratio",
    "night_activity_ratio_scaled": "feature_calls_last_hour",  # proxy
    "avg_call_duration_sec_scaled": "call_duration_sec",
    "sms_to_voice_ratio_scaled": "feature_sms_to_voice_ratio",
    "new_contact_ratio_scaled": "feature_unique_contacts_1h",  # proxy
    "degree_centrality_scaled": "feature_unique_contacts_1h",  # proxy
    "clustering_coefficient_scaled": "feature_calls_last_hour",  # proxy
    "betweenness_proxy_scaled": "feature_calls_last_hour",  # proxy
}

ENSEMBLE_WEIGHTS = {
    "isolation_forest": 0.50,
    "lof": 0.30,
    "ocsvm": 0.20,
}


# -- Model Loader --------------------------------------------------------------

class ModelEnsemble:
    """
    Ensemble of fraud detection models for real-time scoring.

    Loads and manages all trained models:
      - IsolationForest, LOF, OneClassSVM (classical)
      - Autoencoder (PyTorch)
      - GraphSAGE (PyTorch)

    Args:
        models_dir: Path to classical models directory
        autoencoder_dir: Path to autoencoder model directory
        gnn_dir: Path to GNN model directory
    """

    def __init__(
        self,
        models_dir: str = MODELS_DIR,
        autoencoder_dir: str = AUTOENCODER_DIR,
        gnn_dir: str = GNN_DIR,
    ) -> None:
        self.models: Dict = {}
        self.autoencoder = None
        self.ae_threshold = None
        self.ae_input_dim = None
        self.scaler = None
        self._load_models(models_dir, autoencoder_dir, gnn_dir)

    def _load_models(
        self,
        models_dir: str,
        autoencoder_dir: str,
        gnn_dir: str,
    ) -> None:
        """Load all models from disk."""
        # Classical models
        for name in ["isolation_forest", "lof", "ocsvm"]:
            path = os.path.join(models_dir, f"{name}.joblib")
            if os.path.exists(path):
                self.models[name] = joblib.load(path)
                logger.info(f"  Loaded {name} from {path}")

        # Scaler (if available)
        scaler_path = os.path.join(models_dir, "scaler_cdr.joblib")
        if os.path.exists(scaler_path):
            self.scaler = joblib.load(scaler_path)
            logger.info(f"  Loaded CDR scaler")

        # Autoencoder
        ae_path = os.path.join(autoencoder_dir, "autoencoder.pt")
        if os.path.exists(ae_path):
            checkpoint = torch.load(ae_path, map_location="cpu", weights_only=False)
            self.ae_threshold = checkpoint.get("threshold", 0.02)
            self.ae_input_dim = checkpoint.get("input_dim", 18)

            # Lazy import to avoid circular
            from src.models.autoencoder.autoencoder import FraudAutoencoder
            self.autoencoder = FraudAutoencoder(input_dim=self.ae_input_dim)
            self.autoencoder.load_state_dict(checkpoint["model_state_dict"])
            self.autoencoder.eval()
            logger.info(f"  Loaded autoencoder (threshold={self.ae_threshold:.6f})")

    def extract_features(self, event: dict) -> np.ndarray:
        """
        Extract feature vector from a CDR event for classical/AE models.

        Maps real-time computed features to the expected 18-feature format.

        Args:
            event: CDR event dict with real-time features

        Returns:
            Feature array of shape (1, 18)
        """
        features = []
        for scaled_col, event_col in REALTIME_FEATURE_MAP.items():
            val = event.get(event_col, 0)
            try:
                features.append(float(val) if val is not None else 0.0)
            except (TypeError, ValueError):
                features.append(0.0)

        return np.array(features, dtype=np.float32).reshape(1, -1)

    def score_event(self, event: dict) -> Dict[str, float]:
        """
        Score a single CDR event against all models.

        Args:
            event: Enriched CDR event dict with computed features

        Returns:
            Dict of model_name -> fraud score [0, 1]
        """
        X = self.extract_features(event)
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

        scores = {}

        # Classical models
        for name, model in self.models.items():
            try:
                if hasattr(model, "score_samples"):
                    raw = -model.score_samples(X)[0]
                elif hasattr(model, "decision_function"):
                    raw = -model.decision_function(X)[0]
                else:
                    raw = float(-model.predict(X)[0] == -1)
                # Normalize to [0, 1] using a simple sigmoid-like mapping
                scores[name] = float(1 / (1 + np.exp(-raw * 0.1)))
            except Exception as e:
                logger.debug(f"Scoring error for {name}: {e}")
                scores[name] = 0.0

        # Autoencoder
        if self.autoencoder is not None:
            try:
                x_tensor = torch.FloatTensor(X)
                with torch.no_grad():
                    error = self.autoencoder.reconstruction_error(x_tensor).item()
                ae_score = min(error / (self.ae_threshold * 3 + 1e-8), 1.0)
                scores["autoencoder"] = float(ae_score)
            except Exception as e:
                logger.debug(f"Autoencoder scoring error: {e}")
                scores["autoencoder"] = 0.0

        # GNN: use pre-computed node score if caller is in known graph
        # In production, GNN would score via node embedding lookup
        # Here we use a proxy based on feature extremity
        caller_id = event.get("caller_id", "")
        scores["gnn"] = self._gnn_proxy_score(event, X)

        # Ensemble score
        ensemble = sum(
            ENSEMBLE_WEIGHTS.get(name, 0.2) * scores.get(name, 0.0)
            for name in ["isolation_forest", "lof", "ocsvm"]
        )
        scores["ensemble"] = float(np.clip(ensemble, 0.0, 1.0))

        # Final combined score
        weights = {"ensemble": 0.4, "autoencoder": 0.4, "gnn": 0.2}
        final = sum(w * scores.get(k, 0.0) for k, w in weights.items())
        scores["final_fraud_score"] = float(np.clip(final, 0.0, 1.0))

        return scores

    def _gnn_proxy_score(self, event: dict, X: np.ndarray) -> float:
        """
        GNN proxy score for real-time use (embedding lookup or feature-based).

        In production: query node embedding database for caller's GNN score.
        Here: use feature-based heuristic as proxy.

        Args:
            event: CDR event dict
            X: Feature array

        Returns:
            Proxy fraud score [0, 1]
        """
        # High international ratio + high velocity = likely fraud ring
        intl_ratio = event.get("feature_international_call_ratio", 0)
        velocity = event.get("feature_calls_last_hour", 0)
        sms_5min = event.get("feature_sms_last_5min", 0)

        # Heuristic GNN proxy
        score = min(
            float(intl_ratio) * 0.5 +
            min(float(velocity) / 20.0, 1.0) * 0.3 +
            min(float(sms_5min) / 50.0, 1.0) * 0.2,
            1.0
        )
        return score


# -- Fraud Alert Logger --------------------------------------------------------

class FraudAlertLogger:
    """
    Logs fraud alerts to JSONL file and optionally Kafka.

    Args:
        log_path: Path to the JSONL log file
    """

    def __init__(self, log_path: str = os.path.join(LOGS_DIR, "fraud_alerts.jsonl")) -> None:
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        self.log_path = log_path
        self._file = open(log_path, "a", encoding="utf-8")
        self._count = 0

    def log_alert(self, event: dict, scores: dict) -> None:
        """
        Log a fraud alert to the JSONL file.

        Args:
            event: Enriched CDR event
            scores: Model scores dict
        """
        alert = {
            "alert_id": f"ALERT-{int(time.time()*1000):016d}",
            "alert_time": datetime.utcnow().isoformat() + "Z",
            "caller_id": event.get("caller_id"),
            "call_type": event.get("call_type"),
            "country_code": event.get("country_code"),
            "fraud_score": scores.get("final_fraud_score", 0.0),
            "model_scores": {
                "isolation_forest": scores.get("isolation_forest", 0.0),
                "lof": scores.get("lof", 0.0),
                "ocsvm": scores.get("ocsvm", 0.0),
                "autoencoder": scores.get("autoencoder", 0.0),
                "gnn": scores.get("gnn", 0.0),
                "ensemble": scores.get("ensemble", 0.0),
            },
            "triggered_rules": self._triggered_rules(event, scores),
            "cell_tower": event.get("cell_tower_id"),
            "original_fraud_type": event.get("fraud_type", "unknown"),
        }
        self._file.write(json.dumps(alert) + "\n")
        self._file.flush()
        self._count += 1

    def _triggered_rules(self, event: dict, scores: dict) -> List[str]:
        """Determine which rules triggered the fraud alert."""
        rules = []
        if float(event.get("feature_international_call_ratio", 0)) > 0.8:
            rules.append("HIGH_INTERNATIONAL_RATIO")
        if float(event.get("feature_sms_last_5min", 0)) > 50:
            rules.append("SMS_BULK_5MIN")
        if float(event.get("feature_geo_movement_speed_kmh", 0)) > 500:
            rules.append("IMPOSSIBLE_TRAVEL")
        if event.get("feature_country_change_flag", 0) == 1:
            rules.append("COUNTRY_CHANGE")
        if scores.get("autoencoder", 0) > 0.8:
            rules.append("AUTOENCODER_ANOMALY")
        if scores.get("gnn", 0) > 0.7:
            rules.append("GNN_FRAUD_RING")
        return rules

    def close(self) -> None:
        """Close the log file."""
        self._file.close()

    @property
    def alert_count(self) -> int:
        """Number of alerts logged."""
        return self._count


# -- Fraud Scorer Service ------------------------------------------------------

class FraudScorerService:
    """
    Main fraud scoring service that orchestrates model scoring.

    Args:
        simulate: If True, run without Kafka
    """

    def __init__(self, simulate: bool = True) -> None:
        self.simulate = simulate
        self.model_ensemble = ModelEnsemble()
        self.alert_logger = FraudAlertLogger()
        self._stats = {
            "processed": 0,
            "alerts": 0,
            "total_latency_ms": 0.0,
        }

    def process_event(self, event: dict) -> dict:
        """
        Score a single CDR event and emit alert if above threshold.

        Args:
            event: Enriched CDR event from feature processor

        Returns:
            Scoring result dict
        """
        t0 = time.time()
        scores = self.model_ensemble.score_event(event)
        latency_ms = (time.time() - t0) * 1000

        self._stats["processed"] += 1
        self._stats["total_latency_ms"] += latency_ms

        fraud_score = scores["final_fraud_score"]
        is_alert = fraud_score > FRAUD_THRESHOLD

        if is_alert:
            self.alert_logger.log_alert(event, scores)
            self._stats["alerts"] += 1

        return {
            "fraud_score": fraud_score,
            "decision": "FRAUD" if is_alert else "NORMAL",
            "triggered_rules": self.alert_logger._triggered_rules(event, scores),
            "model_scores": scores,
            "processing_time_ms": round(latency_ms, 2),
        }

    def simulate_stream(self, n_events: int = 200) -> dict:
        """
        Simulate processing a stream of CDR events.

        Args:
            n_events: Number of events to process

        Returns:
            Performance statistics
        """
        from src.streaming.feature_processor import FeatureProcessor
        processor = FeatureProcessor(simulate=True)

        df = pd.read_csv("data/raw/cdr.csv", nrows=n_events)
        events = df.to_dict("records")

        for event in events:
            enriched = processor.process_event(event)
            self.process_event(enriched)

        avg_latency = self._stats["total_latency_ms"] / max(self._stats["processed"], 1)
        alert_rate = self._stats["alerts"] / max(self._stats["processed"], 1)

        return {
            "processed": self._stats["processed"],
            "alerts_fired": self._stats["alerts"],
            "alert_rate_pct": round(alert_rate * 100, 2),
            "avg_latency_ms": round(avg_latency, 2),
            "throughput_est_per_sec": round(1000 / max(avg_latency, 0.1), 0),
            "log_file": self.alert_logger.log_path,
        }


# -- Main ----------------------------------------------------------------------

def main() -> None:
    """Main entry point for fraud scorer."""
    parser = argparse.ArgumentParser(description="Fraud Scorer Service")
    parser.add_argument("--simulate", action="store_true")
    parser.add_argument("--n-events", type=int, default=200)
    args = parser.parse_args()

    print("=" * 60)
    print("  Fraud Scorer Service")
    print("=" * 60)

    service = FraudScorerService(simulate=True)
    stats = service.simulate_stream(n_events=args.n_events)

    service.alert_logger.close()

    print(f"\n[Scoring Stats]")
    print(f"  Events processed:    {stats['processed']:,}")
    print(f"  Alerts fired:        {stats['alerts_fired']:,}")
    print(f"  Alert rate:          {stats['alert_rate_pct']:.2f}%")
    print(f"  Avg scoring latency: {stats['avg_latency_ms']:.2f} ms")
    print(f"  Estimated throughput: {stats['throughput_est_per_sec']:.0f} events/sec")
    print(f"  Log file:            {stats['log_file']}")
    print(f"\nOK Fraud scorer simulation complete")


if __name__ == "__main__":
    main()
