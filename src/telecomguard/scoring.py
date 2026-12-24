"""Decision logic shared by the evaluation, the API and the Kafka worker."""

from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

from telecomguard.config import IRSF_COUNTRIES
from telecomguard.detectors import AnomalyEnsemble, fit_classifier
from telecomguard.features import (
    CDR_FEATURES,
    TXN_FEATURES,
    CallFeatureStore,
    MoneyFeatureStore,
)

NORMAL, SUSPICIOUS, FRAUD = "NORMAL", "SUSPICIOUS", "FRAUD"
REVIEW_BUDGET = 0.005  # share of legitimate events each review threshold may flag


def f1_threshold(y: np.ndarray, scores: np.ndarray) -> float:
    """Threshold with the best F1 score."""
    precision, recall, thresholds = precision_recall_curve(y, scores)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(thresholds[f1[:-1].argmax()])


@dataclass
class EventModel:
    """Classifier, anomaly ensemble and the thresholds that turn them into a decision."""

    features: list[str]
    classifier: object
    anomaly: AnomalyEnsemble
    fraud_threshold: float = 1.0
    review_threshold: float = 1.0
    anomaly_threshold: float = 1.0

    @classmethod
    def fit(
        cls, X_train: pd.DataFrame, y_train: np.ndarray, X_valid: pd.DataFrame,
        y_valid: np.ndarray, epochs: int = 30,
    ) -> EventModel:  # fmt: skip
        """Learn on the training weeks and set every threshold on the validation weeks."""
        train, valid = X_train.to_numpy(np.float32), X_valid.to_numpy(np.float32)
        model = cls(
            features=list(X_train.columns),
            classifier=fit_classifier(train, y_train),
            anomaly=AnomalyEnsemble(epochs).fit(train[y_train == 0], valid[y_valid == 0]),
        )
        scores = model.scores(valid)
        probability, anomaly = scores["classifier"], scores["anomaly"]
        model.fraud_threshold = f1_threshold(y_valid, probability)
        legitimate = y_valid == 0
        model.review_threshold = min(
            float(np.quantile(probability[legitimate], 1 - REVIEW_BUDGET)), model.fraud_threshold
        )
        model.anomaly_threshold = float(np.quantile(anomaly[legitimate], 1 - REVIEW_BUDGET))
        return model

    def scores(self, X: np.ndarray) -> dict[str, np.ndarray]:
        """Return the classifier probability and every anomaly score."""
        detectors = self.anomaly.score(X)
        anomaly = detectors.pop("ensemble")
        return {
            "classifier": self.classifier.predict_proba(X)[:, 1],
            "anomaly": anomaly,
            **detectors,
        }

    def decide(self, scores: dict[str, np.ndarray]) -> np.ndarray:
        """FRAUD when the classifier is confident, SUSPICIOUS when a human should look."""
        probability, anomaly = scores["classifier"], scores["anomaly"]
        review = (probability >= self.review_threshold) | (anomaly >= self.anomaly_threshold)
        return np.where(
            probability >= self.fraud_threshold, FRAUD, np.where(review, SUSPICIOUS, NORMAL)
        )


def call_rules(event: dict, features: dict[str, float]) -> list[str]:
    """Readable reasons shown to the analyst. They do not change the decision."""
    checks = {
        "IRSF_DESTINATION": event["country_code"] in IRSF_COUNTRIES,
        "MASS_SMS": features["sms_1h"] >= 20,
        "IMPOSSIBLE_TRAVEL": features["speed_kmh"] >= 900,
        "NIGHT_BURST": features["night_ratio_24h"] >= 0.8 and features["events_1h"] >= 5,
        "CLOSED_GROUP": features["clustering_24h"] >= 0.5 and features["contacts_24h"] >= 4,
    }
    return [name for name, hit in checks.items() if hit]


def money_rules(event: dict, features: dict[str, float]) -> list[str]:
    """Readable reasons for a mobile money transaction."""
    checks = {
        "HIGH_VOLUME_24H": features["volume_24h"] >= 10_000,
        "FAST_CASH_OUT": event["transaction_type"] == "cash_out"
        and features["cashed_out_share_2h"] >= 0.8,
        "MANY_SENDERS": features["senders_24h"] >= 3,
    }
    return [name for name, hit in checks.items() if hit]


class FraudScorer:
    """Stateful scorer: keeps 24 hours of behaviour in memory and scores new events.

    The history lives in this process, so all events of the network must go
    through the same instance.
    """

    def __init__(self, artifact: dict):
        self.artifact = artifact
        self.accounts: dict[str, float] = artifact["account_risk"]
        self.neighbours: dict[str, dict[str, str]] = artifact["neighbours"]
        self._calls, self._money = CallFeatureStore(), MoneyFeatureStore()
        self._lock = threading.Lock()

    @classmethod
    def load(cls, path: Path) -> FraudScorer:
        """Load a trained artifact. Only open files you trust: joblib runs code."""
        if not path.exists():
            raise FileNotFoundError(f"{path} not found; run 'telecomguard train' first")
        return cls(joblib.load(path))

    @property
    def active_accounts(self) -> int:
        """Accounts currently held in memory."""
        return self._calls.active_accounts

    def score_calls(self, events: list[dict]) -> tuple[list[dict], np.ndarray]:
        """Score call records; also return their features for drift monitoring."""
        return self._score(events, self._calls, "calls", CDR_FEATURES, "caller_id", call_rules)

    def score_transactions(self, events: list[dict]) -> tuple[list[dict], np.ndarray]:
        """Score mobile money transactions."""
        return self._score(events, self._money, "money", TXN_FEATURES, "user_id", money_rules)

    def _score(self, events, store, model_name, names, account_field, rules):
        started = time.perf_counter()
        with self._lock:
            features = [store.update(event) for event in events]
        model: EventModel = self.artifact[model_name]
        X = np.array([[f[name] for name in names] for f in features], dtype=np.float32)
        scores = model.scores(X)
        decisions = model.decide(scores)
        elapsed = (time.perf_counter() - started) * 1000
        results = [
            {
                "fraud_score": float(scores["classifier"][i]),
                "anomaly_score": float(scores["anomaly"][i]),
                "decision": str(decisions[i]),
                "triggered_rules": rules(event, features[i]),
                "model_scores": {name: round(float(v[i]), 4) for name, v in scores.items()},
                "account_risk": self.accounts.get(event[account_field]),
                "processing_time_ms": round(elapsed / len(events), 3),
                "request_id": uuid.uuid4().hex,
            }
            for i, event in enumerate(events)
        ]
        return results, X
