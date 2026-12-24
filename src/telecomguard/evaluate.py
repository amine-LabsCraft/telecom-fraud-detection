"""Measurements on the test weeks, which no model or threshold has seen."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from telecomguard.config import IRSF_COUNTRIES, SEED
from telecomguard.detectors import fit_classifier
from telecomguard.scoring import FRAUD, NORMAL, EventModel, FraudScorer, f1_threshold


def _round(value: float) -> float:
    return round(float(value), 4)


def ranking(y: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    """ROC-AUC and average precision."""
    return {
        "roc_auc": _round(roc_auc_score(y, scores)),
        "average_precision": _round(average_precision_score(y, scores)),
    }


def alerts(y: np.ndarray, flagged: np.ndarray) -> dict[str, float]:
    """Precision, recall and false positive rate of a set of alerts."""
    hits = int((flagged & (y == 1)).sum())
    return {
        "alerts": int(flagged.sum()),
        "precision": _round(hits / max(flagged.sum(), 1)),
        "recall": _round(hits / max((y == 1).sum(), 1)),
        "false_positive_rate": _round(flagged[y == 0].mean()),
    }


def clustered_interval(
    y: np.ndarray, scores: np.ndarray, accounts: np.ndarray, rounds: int = 200
) -> dict[str, list[float]]:
    """95 % intervals, resampling accounts because events of one attack are not independent."""
    rng = np.random.default_rng(SEED)
    codes, names = pd.factorize(accounts)
    samples = []
    for _ in range(rounds):
        drawn = np.bincount(rng.integers(0, len(names), len(names)), minlength=len(names))
        weights = drawn[codes]
        keep = weights > 0
        if len(np.unique(y[keep])) == 2:
            args = {"y_true": y[keep], "y_score": scores[keep], "sample_weight": weights[keep]}
            samples.append((roc_auc_score(**args), average_precision_score(**args)))
    low, high = np.quantile(samples, [0.025, 0.975], axis=0)
    return {
        "roc_auc": [_round(low[0]), _round(high[0])],
        "average_precision": [_round(low[1]), _round(high[1])],
    }


def by_incident(events: pd.DataFrame, flagged: np.ndarray) -> dict[str, dict]:
    """For each fraud type: attacks caught at least once and events needed to catch them."""
    table = events.loc[events["fraud_flag"] == 1, ["fraud_type", "incident_id"]].copy()
    table["flagged"] = flagged[events["fraud_flag"].to_numpy() == 1]
    table["rank"] = table.groupby("incident_id").cumcount() + 1
    summary = {}
    for name, group in table.groupby("fraud_type"):
        first = group[group["flagged"]].groupby("incident_id")["rank"].min()
        incidents = group["incident_id"].nunique()
        summary[name] = {
            "events": len(group),
            "event_recall": _round(group["flagged"].mean()),
            "incidents": incidents,
            "incidents_caught": len(first),
            "median_events_before_alert": float(first.median()) if len(first) else None,
        }
    return summary


def simple_call_rules(events: pd.DataFrame, X: pd.DataFrame) -> np.ndarray:
    """Baseline an operator could write in an afternoon."""
    return (
        events["country_code"].isin(IRSF_COUNTRIES) | (X["sms_1h"] >= 20) | (X["speed_kmh"] >= 900)
    ).to_numpy()


def simple_money_rules(events: pd.DataFrame, X: pd.DataFrame) -> np.ndarray:
    """Baseline for transactions: large daily volume or a fast, near-total cash-out."""
    fast = (events["transaction_type"] == "cash_out") & (X["cashed_out_share_2h"] >= 0.8)
    return ((X["volume_24h"] >= 10_000) | fast).to_numpy()


def evaluate_events(
    model: EventModel, events: pd.DataFrame, X: pd.DataFrame, account: str, rules: np.ndarray
) -> tuple[dict, dict[str, np.ndarray]]:
    """Full report for one event stream, plus the raw scores used by the figures."""
    y = events["fraud_flag"].to_numpy()
    scores = model.scores(X.to_numpy(np.float32))
    decision = model.decide(scores)
    report = {
        "events": len(y),
        "fraud_rate": _round(y.mean()),
        "ranking": {name: ranking(y, values) for name, values in scores.items()},
        "classifier_interval_95": clustered_interval(
            y, scores["classifier"], events[account].to_numpy()
        ),
        "decisions": {
            "FRAUD": alerts(y, decision == FRAUD),
            "FRAUD or SUSPICIOUS": alerts(y, decision != NORMAL),
            "simple rules": alerts(y, rules),
        },
        "by_type": by_incident(events, decision != NORMAL),
    }
    return report, scores


def unseen_fraud(
    model: EventModel, events: pd.DataFrame, X: pd.DataFrame, weeks: dict[str, np.ndarray]
) -> dict[str, dict]:
    """Remove one fraud type from the history, then see who still catches it.

    This is the realistic question behind "can it detect new fraud?", because the
    classifier otherwise trains and tests on attacks of the same kind.
    """
    values, y = X.to_numpy(np.float32), events["fraud_flag"].to_numpy()
    types = events["fraud_type"].to_numpy()
    test = weeks["test"]
    novel = model.scores(values[test])["anomaly"] >= model.anomaly_threshold
    report = {}
    for name in sorted(set(types[test]) - {"none"}):
        known = types != name
        train, valid = weeks["train"] & known, weeks["valid"] & known
        classifier = fit_classifier(values[train], y[train])
        limit = f1_threshold(y[valid], classifier.predict_proba(values[valid])[:, 1])
        caught = classifier.predict_proba(values[test])[:, 1] >= limit
        rows = types[test] == name
        incidents = events.loc[test, "incident_id"].to_numpy()[rows]

        def share(flags: np.ndarray, rows=rows, incidents=incidents) -> float:
            return _round(pd.Series(flags[rows]).groupby(incidents).max().mean())

        report[name] = {
            "incidents": int(len(np.unique(incidents))),
            "classifier_only": share(caught),
            "anomaly_only": share(novel),
            "both": share(caught | novel),
        }
    return report


def measure_latency(artifact: dict, records: list[dict], warm_up: int = 50) -> dict[str, float]:
    """Time the real scoring path, one event at a time."""
    scorer, timings = FraudScorer(artifact), []
    for record in records:
        started = time.perf_counter()
        scorer.score_calls([record])
        timings.append((time.perf_counter() - started) * 1000)
    timings = timings[warm_up:]
    p50, p95, p99 = np.quantile(timings, [0.5, 0.95, 0.99])
    scorer, started = FraudScorer(artifact), time.perf_counter()
    scorer.score_calls(records)
    batch = len(records) / (time.perf_counter() - started)
    return {
        "events": len(timings),
        "p50_ms": _round(p50),
        "p95_ms": _round(p95),
        "p99_ms": _round(p99),
        "batch_events_per_second": round(batch),
    }
