"""Training pipeline: data, features, models, honest evaluation, artifact."""

from __future__ import annotations

import json
import logging
import platform
from datetime import UTC, datetime

import joblib
import numpy as np
import pandas as pd
import sklearn
import torch

from telecomguard import __version__
from telecomguard.config import (
    N_WEEKS,
    SEED,
    START_DATE,
    TEST_WEEKS,
    TRAIN_WEEKS,
    UTC_OFFSET_HOURS,
    VALID_WEEKS,
    Settings,
)
from telecomguard.evaluate import (
    alerts,
    evaluate_events,
    measure_latency,
    ranking,
    simple_call_rules,
    simple_money_rules,
    unseen_fraud,
)
from telecomguard.features import CallFeatureStore, MoneyFeatureStore, build_features
from telecomguard.figures import draw_all
from telecomguard.graph import AccountModel, Snapshot, build_snapshot
from telecomguard.monitoring import reference_profile
from telecomguard.scoring import EventModel, f1_threshold
from telecomguard.simulate import simulate

logger = logging.getLogger(__name__)


def week_of(timestamps: pd.Series) -> np.ndarray:
    """Week number of each event, in local time."""
    local = timestamps + pd.Timedelta(hours=UTC_OFFSET_HOURS)
    return ((local - pd.Timestamp(START_DATE)).dt.days // 7).to_numpy()


def split(weeks: np.ndarray) -> dict[str, np.ndarray]:
    """Past weeks to learn, next weeks to tune, last weeks to test."""
    return {
        "train": np.isin(weeks, TRAIN_WEEKS),
        "valid": np.isin(weeks, VALID_WEEKS),
        "test": np.isin(weeks, TEST_WEEKS),
    }


def warn_if_missing(events: pd.DataFrame, weeks: dict[str, np.ndarray]) -> list[str]:
    """Say which fraud types are absent from a period; small datasets often miss some."""
    expected = set(events["fraud_type"])
    missing = [
        f"{name} ({period})"
        for period, mask in weeks.items()
        for name in sorted(expected - set(events.loc[mask, "fraud_type"]))
    ]
    if missing:
        logger.warning("Fraud types missing from a period: %s", ", ".join(missing))
    return missing


def _fit_stream(X: pd.DataFrame, y: np.ndarray, weeks: dict, epochs: int) -> EventModel:
    train, valid = weeks["train"], weeks["valid"]
    return EventModel.fit(X[train], y[train], X[valid], y[valid], epochs)


def _evaluate_accounts(
    snapshots: list[Snapshot], epochs: int
) -> tuple[AccountModel, dict, dict[str, np.ndarray]]:
    """Train the graph model, and the same network without edges for comparison."""
    groups = [[snapshots[w] for w in weeks] for weeks in (TRAIN_WEEKS, VALID_WEEKS, TEST_WEEKS)]
    train, valid, test = groups
    y_valid, y = (np.concatenate([s.y for s in group]).astype(int) for group in (valid, test))
    report, curves = {"accounts": len(y), "fraud_rate": round(float(y.mean()), 4)}, {"y": y}
    models = {}
    for name, use_edges in (("graphsage", True), ("same_network_without_edges", False)):
        model = models[name] = AccountModel(use_edges, epochs).fit(train, valid)
        curves[name] = np.concatenate([model.score(s) for s in test])
        limit = f1_threshold(y_valid, np.concatenate([model.score(s) for s in valid]))
        report[name] = {**ranking(y, curves[name]), **alerts(y, curves[name] >= limit)}
    return models["graphsage"], report, curves


def _neighbours(snapshot: Snapshot) -> dict[str, dict[str, str]]:
    """Relations of the last week, used by the network endpoint."""
    links: dict[str, dict[str, str]] = {}
    for kind, edges in (("call", snapshot.calls), ("transfer", snapshot.transfers)):
        for a, b in zip(snapshot.accounts[edges[0]], snapshot.accounts[edges[1]]):
            known = links.setdefault(a, {}).get(b)
            links[a][b] = "call+transfer" if known == "call" and kind == "transfer" else kind
    return links


def run(
    settings: Settings,
    n_events: int = 100_000,
    n_transactions: int = 50_000,
    epochs: int = 30,
    graph_epochs: int = 150,
    latency_events: int = 2_000,
) -> dict:
    """Train everything, write the artifact and return the test metrics."""
    for folder in (settings.data_dir, settings.models_dir, settings.reports_dir):
        folder.mkdir(parents=True, exist_ok=True)

    logger.info("Simulating %s calls and %s transactions", f"{n_events:,}", f"{n_transactions:,}")
    calls, money = simulate(n_events, n_transactions, SEED)
    calls.to_parquet(settings.data_dir / "calls.parquet", index=False)
    money.to_parquet(settings.data_dir / "transactions.parquet", index=False)

    logger.info("Computing features")
    X_calls = build_features(calls, CallFeatureStore())
    X_money = build_features(money, MoneyFeatureStore())
    call_weeks, money_weeks = week_of(calls["timestamp"]), week_of(money["timestamp"])
    call_split, money_split = split(call_weeks), split(money_weeks)

    warn_if_missing(calls, call_split)
    warn_if_missing(money, money_split)

    logger.info("Training the event models")
    call_model = _fit_stream(X_calls, calls["fraud_flag"].to_numpy(), call_split, epochs)
    money_model = _fit_stream(X_money, money["fraud_flag"].to_numpy(), money_split, epochs)

    logger.info("Training the account graph model")
    snapshots = [
        build_snapshot(
            week, calls[call_weeks == week], X_calls[call_weeks == week],
            money[money_weeks == week], X_money[money_weeks == week],
        )
        for week in range(N_WEEKS)
    ]  # fmt: skip
    account_model, account_report, account_curves = _evaluate_accounts(snapshots, graph_epochs)

    logger.info("Evaluating on the last weeks")
    test, money_test = call_split["test"], money_split["test"]
    call_report, call_scores = evaluate_events(
        call_model, calls[test], X_calls[test], "caller_id",
        simple_call_rules(calls[test], X_calls[test]),
    )  # fmt: skip
    money_report, money_scores = evaluate_events(
        money_model, money[money_test], X_money[money_test], "user_id",
        simple_money_rules(money[money_test], X_money[money_test]),
    )  # fmt: skip
    novelty = unseen_fraud(call_model, calls, X_calls, call_split)

    last = snapshots[-1]
    artifact = {
        "version": __version__,
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "calls": call_model,
        "money": money_model,
        "account_model": account_model,
        "account_risk": dict(zip(last.accounts, account_model.score(last).round(4).tolist())),
        "neighbours": _neighbours(last),
        "drift_profile": reference_profile(
            X_calls[call_split["train"]].to_numpy(), call_model.features
        ),
    }
    joblib.dump(artifact, settings.model_path, compress=3)

    sample = calls[test].head(latency_events)
    epochs_utc = (sample["timestamp"] - pd.Timestamp(0)) / pd.Timedelta(seconds=1)
    metrics = {
        "version": __version__,
        "trained_at": artifact["trained_at"],
        "data": {"calls": len(calls), "transactions": len(money), "synthetic": True, "seed": SEED},
        "environment": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "torch": torch.__version__,
        },
        "calls": call_report,
        "transactions": money_report,
        "accounts": account_report,
        "unseen_fraud": novelty,
        "latency": measure_latency(artifact, sample.assign(epoch=epochs_utc).to_dict("records")),
    }
    report_path = settings.reports_dir / "metrics.json"
    report_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    streams = {
        "Appels et SMS": (calls.loc[test, "fraud_flag"].to_numpy(), call_scores),
        "Mobile money": (money.loc[money_test, "fraud_flag"].to_numpy(), money_scores),
    }
    draw_all(settings.reports_dir / "figures", metrics, streams, account_curves)
    logger.info("Saved %s and %s", settings.model_path, report_path)
    return metrics
