import numpy as np
import pandas as pd
import pytest
import torch

from telecomguard.detectors import AnomalyEnsemble
from telecomguard.graph import SAGELayer, build_snapshot
from telecomguard.monitoring import DriftMonitor, reference_profile
from telecomguard.scoring import FRAUD, NORMAL, SUSPICIOUS, EventModel, f1_threshold
from telecomguard.train import split, warn_if_missing, week_of


def test_split_follows_time_without_overlap(data):
    times = data[0]["timestamp"]
    masks = split(week_of(times))
    assert (sum(m.astype(int) for m in masks.values()) == 1).all()
    assert times[masks["train"]].max() < times[masks["valid"]].min()
    assert times[masks["valid"]].max() < times[masks["test"]].min()


def test_missing_fraud_types_are_reported():
    events = pd.DataFrame({"fraud_type": ["none", "irsf", "none"]})
    periods = {"train": np.array([True, True, False]), "test": np.array([False, False, True])}
    assert warn_if_missing(events, periods) == ["irsf (test)"]


def test_f1_threshold():
    assert f1_threshold(np.array([0, 0, 1, 1]), np.array([0.1, 0.4, 0.6, 0.9])) == 0.6


def test_anomaly_scores_are_calibrated():
    rng = np.random.default_rng(0)
    X = rng.gamma(2, 1, (3000, 5)).astype(np.float32)
    model = AnomalyEnsemble(epochs=3).fit(X[:2000], X[2000:])
    scores = model.score(X[2000:])
    for name in model.models:
        assert np.quantile(scores[name], 0.99) == pytest.approx(0.5, abs=0.02)
    assert model.score(np.full((1, 5), 60, np.float32))["ensemble"][0] > 0.6


def test_score_does_not_depend_on_the_batch(scorer):
    model = scorer.artifact["calls"]
    X = np.random.default_rng(0).gamma(1, 2, (20, len(model.features))).astype(np.float32)
    whole = model.scores(X)
    for name, values in whole.items():
        alone = np.concatenate([model.scores(row[None])[name] for row in X])
        np.testing.assert_allclose(values, alone, rtol=1e-4, atol=1e-6)


def test_decision_levels():
    model = EventModel([], None, None, 0.8, 0.3, 0.7)
    scores = {
        "classifier": np.array([0.9, 0.5, 0.1, 0.1]),
        "anomaly": np.array([0.0, 0.0, 0.9, 0.1]),
    }
    assert model.decide(scores).tolist() == [FRAUD, SUSPICIOUS, SUSPICIOUS, NORMAL]


def test_graph_layer_averages_neighbours():
    layer = SAGELayer(1, 1, relations=1)
    with torch.no_grad():
        layer.own.weight.fill_(0), layer.own.bias.fill_(0), layer.neighbours[0].weight.fill_(1)
    x = torch.tensor([[1.0], [3.0], [10.0]])
    edges = torch.tensor([[0, 1], [2, 2]])
    assert layer(x, [edges]).squeeze().tolist() == [0.0, 0.0, 2.0]


def test_snapshot_links_only_active_accounts():
    calls = pd.DataFrame({"caller_id": ["A", "B"], "receiver_id": ["B", "Z"], "fraud_flag": [0, 1]})
    money = pd.DataFrame({"user_id": ["A"], "counterparty_id": ["B"], "fraud_flag": [0]})
    snapshot = build_snapshot(
        0, calls, pd.DataFrame({"f": [1.0, 2.0]}), money, pd.DataFrame({"g": [3.0]})
    )
    assert snapshot.accounts.tolist() == ["A", "B"]
    assert snapshot.y.tolist() == [0, 1]
    assert snapshot.calls.tolist() == snapshot.transfers.tolist() == [[0, 1], [1, 0]]


def test_drift_monitor():
    rng = np.random.default_rng(0)
    names = ["normal", "mostly_zero"]
    X = np.column_stack([rng.normal(size=5000), rng.random(5000) < 0.02]).astype(float)
    same, moved = (DriftMonitor(reference_profile(X, names)) for _ in range(2))
    assert same.report()["status"] == "insufficient_data"
    same.add(X[:2000])
    assert same.report()["status"] == "stable"
    moved.add(np.column_stack([rng.normal(2, 1, 2000), rng.random(2000) < 0.6]).astype(float))
    report = moved.report()
    assert report["status"] == "drift"
    assert min(report["psi"].values()) > 0.25


def test_metrics_are_plausible_not_perfect(trained):
    metrics = trained[1]
    calls = metrics["calls"]
    assert 0.80 < calls["ranking"]["classifier"]["roc_auc"] < 0.999
    assert calls["decisions"]["FRAUD or SUSPICIOUS"]["false_positive_rate"] < 0.05
    low, high = calls["classifier_interval_95"]["roc_auc"]
    assert low <= calls["ranking"]["classifier"]["roc_auc"] <= high
    assert set(metrics["unseen_fraud"]) == set(calls["by_type"])
    assert (trained[0].reports_dir / "figures" / "04_graphe.png").exists()
