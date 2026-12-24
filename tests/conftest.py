"""Shared fixtures: one small training run used by the whole suite."""

import pytest

from telecomguard.config import Settings
from telecomguard.scoring import FraudScorer
from telecomguard.simulate import simulate
from telecomguard.train import run


@pytest.fixture(scope="session")
def data():
    return simulate(n_events=12_000, n_transactions=6_000, seed=3)


@pytest.fixture(scope="session")
def trained(tmp_path_factory):
    root = tmp_path_factory.mktemp("run")
    settings = Settings(
        data_dir=root / "data", models_dir=root / "models", reports_dir=root / "reports"
    )
    metrics = run(
        settings,
        n_events=30_000,
        n_transactions=15_000,
        epochs=5,
        graph_epochs=30,
        latency_events=200,
    )
    return settings, metrics


@pytest.fixture
def scorer(trained):
    return FraudScorer.load(trained[0].model_path)


@pytest.fixture
def make_call():
    def build(**changes):
        event = {
            "timestamp": "2025-03-10T10:00:00Z",
            "caller_id": "+212661000001",
            "receiver_id": "+212661000002",
            "call_type": "voice",
            "call_duration_sec": 60,
        }
        return {**event, **changes}

    return build
