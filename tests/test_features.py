import numpy as np
import pandas as pd
import pytest

from telecomguard.features import (
    CDR_FEATURES,
    TXN_FEATURES,
    CallFeatureStore,
    MoneyFeatureStore,
    build_features,
    haversine_km,
    is_night,
    to_epoch,
)

T0 = to_epoch("2025-03-10T10:00:00Z")


def call(seconds=0, **changes):
    event = {
        "epoch": T0 + seconds, "caller_id": "A", "receiver_id": "B", "call_type": "voice",
        "call_duration_sec": 60, "cell_tower_id": "T1", "latitude": 33.57, "longitude": -7.59,
        "country_code": "MA", "roaming_flag": False,
    }  # fmt: skip
    return {**event, **changes}


def money(seconds=0, **changes):
    event = {
        "epoch": T0 + seconds, "user_id": "A", "counterparty_id": "B",
        "amount_mad": 100.0, "transaction_type": "transfer",
    }  # fmt: skip
    return {**event, **changes}


def test_feature_names(data):
    assert list(CallFeatureStore().update(call())) == CDR_FEATURES
    assert list(MoneyFeatureStore().update(money())) == TXN_FEATURES


def test_windows_count_only_recent_events():
    store = CallFeatureStore()
    for seconds in (0, 3000, 3500):
        store.update(call(seconds))
    result = store.update(call(3700))
    assert (result["events_5m"], result["events_1h"], result["events_24h"]) == (2, 3, 4)
    assert store.update(call(3700 + 86_401))["events_24h"] == 1


def test_accounts_are_independent():
    store = CallFeatureStore()
    store.update(call())
    assert store.update(call(1, caller_id="C"))["events_24h"] == 1


def test_event_more_than_a_day_late():
    calls, transactions = CallFeatureStore(), MoneyFeatureStore()
    calls.update(call(200_000))
    transactions.update(money(200_000))
    assert calls.update(call(0))["events_24h"] == 1
    assert transactions.update(money(0))["volume_24h"] == 100


def test_late_event_does_not_see_the_future():
    store = CallFeatureStore()
    store.update(call(600))
    assert store.update(call(0))["events_24h"] == 1


def test_impossible_travel():
    store = CallFeatureStore()
    store.update(call())
    abroad = store.update(call(3600, latitude=48.8566, longitude=2.3522))
    assert abroad["speed_kmh"] == 1000
    assert haversine_km(33.5731, -7.5898, 48.8566, 2.3522) == pytest.approx(1890, rel=0.02)


def test_reciprocity_and_clustering():
    store = CallFeatureStore()
    store.update(call(0, caller_id="B", receiver_id="A"))
    store.update(call(1, caller_id="B", receiver_id="C"))
    store.update(call(2, receiver_id="B"))
    result = store.update(call(3, receiver_id="C"))
    assert result["reciprocity_24h"] == 0.5
    assert result["clustering_24h"] == 0.5


def test_fast_cash_out():
    store = MoneyFeatureStore()
    store.update(money(0, user_id="V1", counterparty_id="M", amount_mad=500))
    store.update(money(60, user_id="V2", counterparty_id="M", amount_mad=500))
    result = store.update(
        money(600, user_id="M", counterparty_id="X", amount_mad=900, transaction_type="cash_out")
    )
    assert (result["received_2h"], result["senders_24h"]) == (1000, 2)
    assert result["cashed_out_share_2h"] == pytest.approx(0.9)


@pytest.mark.parametrize(
    ("time", "expected"),
    [("20:59:00", False), ("21:00:00", True), ("04:59:00", True), ("05:00:00", False)],
)
def test_night_uses_moroccan_time(time, expected):
    assert is_night(to_epoch(f"2025-03-10T{time}Z")) is expected


def test_features_never_use_later_events(data):
    """Cutting the future off must not change the past."""
    for events, store in zip(data, (CallFeatureStore, MoneyFeatureStore)):
        full = build_features(events, store())
        half = build_features(events.head(3000), store())
        pd.testing.assert_frame_equal(full.head(3000), half)
        assert np.isfinite(full.to_numpy()).all()


def test_old_accounts_are_forgotten(monkeypatch):
    monkeypatch.setattr(CallFeatureStore, "SWEEP_EVERY", 5)
    store = CallFeatureStore()
    for i in range(4):
        store.update(call(i, caller_id=f"C{i}"))
    store.update(call(200_000, caller_id="new"))
    assert store.active_accounts == 1
