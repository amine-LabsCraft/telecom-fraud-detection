import json
import os
import uuid
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from telecomguard.api import create_app
from telecomguard.features import CallFeatureStore, build_features
from telecomguard.schemas import CallEvent
from telecomguard.stream import score_messages


@pytest.fixture
def client(scorer):
    with TestClient(create_app(scorer)) as test_client:
        yield test_client


def premium_calls(make_call, count=12):
    return [
        make_call(
            timestamp=f"2025-03-10T10:{i * 4:02d}:00Z", receiver_id="+2241234567",
            country_code="GN", call_duration_sec=600,
        )
        for i in range(count)
    ]  # fmt: skip


def test_served_features_equal_training_features(trained, scorer):
    """The first version of the project broke this rule: the scaler was never applied."""
    calls = pd.read_parquet(trained[0].data_dir / "calls.parquet").head(1500)
    offline = build_features(calls, CallFeatureStore()).to_numpy()
    events = [
        CallEvent.model_validate(row).record()
        for row in calls[list(CallEvent.model_fields)].to_dict("records")
    ]
    results, online = scorer.score_calls(events)
    np.testing.assert_allclose(online, offline, rtol=1e-6)
    expected = scorer.artifact["calls"].scores(offline)["classifier"]
    np.testing.assert_allclose([r["fraud_score"] for r in results], expected, rtol=1e-6)


def test_score_rises_with_behaviour(client, make_call):
    results = [client.post("/score/event", json=e).json() for e in premium_calls(make_call)]
    assert results[-1]["fraud_score"] > results[0]["fraud_score"]
    assert results[-1]["decision"] == "FRAUD"
    assert "IRSF_DESTINATION" in results[-1]["triggered_rules"]


def test_batch_equals_single_events(trained, make_call):
    from telecomguard.scoring import FraudScorer

    events = premium_calls(make_call)
    scores = []
    for path in ("batch", "event"):
        with TestClient(create_app(FraudScorer.load(trained[0].model_path))) as client:
            if path == "batch":
                body = client.post("/score/batch", json={"events": events}).json()
                rows = body["results"]
                assert body["total_events"] == len(events)
                assert body["fraud_count"] == sum(r["decision"] == "FRAUD" for r in rows)
            else:
                rows = [client.post("/score/event", json=e).json() for e in events]
            scores.append([r["fraud_score"] for r in rows])
    assert scores[0] == pytest.approx(scores[1], rel=1e-6)


def test_ordinary_call_is_normal(client, make_call):
    result = client.post("/score/event", json=make_call(call_type="VOICE", country_code="ma"))
    assert result.status_code == 200
    assert result.json()["decision"] == "NORMAL"


@pytest.mark.parametrize(
    "change",
    [
        {"call_type": "fax"}, {"call_duration_sec": -1}, {"latitude": 91}, {"caller_id": ""},
        {"caller_id": "<script>"}, {"timestamp": "yesterday"}, {"country_code": "MOROCCO"},
        {"timestamp": (datetime.now(UTC) + timedelta(days=3)).isoformat()},
    ],
)  # fmt: skip
def test_invalid_events_are_rejected(client, make_call, change):
    assert client.post("/score/event", json=make_call(**change)).status_code == 422


def test_batch_limits(client, make_call):
    assert client.post("/score/batch", json={"events": []}).status_code == 422
    too_many = {"events": [make_call()] * 1001}
    assert client.post("/score/batch", json=too_many).status_code == 422


def test_transaction(client):
    event = {
        "timestamp": "2025-03-10T10:00:00Z", "user_id": "+212661000001",
        "counterparty_id": "+212661000002", "amount_mad": 120,
    }  # fmt: skip
    assert client.post("/score/transaction", json=event).json()["decision"] == "NORMAL"
    assert client.post("/score/transaction", json={**event, "amount_mad": 0}).status_code == 422


def test_network(client, scorer):
    user = next(iter(scorer.neighbours))
    body = client.get(f"/fraud/network/{user}").json()
    assert body["total_neighbours"] == len(scorer.neighbours[user])
    risks = [n["risk"] for n in body["neighbours"]]
    assert risks == sorted(risks, reverse=True)
    assert client.get("/fraud/network/unknown").status_code == 404


def test_operations_endpoints(client, make_call):
    client.post("/score/event", json=make_call())
    assert client.get("/health").json()["status"] == "healthy"
    assert client.get("/monitoring/drift").json()["status"] == "insufficient_data"
    text = client.get("/metrics").text
    assert 'telecomguard_decisions_total{decision="NORMAL",stream="calls"} 1.0' in text
    assert "TelecomGuard" in client.get("/").text


def test_dashboard_never_injects_html(client):
    assert "innerHTML" not in client.get("/dashboard").text


def test_missing_model_is_explained(tmp_path):
    from telecomguard.scoring import FraudScorer

    with pytest.raises(FileNotFoundError, match="telecomguard train"):
        FraudScorer.load(tmp_path / "absent.joblib")


def test_worker_skips_bad_messages_and_restores_order(scorer, make_call):
    payloads = [json.dumps(e).encode() for e in reversed(premium_calls(make_call))]
    alerts, counts = score_messages(scorer, [b"not json", b"{}", *payloads])
    assert counts["INVALID"] == 2
    assert counts.total() == len(payloads) + 2
    assert len(alerts) == counts["FRAUD"] + counts["SUSPICIOUS"] > 0
    times = [a["timestamp"] for a in alerts]
    assert times == sorted(times)


@pytest.mark.kafka
@pytest.mark.skipif(not os.getenv("KAFKA_TEST_SERVERS"), reason="KAFKA_TEST_SERVERS not set")
def test_kafka_end_to_end(trained, scorer):
    from confluent_kafka import Consumer

    from telecomguard.config import TOPIC_ALERTS
    from telecomguard.stream import create_topics, produce, run_worker

    settings = replace(
        trained[0],
        kafka_servers=os.environ["KAFKA_TEST_SERVERS"],
        consumer_group=f"test-{uuid.uuid4().hex}",
    )
    create_topics(settings)
    events = pd.read_parquet(settings.data_dir / "calls.parquet").tail(2000)
    assert produce(settings, events) == 2000
    totals = run_worker(settings, scorer, idle_timeout=10)
    expected = totals["FRAUD"] + totals["SUSPICIOUS"]
    assert totals.total() >= 2000
    assert expected > 0

    consumer = Consumer(
        {
            "bootstrap.servers": settings.kafka_servers,
            "group.id": f"check-{uuid.uuid4().hex}",
            "auto.offset.reset": "earliest",
        }
    )
    consumer.subscribe([TOPIC_ALERTS])
    alerts = []
    for _ in range(30):
        alerts += consumer.consume(1000, timeout=1)
        if len(alerts) >= expected:
            break
    consumer.close()
    assert len(alerts) == expected
    assert json.loads(alerts[0].value())["decision"] in {"FRAUD", "SUSPICIOUS"}

    # Offsets are committed: a restarted worker has nothing left to read.
    assert run_worker(settings, scorer, idle_timeout=8).total() == 0
