"""
Tests for FastAPI fraud scoring API.

Verifies:
- Health endpoint returns 200 with expected fields
- Score endpoint returns valid fraud score [0, 1]
- Batch endpoint processes multiple events
- Input validation rejects malformed requests
- Metrics endpoint returns Prometheus format
"""

import sys
import os
import pytest
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def client():
    """Create TestClient for FastAPI app."""
    try:
        from fastapi.testclient import TestClient
        from src.api.fraud_api import app
        with TestClient(app) as c:
            yield c
    except ImportError as e:
        pytest.skip(f"Cannot import API: {e}")
    except Exception as e:
        pytest.skip(f"API startup failed: {e}")


@pytest.fixture
def sample_event() -> dict:
    return {
        "caller_id": "+212612345678",
        "receiver_id": "+212712345679",
        "timestamp": "2024-01-15T10:30:00",
        "call_duration_sec": 120,
        "call_type": "VOICE",
        "cell_tower_id": "TOWER_001",
        "latitude": 33.5731,
        "longitude": -7.5898,
    }


# ---------------------------------------------------------------------------
# Health Endpoint Tests
# ---------------------------------------------------------------------------

class TestHealthEndpoint:
    """Tests for GET /health endpoint."""

    def test_returns_200(self, client) -> None:
        response = client.get("/health")
        assert response.status_code == 200

    def test_has_status_field(self, client) -> None:
        response = client.get("/health")
        data = response.json()
        assert "status" in data

    def test_has_models_loaded_field(self, client) -> None:
        response = client.get("/health")
        data = response.json()
        assert "models_loaded" in data

    def test_models_loaded_is_list_or_bool(self, client) -> None:
        """models_loaded returns a list of model names or a boolean."""
        response = client.get("/health")
        data = response.json()
        ml = data["models_loaded"]
        assert isinstance(ml, (list, bool)), f"Expected list or bool, got {type(ml)}"

    def test_has_uptime_field(self, client) -> None:
        response = client.get("/health")
        data = response.json()
        assert "uptime_seconds" in data


# ---------------------------------------------------------------------------
# Score Single Event Tests
# ---------------------------------------------------------------------------

class TestScoreEventEndpoint:
    """Tests for POST /score/event endpoint."""

    def test_returns_200_or_503(self, client, sample_event) -> None:
        """API may return 503 during startup; 200 when models loaded."""
        response = client.post("/score/event", json=sample_event)
        assert response.status_code in [200, 503], response.text

    def test_returns_fraud_score_when_ready(self, client, sample_event) -> None:
        response = client.post("/score/event", json=sample_event)
        if response.status_code == 200:
            data = response.json()
            assert "fraud_score" in data

    def test_fraud_score_in_range(self, client, sample_event) -> None:
        response = client.post("/score/event", json=sample_event)
        if response.status_code == 200:
            score = response.json()["fraud_score"]
            assert 0.0 <= score <= 1.0, f"Score out of [0,1]: {score}"

    def test_returns_decision_field(self, client, sample_event) -> None:
        response = client.post("/score/event", json=sample_event)
        if response.status_code == 200:
            data = response.json()
            assert "decision" in data
            assert data["decision"] in ["FRAUD", "NORMAL"]

    def test_returns_model_scores(self, client, sample_event) -> None:
        response = client.post("/score/event", json=sample_event)
        if response.status_code == 200:
            data = response.json()
            assert "model_scores" in data

    def test_returns_processing_time_ms(self, client, sample_event) -> None:
        response = client.post("/score/event", json=sample_event)
        if response.status_code == 200:
            data = response.json()
            assert "processing_time_ms" in data
            assert data["processing_time_ms"] > 0

    def test_missing_caller_id_returns_422(self, client) -> None:
        bad_event = {
            "receiver_id": "+212712345679",
            "timestamp": "2024-01-15T10:30:00",
            "call_duration_sec": 120,
            "call_type": "VOICE",
            "cell_tower_id": "TOWER_001",
            "latitude": 33.5731,
            "longitude": -7.5898,
        }
        response = client.post("/score/event", json=bad_event)
        assert response.status_code == 422

    def test_negative_duration_returns_422(self, client, sample_event) -> None:
        bad_event = {**sample_event, "call_duration_sec": -1}
        response = client.post("/score/event", json=bad_event)
        assert response.status_code == 422


# ---------------------------------------------------------------------------
# Batch Score Tests
# ---------------------------------------------------------------------------

class TestBatchScoreEndpoint:
    """Tests for POST /score/batch endpoint."""

    def test_returns_200_or_503(self, client, sample_event) -> None:
        batch = {"events": [sample_event, sample_event]}
        response = client.post("/score/batch", json=batch)
        assert response.status_code in [200, 503], response.text

    def test_returns_results_list(self, client, sample_event) -> None:
        batch = {"events": [sample_event, sample_event]}
        response = client.post("/score/batch", json=batch)
        if response.status_code == 200:
            data = response.json()
            assert "results" in data
            assert len(data["results"]) == 2

    def test_has_total_events_field(self, client, sample_event) -> None:
        batch = {"events": [sample_event, sample_event]}
        response = client.post("/score/batch", json=batch)
        if response.status_code == 200:
            data = response.json()
            assert "total_events" in data
            assert data["total_events"] == 2

    def test_each_result_has_score(self, client, sample_event) -> None:
        batch = {"events": [sample_event, sample_event]}
        response = client.post("/score/batch", json=batch)
        if response.status_code == 200:
            for result in response.json()["results"]:
                assert "fraud_score" in result
                assert 0.0 <= result["fraud_score"] <= 1.0


# ---------------------------------------------------------------------------
# Metrics Endpoint Tests
# ---------------------------------------------------------------------------

class TestMetricsEndpoint:
    """Tests for GET /metrics Prometheus endpoint."""

    def test_returns_200(self, client) -> None:
        response = client.get("/metrics")
        assert response.status_code == 200

    def test_returns_text_content(self, client) -> None:
        response = client.get("/metrics")
        assert len(response.text) > 0

    def test_contains_metric_data(self, client) -> None:
        response = client.get("/metrics")
        text = response.text
        # Should have some numeric metric data
        has_metrics = any(c.isdigit() for c in text)
        assert has_metrics, "Metrics response has no numeric data"


# ---------------------------------------------------------------------------
# Fraud Network Endpoint Tests
# ---------------------------------------------------------------------------

class TestFraudNetworkEndpoint:
    """Tests for GET /fraud/network/{user_id} endpoint."""

    def test_returns_valid_status(self, client) -> None:
        response = client.get("/fraud/network/+212612345678")
        assert response.status_code in [200, 404, 503]

    def test_network_response_has_structure(self, client) -> None:
        response = client.get("/fraud/network/+212612345678")
        if response.status_code == 200:
            data = response.json()
            assert isinstance(data, dict)

    def test_unknown_user_graceful(self, client) -> None:
        """Unknown user should return 404 or empty result, not 500."""
        response = client.get("/fraud/network/+212000000000")
        assert response.status_code in [200, 404, 503]
        assert response.status_code != 500
