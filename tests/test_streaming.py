"""
Tests for Kafka streaming components.

Verifies:
- CDR Producer serialization and simulation mode
- SlidingWindowState thread safety and windowing
- Feature processor real-time feature computation
- Fraud scorer model ensemble scoring
- Alert logging structure
"""

import sys
import os
import pytest
import json
import time
import threading
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


# ---------------------------------------------------------------------------
# CDR Producer Tests
# ---------------------------------------------------------------------------

class TestCDRProducer:
    """Tests for CDR message production."""

    @pytest.fixture
    def sample_cdr_record(self) -> dict:
        return {
            "caller_id": "+212612345678",
            "receiver_id": "+212712345679",
            "timestamp": "2024-01-15T10:30:00",
            "call_duration_sec": 120,
            "call_type": "VOICE",
            "cell_tower_id": "TOWER_001",
            "latitude": 33.5731,
            "longitude": -7.5898,
            "fraud_flag": 0,
            "fraud_type": "NONE",
        }

    def test_serialize_cdr_record(self, sample_cdr_record) -> None:
        try:
            from src.streaming.cdr_producer import serialize_cdr_record
        except ImportError:
            pytest.skip("Cannot import cdr_producer")
        serialized = serialize_cdr_record(sample_cdr_record)
        assert isinstance(serialized, (str, bytes))

    def test_serialized_is_valid_json(self, sample_cdr_record) -> None:
        try:
            from src.streaming.cdr_producer import serialize_cdr_record
        except ImportError:
            pytest.skip("Cannot import cdr_producer")
        serialized = serialize_cdr_record(sample_cdr_record)
        if isinstance(serialized, bytes):
            serialized = serialized.decode("utf-8")
        parsed = json.loads(serialized)
        assert parsed["caller_id"] == sample_cdr_record["caller_id"]

    def test_serialized_has_ingestion_time(self, sample_cdr_record) -> None:
        try:
            from src.streaming.cdr_producer import serialize_cdr_record
        except ImportError:
            pytest.skip("Cannot import cdr_producer")
        serialized = serialize_cdr_record(sample_cdr_record)
        if isinstance(serialized, bytes):
            serialized = serialized.decode("utf-8")
        parsed = json.loads(serialized)
        assert "kafka_ingestion_time" in parsed

    def test_producer_simulation_mode(self) -> None:
        """Producer should work in simulation mode (no Kafka required)."""
        try:
            from src.streaming.cdr_producer import CDRProducer
        except ImportError:
            pytest.skip("Cannot import CDRProducer")
        # Uses simulate=True parameter
        producer = CDRProducer(simulate=True)
        assert producer is not None
        assert producer.simulate is True


# ---------------------------------------------------------------------------
# SlidingWindowState Tests
# ---------------------------------------------------------------------------

class TestSlidingWindowState:
    """Tests for thread-safe sliding window state."""

    @pytest.fixture
    def window_state(self):
        try:
            from src.streaming.feature_processor import SlidingWindowState
            return SlidingWindowState(window_minutes=60)
        except ImportError:
            pytest.skip("Cannot import SlidingWindowState")

    def test_instantiation(self, window_state) -> None:
        assert window_state is not None

    def test_add_and_get_events(self, window_state) -> None:
        event = {
            "caller_id": "+212612345678",
            "timestamp": datetime.now().isoformat(),
            "call_type": "VOICE",
            "latitude": 33.59,
            "longitude": -7.62,
            "cell_tower_id": "T1",
        }
        window_state.add_event("+212612345678", event)
        # get_window returns events within the window
        events = window_state.get_window("+212612345678")
        assert len(events) >= 1

    def test_thread_safety(self, window_state) -> None:
        """Concurrent writes should not raise errors."""
        errors = []
        caller = "+212612111111"

        def add_events():
            for i in range(20):
                try:
                    event = {
                        "caller_id": caller,
                        "timestamp": datetime.now().isoformat(),
                        "call_type": "VOICE",
                        "latitude": 33.59,
                        "longitude": -7.62,
                        "cell_tower_id": f"T{i}",
                    }
                    window_state.add_event(caller, event)
                except Exception as e:
                    errors.append(str(e))

        threads = [threading.Thread(target=add_events) for _ in range(5)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(errors) == 0, f"Thread safety errors: {errors}"

    def test_unknown_caller_returns_empty(self, window_state) -> None:
        events = window_state.get_window("+212600000000")
        assert len(events) == 0

    def test_multiple_events_accumulate(self, window_state) -> None:
        caller = "+212612777777"
        for i in range(5):
            window_state.add_event(caller, {
                "caller_id": caller,
                "timestamp": datetime.now().isoformat(),
                "call_type": "VOICE",
                "latitude": 33.59,
                "longitude": -7.62,
                "cell_tower_id": "T1",
            })
        events = window_state.get_window(caller)
        assert len(events) == 5


# ---------------------------------------------------------------------------
# Feature Processor Tests
# ---------------------------------------------------------------------------

class TestFeatureProcessor:
    """Tests for real-time feature computation."""

    @pytest.fixture
    def processor(self):
        try:
            from src.streaming.feature_processor import FeatureProcessor
            return FeatureProcessor()
        except ImportError:
            pytest.skip("Cannot import FeatureProcessor")

    @pytest.fixture
    def sample_event(self) -> dict:
        return {
            "caller_id": "+212612345678",
            "receiver_id": "+212712345679",
            "timestamp": datetime.now().isoformat(),
            "call_duration_sec": 120,
            "call_type": "VOICE",
            "cell_tower_id": "TOWER_001",
            "latitude": 33.5731,
            "longitude": -7.5898,
            "fraud_flag": 0,
            "fraud_type": "NONE",
        }

    def test_process_event_returns_dict(self, processor, sample_event) -> None:
        features = processor.process_event(sample_event)
        assert isinstance(features, dict)
        assert len(features) > 0

    def test_features_include_caller_id(self, processor, sample_event) -> None:
        features = processor.process_event(sample_event)
        assert "caller_id" in features

    def test_features_include_some_count_metric(self, processor, sample_event) -> None:
        """Features dict should include at least one numeric metric."""
        features = processor.process_event(sample_event)
        numeric_values = [v for v in features.values() if isinstance(v, (int, float))]
        assert len(numeric_values) > 0, "No numeric features computed"

    def test_window_size_increases_with_events(self, processor) -> None:
        """After 3 events, window_size should be 3 or feature count increases."""
        caller = "+212612888888"
        for i in range(3):
            event = {
                "caller_id": caller,
                "receiver_id": f"+2127{i:08d}",
                "timestamp": datetime.now().isoformat(),
                "call_duration_sec": 60,
                "call_type": "VOICE",
                "cell_tower_id": "T1",
                "latitude": 33.59,
                "longitude": -7.62,
                "fraud_flag": 0,
                "fraud_type": "NONE",
            }
            features = processor.process_event(event)

        # window_size is a field in the computed features
        window_size = features.get("window_size", 0)
        assert window_size >= 2, f"Expected window_size >= 2 after 3 events, got {window_size}"


# ---------------------------------------------------------------------------
# Fraud Scorer Tests
# ---------------------------------------------------------------------------

class TestFraudScorer:
    """Tests for fraud scoring ensemble."""

    @pytest.fixture(scope="class")
    def scorer(self):
        try:
            from src.streaming.fraud_scorer import ModelEnsemble
            return ModelEnsemble()
        except (ImportError, FileNotFoundError) as e:
            pytest.skip(f"Cannot create ModelEnsemble: {e}")

    @pytest.fixture
    def sample_features(self) -> dict:
        return {
            "caller_id": "+212612345678",
            "feature_calls_last_hour": 2,
            "feature_sms_last_5min": 0,
            "feature_sms_last_hour": 3,
            "feature_unique_contacts_1h": 5,
            "feature_geo_movement_speed_kmh": 50.0,
            "feature_country_change_flag": 0,
            "feature_international_call_ratio": 0.1,
            "feature_sms_to_voice_ratio": 0.3,
        }

    def test_score_event_returns_dict(self, scorer, sample_features) -> None:
        result = scorer.score_event(sample_features)
        assert isinstance(result, dict)

    def test_final_score_in_range(self, scorer, sample_features) -> None:
        result = scorer.score_event(sample_features)
        # Key is "final_fraud_score" in this implementation
        score_key = "final_fraud_score"
        assert score_key in result, f"Expected '{score_key}' in {list(result.keys())}"
        score = result[score_key]
        assert 0.0 <= score <= 1.0, f"Score out of [0,1]: {score}"

    def test_individual_model_scores_present(self, scorer, sample_features) -> None:
        result = scorer.score_event(sample_features)
        assert "isolation_forest" in result
        assert "autoencoder" in result

    def test_scores_are_numeric(self, scorer, sample_features) -> None:
        result = scorer.score_event(sample_features)
        for k, v in result.items():
            assert isinstance(v, (int, float)), f"Score {k}={v} is not numeric"


# ---------------------------------------------------------------------------
# Alert Logger Tests
# ---------------------------------------------------------------------------

class TestFraudAlertLogger:
    """Tests for JSONL alert logging."""

    def test_alert_logged_to_file(self, tmp_path) -> None:
        try:
            from src.streaming.fraud_scorer import FraudAlertLogger
        except ImportError:
            pytest.skip("Cannot import FraudAlertLogger")

        log_path = str(tmp_path / "test_alerts.jsonl")
        logger = FraudAlertLogger(log_path=log_path)
        event = {
            "caller_id": "+212612345678",
            "timestamp": datetime.now().isoformat(),
        }
        scores = {"final_fraud_score": 0.95, "is_fraud": True}
        logger.log_alert(event, scores)

        assert os.path.exists(log_path)
        with open(log_path) as f:
            line = f.readline()
        parsed = json.loads(line)
        # Either event or caller_id should be present
        content = json.dumps(parsed)
        assert "212612345678" in content

    def test_multiple_alerts_append(self, tmp_path) -> None:
        try:
            from src.streaming.fraud_scorer import FraudAlertLogger
        except ImportError:
            pytest.skip("Cannot import FraudAlertLogger")

        log_path = str(tmp_path / "multi_alerts.jsonl")
        logger = FraudAlertLogger(log_path=log_path)
        for i in range(3):
            event = {"caller_id": f"+21261234567{i}"}
            scores = {"final_fraud_score": 0.9}
            logger.log_alert(event, scores)

        with open(log_path) as f:
            lines = f.readlines()
        assert len(lines) == 3
