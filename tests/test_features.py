"""
Tests for feature engineering module.

Verifies:
- Haversine distance calculation correctness
- Velocity feature windows (5min, 1h, 24h)
- Geographic features (speed, entropy)
- Behavioral features (ratios)
- Feature normalization (StandardScaler)
"""

import sys
import os
import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.features.feature_engineering import (
    haversine_vectorized,
    compute_velocity_features,
    compute_geo_features,
    compute_behavioral_features,
    normalize_features,
    FEATURE_COLS_CDR,
)


# ---------------------------------------------------------------------------
# Shared test CDR fixture
# ---------------------------------------------------------------------------

def make_cdr(
    n: int = 10,
    caller: str = "+212612345678",
    call_type: str = "voice",
    tower: str = "TOWER_001",
    lat: float = 33.5731,
    lon: float = -7.5898,
    base_time: datetime = None,
) -> pd.DataFrame:
    """Build a minimal CDR DataFrame for testing feature functions."""
    if base_time is None:
        base_time = datetime(2024, 1, 15, 10, 0, 0)
    timestamps = [base_time + timedelta(minutes=i * 5) for i in range(n)]
    receivers = [f"+2127{i:08d}" for i in range(n)]
    return pd.DataFrame({
        "event_id": [f"CDR-{i:08d}" for i in range(n)],
        "caller_id": [caller] * n,
        "receiver_id": receivers,
        "timestamp": pd.to_datetime(timestamps),
        "call_duration_sec": [60] * n,
        "call_type": [call_type] * n,
        "cell_tower_id": [tower] * n,
        "latitude": [lat] * n,
        "longitude": [lon] * n,
        "country_code": ["MA"] * n,
        "roaming_flag": [False] * n,
        "fraud_flag": [0] * n,
        "fraud_type": ["none"] * n,
    })


# ---------------------------------------------------------------------------
# Haversine Tests
# ---------------------------------------------------------------------------

class TestHaversineVectorized:
    """Tests for vectorized haversine distance computation."""

    def test_same_point_zero_distance(self) -> None:
        lat1 = np.array([33.59])
        lon1 = np.array([-7.62])
        dist = haversine_vectorized(lat1, lon1, lat1, lon1)
        assert dist[0] < 0.001, f"Expected ~0, got {dist[0]}"

    def test_casablanca_to_rabat(self) -> None:
        """Casablanca to Rabat is approximately 87 km."""
        lat1 = np.array([33.5731])
        lon1 = np.array([-7.5898])
        lat2 = np.array([34.0209])
        lon2 = np.array([-6.8416])
        dist = haversine_vectorized(lat1, lon1, lat2, lon2)
        assert 80 <= dist[0] <= 95, f"Expected ~87 km, got {dist[0]:.1f} km"

    def test_casablanca_to_marrakech(self) -> None:
        """Casablanca to Marrakech is approximately 200-245 km by great circle."""
        lat1 = np.array([33.5731])
        lon1 = np.array([-7.5898])
        lat2 = np.array([31.6295])
        lon2 = np.array([-7.9811])
        dist = haversine_vectorized(lat1, lon1, lat2, lon2)
        assert 200 <= dist[0] <= 255, f"Expected 200-255 km, got {dist[0]:.1f} km"

    def test_symmetric(self) -> None:
        lat1 = np.array([33.59])
        lon1 = np.array([-7.62])
        lat2 = np.array([34.02])
        lon2 = np.array([-6.84])
        d12 = haversine_vectorized(lat1, lon1, lat2, lon2)
        d21 = haversine_vectorized(lat2, lon2, lat1, lon1)
        assert abs(d12[0] - d21[0]) < 0.001

    def test_vectorized_multiple_points(self) -> None:
        lat1 = np.array([33.59, 34.02])
        lon1 = np.array([-7.62, -6.84])
        lat2 = np.array([34.02, 33.59])
        lon2 = np.array([-6.84, -7.62])
        dist = haversine_vectorized(lat1, lon1, lat2, lon2)
        assert len(dist) == 2

    def test_returns_numpy_array(self) -> None:
        lat1 = np.array([33.59])
        lon1 = np.array([-7.62])
        dist = haversine_vectorized(lat1, lon1, lat1, lon1)
        assert isinstance(dist, np.ndarray)

    def test_non_negative(self) -> None:
        rng = np.random.default_rng(42)
        lat1 = rng.uniform(27, 36, 100)
        lon1 = rng.uniform(-14, -1, 100)
        lat2 = rng.uniform(27, 36, 100)
        lon2 = rng.uniform(-14, -1, 100)
        dist = haversine_vectorized(lat1, lon1, lat2, lon2)
        assert (dist >= 0).all()


# ---------------------------------------------------------------------------
# Velocity Feature Tests
# ---------------------------------------------------------------------------

class TestComputeVelocityFeatures:
    """Tests for velocity (rolling window count) features."""

    @pytest.fixture(scope="class")
    def sample_cdr(self) -> pd.DataFrame:
        return make_cdr(n=10, call_type="voice")

    def test_adds_calls_last_5min(self, sample_cdr: pd.DataFrame) -> None:
        result = compute_velocity_features(sample_cdr)
        assert "calls_last_5min" in result.columns

    def test_adds_calls_last_hour(self, sample_cdr: pd.DataFrame) -> None:
        result = compute_velocity_features(sample_cdr)
        assert "calls_last_hour" in result.columns

    def test_adds_calls_last_24h(self, sample_cdr: pd.DataFrame) -> None:
        result = compute_velocity_features(sample_cdr)
        assert "calls_last_24h" in result.columns

    def test_counts_non_negative(self, sample_cdr: pd.DataFrame) -> None:
        result = compute_velocity_features(sample_cdr)
        assert (result["calls_last_5min"] >= 0).all()
        assert (result["calls_last_hour"] >= 0).all()
        assert (result["calls_last_24h"] >= 0).all()

    def test_preserves_row_count(self, sample_cdr: pd.DataFrame) -> None:
        result = compute_velocity_features(sample_cdr)
        assert len(result) == len(sample_cdr)

    def test_24h_gte_1h(self, sample_cdr: pd.DataFrame) -> None:
        result = compute_velocity_features(sample_cdr)
        assert (result["calls_last_24h"] >= result["calls_last_hour"]).all()


# ---------------------------------------------------------------------------
# Geographic Feature Tests
# ---------------------------------------------------------------------------

class TestComputeGeoFeatures:
    """Tests for geographic feature computation."""

    @pytest.fixture(scope="class")
    def two_tower_cdr(self) -> pd.DataFrame:
        """Caller visits 2 towers 30 minutes apart."""
        return pd.DataFrame({
            "event_id": ["CDR-00000001", "CDR-00000002"],
            "caller_id": ["+212612345678", "+212612345678"],
            "receiver_id": ["+212712345678", "+212712345679"],
            "timestamp": pd.to_datetime([
                "2024-01-15 10:00:00",
                "2024-01-15 10:30:00",
            ]),
            "call_duration_sec": [60, 60],
            "call_type": ["voice", "voice"],
            "cell_tower_id": ["TOWER_CASA", "TOWER_RABAT"],
            "latitude": [33.5731, 34.0209],
            "longitude": [-7.5898, -6.8416],
            "country_code": ["MA", "MA"],
            "roaming_flag": [False, False],
            "fraud_flag": [0, 0],
            "fraud_type": ["none", "none"],
        })

    def test_adds_geo_movement_speed(self, two_tower_cdr: pd.DataFrame) -> None:
        result = compute_geo_features(two_tower_cdr)
        assert "geo_movement_speed_kmh" in result.columns

    def test_adds_cell_tower_entropy(self, two_tower_cdr: pd.DataFrame) -> None:
        result = compute_geo_features(two_tower_cdr)
        assert "cell_tower_entropy" in result.columns

    def test_speed_non_negative(self, two_tower_cdr: pd.DataFrame) -> None:
        result = compute_geo_features(two_tower_cdr)
        assert (result["geo_movement_speed_kmh"] >= 0).all()

    def test_entropy_non_negative(self, two_tower_cdr: pd.DataFrame) -> None:
        result = compute_geo_features(two_tower_cdr)
        # Allow tiny floating-point negatives (< -1e-6 indicates a real bug)
        assert (result["cell_tower_entropy"] >= -1e-6).all()

    def test_preserves_rows(self, two_tower_cdr: pd.DataFrame) -> None:
        result = compute_geo_features(two_tower_cdr)
        assert len(result) == len(two_tower_cdr)

    def test_two_towers_nonzero_entropy(self, two_tower_cdr: pd.DataFrame) -> None:
        """Caller at 2 different towers should have non-zero entropy."""
        result = compute_geo_features(two_tower_cdr)
        entropy_col = "cell_tower_entropy"
        if entropy_col in result.columns:
            max_entropy = result[entropy_col].max()
            assert max_entropy > 0, "Expected non-zero entropy for 2 towers"


# ---------------------------------------------------------------------------
# Behavioral Feature Tests
# ---------------------------------------------------------------------------

class TestComputeBehavioralFeatures:
    """Tests for behavioral ratio features."""

    @pytest.fixture(scope="class")
    def mixed_cdr(self) -> pd.DataFrame:
        """CDR with mix of voice, SMS, and international calls (includes is_night)."""
        caller = "+212612345678"
        base = datetime(2024, 1, 15, 10, 0, 0)
        return pd.DataFrame({
            "event_id": [f"CDR-{i:08d}" for i in range(6)],
            "caller_id": [caller] * 6,
            "receiver_id": [f"+2127{i:08d}" for i in range(6)],
            "timestamp": pd.to_datetime([base + timedelta(minutes=i * 10) for i in range(6)]),
            "call_duration_sec": [30, 60, 0, 45, 0, 0],
            "call_type": ["voice", "voice", "sms", "voice", "sms", "sms"],
            "cell_tower_id": ["T1"] * 6,
            "latitude": [33.59] * 6,
            "longitude": [-7.62] * 6,
            "country_code": ["MA", "MA", "MA", "FR", "MA", "MA"],  # one international
            "roaming_flag": [False] * 6,
            "fraud_flag": [0] * 6,
            "fraud_type": ["none"] * 6,
            # is_night is added by ETL add_temporal_features; include it here for unit test
            "is_night": [False, False, False, False, False, False],
            "hour_of_day": [10, 10, 10, 10, 10, 10],
            # velocity features (added by compute_velocity_features)
            "unique_contacts_1h": [3, 3, 3, 3, 3, 3],
            "unique_contacts_24h": [10, 10, 10, 10, 10, 10],
            "avg_call_duration_sec": [45.0, 45.0, 45.0, 45.0, 45.0, 45.0],
        })

    def test_adds_sms_to_voice_ratio(self, mixed_cdr: pd.DataFrame) -> None:
        result = compute_behavioral_features(mixed_cdr)
        assert "sms_to_voice_ratio" in result.columns

    def test_sms_ratio_non_negative(self, mixed_cdr: pd.DataFrame) -> None:
        result = compute_behavioral_features(mixed_cdr)
        assert (result["sms_to_voice_ratio"] >= 0).all()

    def test_adds_international_call_ratio(self, mixed_cdr: pd.DataFrame) -> None:
        result = compute_behavioral_features(mixed_cdr)
        assert "international_call_ratio" in result.columns

    def test_adds_night_activity_ratio(self, mixed_cdr: pd.DataFrame) -> None:
        result = compute_behavioral_features(mixed_cdr)
        assert "night_activity_ratio" in result.columns

    def test_international_ratio_bounds(self, mixed_cdr: pd.DataFrame) -> None:
        result = compute_behavioral_features(mixed_cdr)
        assert result["international_call_ratio"].between(0, 1).all()

    def test_preserves_row_count(self, mixed_cdr: pd.DataFrame) -> None:
        result = compute_behavioral_features(mixed_cdr)
        assert len(result) == len(mixed_cdr)


# ---------------------------------------------------------------------------
# Normalization Tests
# ---------------------------------------------------------------------------

class TestNormalizeFeatures:
    """Tests for StandardScaler-based feature normalization."""

    @pytest.fixture(scope="class")
    def feature_df(self) -> pd.DataFrame:
        rng = np.random.default_rng(42)
        n = 100
        return pd.DataFrame({
            "calls_last_5min": rng.integers(0, 20, n).astype(float),
            "calls_last_hour": rng.integers(0, 50, n).astype(float),
            "calls_last_24h": rng.integers(0, 200, n).astype(float),
            "geo_movement_speed_kmh": rng.uniform(0, 200, n),
            "sms_to_voice_ratio": rng.uniform(0, 5, n),
            "fraud_flag": rng.integers(0, 2, n),
            "caller_id": [f"+2126{i:08d}" for i in range(n)],
        })

    @pytest.fixture(scope="class")
    def feature_cols(self, feature_df: pd.DataFrame) -> list:
        return ["calls_last_5min", "calls_last_hour", "calls_last_24h",
                "geo_movement_speed_kmh", "sms_to_voice_ratio"]

    def test_returns_tuple(self, feature_df, feature_cols) -> None:
        result = normalize_features(feature_df, feature_cols)
        assert isinstance(result, tuple) and len(result) == 2

    def test_first_is_dataframe(self, feature_df, feature_cols) -> None:
        df_out, _ = normalize_features(feature_df, feature_cols)
        assert isinstance(df_out, pd.DataFrame)

    def test_scaled_cols_added(self, feature_df, feature_cols) -> None:
        df_out, _ = normalize_features(feature_df, feature_cols)
        for col in feature_cols:
            assert f"{col}_scaled" in df_out.columns, f"Missing: {col}_scaled"

    def test_scaler_returned(self, feature_df, feature_cols) -> None:
        from sklearn.preprocessing import StandardScaler
        _, scaler = normalize_features(feature_df, feature_cols)
        assert isinstance(scaler, StandardScaler)

    def test_scaled_mean_near_zero(self, feature_df, feature_cols) -> None:
        df_out, _ = normalize_features(feature_df, feature_cols)
        for col in feature_cols:
            scaled = df_out[f"{col}_scaled"]
            assert abs(scaled.mean()) < 0.1, f"{col}_scaled mean={scaled.mean():.3f}"

    def test_scaled_std_near_one(self, feature_df, feature_cols) -> None:
        df_out, _ = normalize_features(feature_df, feature_cols)
        for col in feature_cols:
            scaled = df_out[f"{col}_scaled"]
            assert 0.8 <= scaled.std() <= 1.2, f"{col}_scaled std={scaled.std():.3f}"

    def test_non_feature_cols_preserved(self, feature_df, feature_cols) -> None:
        df_out, _ = normalize_features(feature_df, feature_cols)
        assert "fraud_flag" in df_out.columns
        assert "caller_id" in df_out.columns

    def test_feature_cols_cdr_constant_defined(self) -> None:
        """FEATURE_COLS_CDR should be a non-empty list."""
        assert isinstance(FEATURE_COLS_CDR, list)
        assert len(FEATURE_COLS_CDR) > 0
