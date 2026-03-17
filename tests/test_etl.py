"""
Tests for ETL pipeline module.

Verifies:
- Phone normalization to E.164 +212XXXXXXXXX format
- Schema enforcement for CDR and transaction DataFrames
- Temporal feature extraction
"""

import sys
import os
import pytest
import pandas as pd
import numpy as np
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.etl.etl_pipeline import (
    normalize_phone_number,
    normalize_phone_series,
    add_temporal_features,
    enforce_cdr_schema,
    enforce_txn_schema,
)


# ---------------------------------------------------------------------------
# Phone Normalization Tests
# ---------------------------------------------------------------------------

class TestNormalizePhoneNumber:
    """Tests for E.164 phone normalization."""

    def test_already_e164_unchanged(self) -> None:
        assert normalize_phone_number("+212612345678") == "+212612345678"

    def test_local_format_06(self) -> None:
        result = normalize_phone_number("0612345678")
        assert result == "+212612345678"

    def test_local_format_07(self) -> None:
        result = normalize_phone_number("0712345678")
        assert result == "+212712345678"

    def test_strips_spaces(self) -> None:
        result = normalize_phone_number("  +212612345678  ")
        assert result == "+212612345678"

    def test_strips_dashes(self) -> None:
        result = normalize_phone_number("+212-612-345-678")
        assert result == "+212612345678"

    def test_none_returns_none(self) -> None:
        result = normalize_phone_number(None)
        assert result is None

    def test_non_moroccan_international_preserved(self) -> None:
        """Non-Moroccan E.164 numbers (IRSF destinations) should be kept."""
        number = "+882161234567"  # Pacific Islands
        result = normalize_phone_number(number)
        assert result == number

    def test_invalid_input_does_not_crash(self) -> None:
        """Function should not raise on any string input."""
        result = normalize_phone_number("not_a_phone")
        assert isinstance(result, str)

    def test_05_prefix_normalized(self) -> None:
        """Moroccan 05 prefix (fixed) should also normalize."""
        result = normalize_phone_number("0512345678")
        assert result == "+212512345678"


class TestNormalizePhoneSeries:
    """Tests for bulk phone normalization."""

    def test_basic_series(self) -> None:
        s = pd.Series(["0612345678", "+212712345678"])
        result = normalize_phone_series(s)
        assert result[0] == "+212612345678"
        assert result[1] == "+212712345678"

    def test_handles_nulls_gracefully(self) -> None:
        s = pd.Series(["0612345678", None])
        result = normalize_phone_series(s)
        assert result[0] == "+212612345678"
        # None returns None (returned as-is since not a string)
        assert result[1] is None or pd.isna(result[1])

    def test_returns_series(self) -> None:
        s = pd.Series(["0612345678"])
        result = normalize_phone_series(s)
        assert isinstance(result, pd.Series)


# ---------------------------------------------------------------------------
# Temporal Feature Tests
# ---------------------------------------------------------------------------

class TestAddTemporalFeatures:
    """Tests for temporal feature extraction."""

    @pytest.fixture
    def sample_df(self) -> pd.DataFrame:
        # Create 24 hours spanning both day and night
        timestamps = pd.date_range("2024-01-15 00:00:00", periods=24, freq="h")
        return pd.DataFrame({"timestamp": timestamps, "value": range(24)})

    def test_adds_hour_of_day(self, sample_df: pd.DataFrame) -> None:
        result = add_temporal_features(sample_df)
        assert "hour_of_day" in result.columns
        assert result["hour_of_day"].between(0, 23).all()

    def test_adds_day_of_week(self, sample_df: pd.DataFrame) -> None:
        result = add_temporal_features(sample_df)
        assert "day_of_week" in result.columns
        assert result["day_of_week"].between(0, 6).all()

    def test_adds_is_weekend(self, sample_df: pd.DataFrame) -> None:
        result = add_temporal_features(sample_df)
        assert "is_weekend" in result.columns
        assert result["is_weekend"].isin([True, False, 0, 1]).all()

    def test_adds_is_night(self, sample_df: pd.DataFrame) -> None:
        result = add_temporal_features(sample_df)
        assert "is_night" in result.columns
        # Hours >= 22 or <= 5 are night
        night_mask = (result["hour_of_day"] >= 22) | (result["hour_of_day"] <= 5)
        assert (result.loc[night_mask, "is_night"] == True).all()

    def test_adds_month(self, sample_df: pd.DataFrame) -> None:
        result = add_temporal_features(sample_df)
        assert "month" in result.columns
        assert result["month"].between(1, 12).all()

    def test_preserves_original_columns(self, sample_df: pd.DataFrame) -> None:
        result = add_temporal_features(sample_df)
        assert "timestamp" in result.columns
        assert "value" in result.columns

    def test_does_not_modify_original(self, sample_df: pd.DataFrame) -> None:
        original_cols = set(sample_df.columns)
        add_temporal_features(sample_df)
        assert set(sample_df.columns) == original_cols


# ---------------------------------------------------------------------------
# Schema Enforcement Tests
# ---------------------------------------------------------------------------

class TestEnforceCDRSchema:
    """Tests for CDR schema enforcement."""

    @pytest.fixture
    def minimal_cdr(self) -> pd.DataFrame:
        return pd.DataFrame({
            "event_id": ["CDR-00000001"],
            "caller_id": ["+212612345678"],
            "receiver_id": ["+212712345678"],
            "timestamp": [pd.Timestamp("2024-01-15 10:00:00")],
            "call_duration_sec": [120],
            "call_type": ["VOICE"],
            "cell_tower_id": ["TOWER_001"],
            "latitude": [33.59],
            "longitude": [-7.62],
            "country_code": ["MA"],
            "roaming_flag": [False],
            "fraud_flag": [0],
            "fraud_type": ["NONE"],
        })

    def test_returns_tuple(self, minimal_cdr: pd.DataFrame) -> None:
        result = enforce_cdr_schema(minimal_cdr)
        assert isinstance(result, tuple) and len(result) == 2

    def test_first_element_is_dataframe(self, minimal_cdr: pd.DataFrame) -> None:
        df, audit = enforce_cdr_schema(minimal_cdr)
        assert isinstance(df, pd.DataFrame)

    def test_second_element_is_dict(self, minimal_cdr: pd.DataFrame) -> None:
        df, audit = enforce_cdr_schema(minimal_cdr)
        assert isinstance(audit, dict)

    def test_timestamp_is_datetime(self, minimal_cdr: pd.DataFrame) -> None:
        df, _ = enforce_cdr_schema(minimal_cdr)
        assert pd.api.types.is_datetime64_any_dtype(df["timestamp"])

    def test_fraud_flag_is_int(self, minimal_cdr: pd.DataFrame) -> None:
        df, _ = enforce_cdr_schema(minimal_cdr)
        assert df["fraud_flag"].dtype in [np.int8, np.int16, np.int32, np.int64]

    def test_audit_has_row_counts(self, minimal_cdr: pd.DataFrame) -> None:
        _, audit = enforce_cdr_schema(minimal_cdr)
        assert "rows_in" in audit
        assert "rows_out" in audit

    def test_drops_null_event_ids(self) -> None:
        df = pd.DataFrame({
            "event_id": ["CDR-001", None],
            "caller_id": ["+212612345678", "+212612345678"],
            "receiver_id": ["+212712345678", "+212712345678"],
            "timestamp": [pd.Timestamp("2024-01-15"), pd.Timestamp("2024-01-15")],
            "call_duration_sec": [120, 60],
            "call_type": ["VOICE", "VOICE"],
            "cell_tower_id": ["T1", "T1"],
            "latitude": [33.59, 33.59],
            "longitude": [-7.62, -7.62],
            "country_code": ["MA", "MA"],
            "roaming_flag": [False, False],
            "fraud_flag": [0, 0],
            "fraud_type": ["NONE", "NONE"],
        })
        result_df, _ = enforce_cdr_schema(df)
        assert len(result_df) == 1


class TestEnforceTxnSchema:
    """Tests for transaction schema enforcement."""

    @pytest.fixture
    def minimal_txn(self) -> pd.DataFrame:
        return pd.DataFrame({
            "transaction_id": ["TXN-00000001"],
            "user_id": ["+212612345678"],
            "counterparty_id": ["+212712345678"],
            "timestamp": [pd.Timestamp("2024-01-15 10:00:00")],
            "amount_mad": [500.0],
            "transaction_type": ["TRANSFER"],
            "channel": ["APP"],
            "merchant_id": ["MERCH_001"],
            "location_lat": [33.59],
            "location_lon": [-7.62],
            "fraud_flag": [0],
            "fraud_type": ["NONE"],
        })

    def test_returns_tuple(self, minimal_txn: pd.DataFrame) -> None:
        result = enforce_txn_schema(minimal_txn)
        assert isinstance(result, tuple) and len(result) == 2

    def test_first_element_is_dataframe(self, minimal_txn: pd.DataFrame) -> None:
        df, _ = enforce_txn_schema(minimal_txn)
        assert isinstance(df, pd.DataFrame)

    def test_amount_positive(self, minimal_txn: pd.DataFrame) -> None:
        df, _ = enforce_txn_schema(minimal_txn)
        assert (df["amount_mad"] > 0).all()

    def test_timestamp_is_datetime(self, minimal_txn: pd.DataFrame) -> None:
        df, _ = enforce_txn_schema(minimal_txn)
        assert pd.api.types.is_datetime64_any_dtype(df["timestamp"])

    def test_audit_has_row_counts(self, minimal_txn: pd.DataFrame) -> None:
        _, audit = enforce_txn_schema(minimal_txn)
        assert "rows_in" in audit
        assert "rows_out" in audit
