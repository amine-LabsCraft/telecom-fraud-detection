"""
Tests for data generation module.

Verifies that the synthetic dataset generator produces:
- Correct record counts
- Valid Moroccan phone numbers (+212XXXXXXXXX format)
- Expected fraud typology distribution
- Valid geographic coordinates
- Proper column schemas
"""

import sys
import os
import pytest
import pandas as pd
import numpy as np
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.data_generation.generate_dataset import (
    generate_msisdn,
    generate_legitimate_cdrs,
    inject_irsf_fraud,
    inject_sms_spam_fraud,
    inject_fraud_ring_cdrs,
    MOROCCAN_TOWERS,
    MA_PREFIXES,
)


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def rng() -> np.random.Generator:
    return np.random.default_rng(seed=42)


@pytest.fixture(scope="module")
def msisdns(rng) -> list:
    return generate_msisdn(rng, n=200)


@pytest.fixture(scope="module")
def base_cdrs(rng, msisdns) -> pd.DataFrame:
    return generate_legitimate_cdrs(
        rng=rng,
        n=300,
        user_pool=msisdns,
        towers=MOROCCAN_TOWERS,
        start_dt=datetime(2024, 1, 1),
        end_dt=datetime(2024, 1, 31),
    )


# ---------------------------------------------------------------------------
# Phone Number Tests
# ---------------------------------------------------------------------------

class TestGenerateMsisdn:
    """Tests for Moroccan MSISDN generation."""

    def test_returns_list(self, rng) -> None:
        result = generate_msisdn(rng, n=10)
        assert isinstance(result, list)

    def test_correct_count(self, rng) -> None:
        result = generate_msisdn(rng, n=50)
        assert len(result) == 50

    def test_all_strings(self, rng) -> None:
        result = generate_msisdn(rng, n=20)
        assert all(isinstance(m, str) for m in result)

    def test_starts_with_e164_prefix(self, rng) -> None:
        result = generate_msisdn(rng, n=50)
        assert all(m.startswith("+212") for m in result), (
            f"Some MSISDNs don't start with +212: {[m for m in result if not m.startswith('+212')][:5]}"
        )

    def test_correct_length(self, rng) -> None:
        result = generate_msisdn(rng, n=50)
        for m in result:
            assert len(m) == 13, f"Expected 13 chars, got {len(m)}: {m}"

    def test_valid_moroccan_prefixes(self) -> None:
        """MA_PREFIXES should all be valid Moroccan mobile prefixes."""
        for p in MA_PREFIXES:
            assert p.startswith("06") or p.startswith("07"), (
                f"Invalid prefix: {p}"
            )


# ---------------------------------------------------------------------------
# Cell Tower Tests
# ---------------------------------------------------------------------------

class TestCellTowers:
    """Tests for Moroccan cell tower data."""

    def test_tower_count(self) -> None:
        assert len(MOROCCAN_TOWERS) >= 20

    def test_tower_structure(self) -> None:
        required_keys = {"tower_id", "lat", "lon", "city"}
        for tower in MOROCCAN_TOWERS:
            assert required_keys.issubset(tower.keys()), (
                f"Missing keys in tower: {tower}"
            )

    def test_morocco_lat_range(self) -> None:
        """Morocco latitude roughly 27.6N to 35.9N."""
        for tower in MOROCCAN_TOWERS:
            assert 27.0 <= tower["lat"] <= 36.5, (
                f"Lat out of Morocco range: {tower}"
            )

    def test_morocco_lon_range(self) -> None:
        """Morocco longitude roughly -13.2W to -1.0W."""
        for tower in MOROCCAN_TOWERS:
            assert -14.0 <= tower["lon"] <= 0.0, (
                f"Lon out of Morocco range: {tower}"
            )

    def test_tower_data_complete(self) -> None:
        for tower in MOROCCAN_TOWERS:
            assert tower.get("tower_id")
            assert tower.get("city")


# ---------------------------------------------------------------------------
# CDR Generation Tests
# ---------------------------------------------------------------------------

class TestLegitimateCDRs:
    """Tests for legitimate CDR generation."""

    def test_returns_dataframe(self, base_cdrs) -> None:
        assert isinstance(base_cdrs, pd.DataFrame)

    def test_record_count(self, base_cdrs) -> None:
        assert len(base_cdrs) == 300

    def test_required_columns(self, base_cdrs) -> None:
        required = {"caller_id", "receiver_id", "timestamp", "call_duration_sec",
                    "cell_tower_id", "latitude", "longitude", "fraud_flag",
                    "fraud_type", "call_type"}
        assert required.issubset(set(base_cdrs.columns)), (
            f"Missing columns: {required - set(base_cdrs.columns)}"
        )

    def test_no_self_calls(self, base_cdrs) -> None:
        assert (base_cdrs["caller_id"] == base_cdrs["receiver_id"]).sum() == 0

    def test_fraud_flag_zero(self, base_cdrs) -> None:
        assert base_cdrs["fraud_flag"].sum() == 0

    def test_call_duration_non_negative(self, base_cdrs) -> None:
        assert (base_cdrs["call_duration_sec"] >= 0).all()

    def test_timestamps_type(self, base_cdrs) -> None:
        assert pd.api.types.is_datetime64_any_dtype(base_cdrs["timestamp"])

    def test_valid_coordinates(self, base_cdrs) -> None:
        assert base_cdrs["latitude"].between(27.0, 36.5).all()
        assert base_cdrs["longitude"].between(-14.0, 0.0).all()

    def test_country_code_column(self, base_cdrs) -> None:
        assert "country_code" in base_cdrs.columns


# ---------------------------------------------------------------------------
# Fraud Injection Tests
# ---------------------------------------------------------------------------

class TestIRSFFraud:
    """Tests for IRSF fraud injection (standalone generation)."""

    @pytest.fixture(scope="class")
    def irsf_df(self, rng, msisdns) -> pd.DataFrame:
        return inject_irsf_fraud(
            rng=rng,
            n=50,
            user_pool=msisdns,
            towers=MOROCCAN_TOWERS,
            start_dt=datetime(2024, 1, 1),
            end_dt=datetime(2024, 1, 31),
        )

    def test_returns_dataframe(self, irsf_df) -> None:
        assert isinstance(irsf_df, pd.DataFrame)

    def test_has_rows(self, irsf_df) -> None:
        assert len(irsf_df) > 0

    def test_fraud_flag_set(self, irsf_df) -> None:
        assert (irsf_df["fraud_flag"] == 1).all(), "All IRSF rows should be fraud_flag=1"

    def test_fraud_type_irsf(self, irsf_df) -> None:
        assert irsf_df["fraud_type"].str.upper().str.contains("IRSF").all()


class TestSMSSpamFraud:
    """Tests for SMS spam fraud injection (standalone generation)."""

    @pytest.fixture(scope="class")
    def spam_df(self, rng, msisdns) -> pd.DataFrame:
        return inject_sms_spam_fraud(
            rng=rng,
            n=50,
            user_pool=msisdns,
            towers=MOROCCAN_TOWERS,
            start_dt=datetime(2024, 1, 1),
            end_dt=datetime(2024, 1, 31),
        )

    def test_returns_dataframe(self, spam_df) -> None:
        assert isinstance(spam_df, pd.DataFrame)

    def test_has_rows(self, spam_df) -> None:
        assert len(spam_df) > 0

    def test_all_fraud(self, spam_df) -> None:
        assert (spam_df["fraud_flag"] == 1).all()

    def test_call_type_sms(self, spam_df) -> None:
        assert (spam_df["call_type"] == "sms").all()


class TestFraudRing:
    """Tests for fraud ring injection (standalone generation)."""

    @pytest.fixture(scope="class")
    def ring_result(self, rng) -> tuple:
        return inject_fraud_ring_cdrs(
            rng=rng,
            n=60,
            towers=MOROCCAN_TOWERS,
            start_dt=datetime(2024, 1, 1),
            end_dt=datetime(2024, 1, 31),
        )

    def test_returns_tuple(self, ring_result) -> None:
        assert isinstance(ring_result, tuple) and len(ring_result) == 2

    def test_first_element_dataframe(self, ring_result) -> None:
        df, members = ring_result
        assert isinstance(df, pd.DataFrame)

    def test_second_element_members_list(self, ring_result) -> None:
        df, members = ring_result
        assert isinstance(members, list) and len(members) > 0

    def test_ring_fraud_flag_set(self, ring_result) -> None:
        df, _ = ring_result
        assert (df["fraud_flag"] == 1).all()

    def test_ring_members_collocated(self, ring_result) -> None:
        """Ring members should share cell towers."""
        df, _ = ring_result
        if len(df) > 1:
            tower_counts = df["cell_tower_id"].value_counts()
            assert tower_counts.iloc[0] > 1, "Expected repeated tower for ring members"
