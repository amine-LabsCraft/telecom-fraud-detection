"""
ETL Pipeline for Telecom Fraud Detection System.

Loads raw CDR and transaction CSVs, enforces schemas, cleans data,
standardizes phone numbers, enriches with temporal features,
and saves processed outputs to data/processed/.

Usage:
    python src/etl/etl_pipeline.py
"""

import os
import re
import sys
import time
import logging
from datetime import timezone
from typing import Tuple

import numpy as np
import pandas as pd

# ── Logging Setup ──────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger(__name__)

# ── Constants ─────────────────────────────────────────────────────────────────

RAW_DIR = "data/raw"
PROCESSED_DIR = "data/processed"

CDR_SCHEMA: dict = {
    "event_id": "string",
    "timestamp": "datetime64[ns]",
    "caller_id": "string",
    "receiver_id": "string",
    "call_duration_sec": "int32",
    "call_type": "category",
    "cell_tower_id": "string",
    "latitude": "float32",
    "longitude": "float32",
    "country_code": "string",
    "roaming_flag": "bool",
    "fraud_flag": "int8",
    "fraud_type": "category",
}

TXN_SCHEMA: dict = {
    "transaction_id": "string",
    "user_id": "string",
    "amount_mad": "float32",
    "timestamp": "datetime64[ns]",
    "merchant_id": "string",
    "location_lat": "float32",
    "location_lon": "float32",
    "transaction_type": "category",
    "channel": "category",
    "counterparty_id": "string",
    "fraud_flag": "int8",
    "fraud_type": "category",
}

# Moroccan E.164 pattern: +212 followed by 9 digits
MA_E164_PATTERN = re.compile(r"^\+212[5-7]\d{8}$")
MA_LOCAL_PATTERN = re.compile(r"^0([5-7]\d{8})$")
INTL_PATTERN = re.compile(r"^\+\d{7,15}$")


# ── Phone Number Normalization ────────────────────────────────────────────────

def normalize_phone_number(phone: str) -> str:
    """
    Normalize a phone number to E.164 format for Moroccan numbers.

    Handles:
    - Already E.164 Moroccan (+212XXXXXXXXX) -> unchanged
    - Local format (06XXXXXXXX or 07XXXXXXXX) -> +212XXXXXXXXX
    - International non-MA numbers -> kept as-is (IRSF destinations)
    - Invalid -> returned as-is with warning

    Args:
        phone: Raw phone number string

    Returns:
        Normalized phone number in E.164 format
    """
    if not phone or not isinstance(phone, str):
        return phone

    phone = phone.strip().replace(" ", "").replace("-", "")

    # Already E.164 Moroccan
    if MA_E164_PATTERN.match(phone):
        return phone

    # Local format: 06XXXXXXXX or 07XXXXXXXX
    local_match = MA_LOCAL_PATTERN.match(phone)
    if local_match:
        return f"+212{local_match.group(1)}"

    # Already E.164 international (IRSF destinations, foreign numbers)
    if INTL_PATTERN.match(phone):
        return phone

    # Return as-is for unrecognized formats
    return phone


def normalize_phone_series(series: pd.Series) -> pd.Series:
    """
    Vectorized phone number normalization for a pandas Series.

    Args:
        series: Series of raw phone number strings

    Returns:
        Series with normalized phone numbers
    """
    return series.apply(normalize_phone_number)


# ── Temporal Feature Enrichment ───────────────────────────────────────────────

def add_temporal_features(df: pd.DataFrame, timestamp_col: str = "timestamp") -> pd.DataFrame:
    """
    Add temporal features derived from timestamp column.

    Features added:
        hour_of_day: 0-23
        day_of_week: 0 (Monday) - 6 (Sunday)
        is_weekend: bool (Saturday=5, Sunday=6)
        is_night: bool (22:00 - 05:59 Moroccan time = UTC+1)
        month: 1-12
        week_of_year: 1-53

    Args:
        df: DataFrame with a timestamp column
        timestamp_col: Name of the timestamp column

    Returns:
        DataFrame with added temporal feature columns
    """
    ts = df[timestamp_col]

    # Moroccan Standard Time = UTC+1 (no DST)
    ts_morocco = ts + pd.Timedelta(hours=1)

    df["hour_of_day"] = ts_morocco.dt.hour.astype("int8")
    df["day_of_week"] = ts_morocco.dt.dayofweek.astype("int8")  # 0=Mon, 6=Sun
    df["is_weekend"] = (df["day_of_week"] >= 5).astype("bool")
    df["is_night"] = ((df["hour_of_day"] >= 22) | (df["hour_of_day"] <= 5)).astype("bool")
    df["month"] = ts_morocco.dt.month.astype("int8")
    df["week_of_year"] = ts_morocco.dt.isocalendar().week.astype("int8")

    return df


# ── Schema Enforcement ────────────────────────────────────────────────────────

def enforce_cdr_schema(df: pd.DataFrame) -> Tuple[pd.DataFrame, dict]:
    """
    Enforce CDR schema with type casting and null handling.

    Args:
        df: Raw CDR DataFrame

    Returns:
        Tuple of (cleaned DataFrame, audit stats dict)
    """
    audit: dict = {}
    n_raw = len(df)

    # Deduplicate on event_id
    n_before_dedup = len(df)
    df = df.drop_duplicates(subset=["event_id"])
    audit["dedup_removed"] = n_before_dedup - len(df)

    # Handle nulls
    null_counts_before = df.isnull().sum()
    audit["null_rates_before"] = (null_counts_before / n_raw * 100).to_dict()

    # Drop rows with missing critical fields
    critical_cols = ["event_id", "timestamp", "caller_id", "receiver_id", "call_type"]
    n_before_critical = len(df)
    df = df.dropna(subset=critical_cols)
    audit["critical_null_dropped"] = n_before_critical - len(df)

    # Fill non-critical nulls
    df["roaming_flag"] = df["roaming_flag"].fillna(False)
    df["country_code"] = df["country_code"].fillna("MA")
    df["fraud_type"] = df["fraud_type"].fillna("none")
    df["call_duration_sec"] = df["call_duration_sec"].fillna(0)
    df["fraud_flag"] = df["fraud_flag"].fillna(0)

    # Parse timestamp
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=False)

    # Normalize phone numbers
    df["caller_id"] = normalize_phone_series(df["caller_id"])
    df["receiver_id"] = normalize_phone_series(df["receiver_id"])

    # Clip call duration to valid range
    df["call_duration_sec"] = df["call_duration_sec"].clip(lower=0, upper=86400).astype("int32")

    # Latitude/longitude bounds check (Morocco + neighbors)
    df["latitude"] = df["latitude"].clip(-90, 90).astype("float32")
    df["longitude"] = df["longitude"].clip(-180, 180).astype("float32")

    # Type enforcement
    df["fraud_flag"] = df["fraud_flag"].astype("int8")
    df["call_type"] = df["call_type"].astype("category")
    df["fraud_type"] = df["fraud_type"].astype("category")
    df["roaming_flag"] = df["roaming_flag"].astype("bool")

    null_counts_after = df.isnull().sum()
    audit["null_rates_after"] = (null_counts_after / len(df) * 100).to_dict()
    audit["rows_in"] = n_raw
    audit["rows_out"] = len(df)

    return df, audit


def enforce_txn_schema(df: pd.DataFrame) -> Tuple[pd.DataFrame, dict]:
    """
    Enforce transaction schema with type casting and null handling.

    Args:
        df: Raw transaction DataFrame

    Returns:
        Tuple of (cleaned DataFrame, audit stats dict)
    """
    audit: dict = {}
    n_raw = len(df)

    # Deduplicate
    n_before_dedup = len(df)
    df = df.drop_duplicates(subset=["transaction_id"])
    audit["dedup_removed"] = n_before_dedup - len(df)

    # Null handling
    null_counts_before = df.isnull().sum()
    audit["null_rates_before"] = (null_counts_before / n_raw * 100).to_dict()

    critical_cols = ["transaction_id", "timestamp", "user_id", "amount_mad"]
    n_before_critical = len(df)
    df = df.dropna(subset=critical_cols)
    audit["critical_null_dropped"] = n_before_critical - len(df)

    df["counterparty_id"] = df["counterparty_id"].fillna("UNKNOWN")
    df["merchant_id"] = df["merchant_id"].fillna("UNKNOWN")
    df["fraud_type"] = df["fraud_type"].fillna("none")
    df["fraud_flag"] = df["fraud_flag"].fillna(0)
    df["channel"] = df["channel"].fillna("unknown")
    df["transaction_type"] = df["transaction_type"].fillna("unknown")

    # Parse timestamp
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=False)

    # Normalize phone numbers
    df["user_id"] = normalize_phone_series(df["user_id"])
    df["counterparty_id"] = normalize_phone_series(df["counterparty_id"])

    # Amount validation
    df["amount_mad"] = df["amount_mad"].clip(lower=0.01).astype("float32")

    # Coordinate bounds
    df["location_lat"] = df["location_lat"].clip(-90, 90).astype("float32")
    df["location_lon"] = df["location_lon"].clip(-180, 180).astype("float32")

    # Type enforcement
    df["fraud_flag"] = df["fraud_flag"].astype("int8")
    df["transaction_type"] = df["transaction_type"].astype("category")
    df["channel"] = df["channel"].astype("category")
    df["fraud_type"] = df["fraud_type"].astype("category")

    null_counts_after = df.isnull().sum()
    audit["null_rates_after"] = (null_counts_after / len(df) * 100).to_dict()
    audit["rows_in"] = n_raw
    audit["rows_out"] = len(df)

    return df, audit


# ── ETL Pipeline ──────────────────────────────────────────────────────────────

def run_etl_pipeline() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Run the complete ETL pipeline for CDR and transaction data.

    Steps:
        1. Load raw CSVs with type hints
        2. Enforce schemas (dedup, null handling, type casting)
        3. Normalize phone numbers to E.164
        4. Add temporal features
        5. Save to data/processed/

    Returns:
        Tuple of (processed CDR DataFrame, processed transaction DataFrame)
    """
    t0 = time.time()
    os.makedirs(PROCESSED_DIR, exist_ok=True)

    # ── Load Raw Data ──────────────────────────────────────────
    logger.info("Loading raw CDR data...")
    t_load = time.time()
    df_cdr_raw = pd.read_csv(
        os.path.join(RAW_DIR, "cdr.csv"),
        dtype={
            "event_id": str,
            "caller_id": str,
            "receiver_id": str,
            "call_duration_sec": "float32",  # float to handle NaN before int cast
            "call_type": str,
            "cell_tower_id": str,
            "latitude": "float32",
            "longitude": "float32",
            "country_code": str,
            "roaming_flag": str,
            "fraud_flag": "float32",
            "fraud_type": str,
        },
        low_memory=False,
    )
    logger.info(f"  CDR raw shape: {df_cdr_raw.shape} (loaded in {time.time()-t_load:.2f}s)")

    logger.info("Loading raw transaction data...")
    t_load = time.time()
    df_txn_raw = pd.read_csv(
        os.path.join(RAW_DIR, "transactions.csv"),
        dtype={
            "transaction_id": str,
            "user_id": str,
            "amount_mad": "float32",
            "merchant_id": str,
            "location_lat": "float32",
            "location_lon": "float32",
            "transaction_type": str,
            "channel": str,
            "counterparty_id": str,
            "fraud_flag": "float32",
            "fraud_type": str,
        },
        low_memory=False,
    )
    logger.info(f"  TXN raw shape: {df_txn_raw.shape} (loaded in {time.time()-t_load:.2f}s)")

    # ── Schema Enforcement ────────────────────────────────────
    logger.info("Enforcing CDR schema...")
    df_cdr, cdr_audit = enforce_cdr_schema(df_cdr_raw)
    logger.info(
        f"  CDR: {cdr_audit['rows_in']:,} in -> {cdr_audit['rows_out']:,} out | "
        f"dedup={cdr_audit['dedup_removed']} | null_drop={cdr_audit['critical_null_dropped']}"
    )

    logger.info("Enforcing transaction schema...")
    df_txn, txn_audit = enforce_txn_schema(df_txn_raw)
    logger.info(
        f"  TXN: {txn_audit['rows_in']:,} in -> {txn_audit['rows_out']:,} out | "
        f"dedup={txn_audit['dedup_removed']} | null_drop={txn_audit['critical_null_dropped']}"
    )

    # ── Temporal Feature Enrichment ───────────────────────────
    logger.info("Adding temporal features to CDR...")
    df_cdr = add_temporal_features(df_cdr, "timestamp")

    logger.info("Adding temporal features to transactions...")
    df_txn = add_temporal_features(df_txn, "timestamp")

    # ── Save Processed Data ───────────────────────────────────
    cdr_out = os.path.join(PROCESSED_DIR, "cdr_processed.parquet")
    txn_out = os.path.join(PROCESSED_DIR, "transactions_processed.parquet")

    logger.info(f"Saving CDR to {cdr_out}...")
    df_cdr.to_parquet(cdr_out, index=False, engine="pyarrow")

    logger.info(f"Saving transactions to {txn_out}...")
    df_txn.to_parquet(txn_out, index=False, engine="pyarrow")

    elapsed = time.time() - t0
    return df_cdr, df_txn, cdr_audit, txn_audit, elapsed


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    """Main entry point for the ETL pipeline."""
    print("=" * 60)
    print("  ETL Pipeline — Telecom Fraud Detection")
    print("=" * 60)

    df_cdr, df_txn, cdr_audit, txn_audit, elapsed = run_etl_pipeline()

    print("\n" + "=" * 60)
    print("  ETL VERIFICATION REPORT")
    print("=" * 60)

    print(f"\n[CDR] Row counts:")
    print(f"  Before: {cdr_audit['rows_in']:>10,}")
    print(f"  After:  {cdr_audit['rows_out']:>10,} ({(cdr_audit['rows_out']/cdr_audit['rows_in']*100):.2f}% retained)")
    print(f"  Duplicates removed:   {cdr_audit['dedup_removed']}")
    print(f"  Critical null drops:  {cdr_audit['critical_null_dropped']}")

    print(f"\n[CDR] Null rates after cleaning (top non-zero):")
    for col, rate in cdr_audit["null_rates_after"].items():
        if rate > 0:
            print(f"  {col:30s}: {rate:.4f}%")
    if all(v == 0.0 for v in cdr_audit["null_rates_after"].values()):
        print("  All columns: 0.0000% nulls")

    print(f"\n[CDR] Temporal feature sample:")
    sample_cols = ["timestamp", "hour_of_day", "day_of_week", "is_weekend", "is_night"]
    print(df_cdr[sample_cols].head(3).to_string(index=False))

    print(f"\n[TXN] Row counts:")
    print(f"  Before: {txn_audit['rows_in']:>10,}")
    print(f"  After:  {txn_audit['rows_out']:>10,} ({(txn_audit['rows_out']/txn_audit['rows_in']*100):.2f}% retained)")
    print(f"  Duplicates removed:   {txn_audit['dedup_removed']}")
    print(f"  Critical null drops:  {txn_audit['critical_null_dropped']}")

    print(f"\n[TXN] Null rates after cleaning (top non-zero):")
    for col, rate in txn_audit["null_rates_after"].items():
        if rate > 0:
            print(f"  {col:30s}: {rate:.4f}%")
    if all(v == 0.0 for v in txn_audit["null_rates_after"].values()):
        print("  All columns: 0.0000% nulls")

    print(f"\n[OUTPUT] Files saved to data/processed/:")
    for fname in ["cdr_processed.parquet", "transactions_processed.parquet"]:
        fpath = os.path.join("data/processed", fname)
        size_kb = os.path.getsize(fpath) / 1024
        print(f"  {fname}: {size_kb:.0f} KB")

    print(f"\n  Total ETL processing time: {elapsed:.2f}s")
    print("\nOK STEP 3 complete: ETL pipeline executed, data saved to data/processed/")


if __name__ == "__main__":
    main()
