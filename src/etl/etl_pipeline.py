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
from typing import Tuple

import numpy as np
import pandas as pd

# -- Logging Setup --------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

# -- Constants -----------------------------------------------------------------

RAW_DIR = "data/raw"
PROCESSED_DIR = "data/processed"

# Moroccan E.164 pattern: +212 followed by 9 digits
MA_E164_PATTERN = re.compile(r"^\+212[5-7]\d{8}$")
MA_LOCAL_PATTERN = re.compile(r"^0([5-7]\d{8})$")
INTL_PATTERN = re.compile(r"^\+\d{7,15}$")


# -- Phone Number Normalization ------------------------------------------------

def normalize_phone_number(phone: str) -> str:
    """
    Normalize a phone number to E.164 format for Moroccan numbers.

    Handles:
    - Already E.164 Moroccan (+212XXXXXXXXX) -> unchanged
    - Local format (06XXXXXXXX or 07XXXXXXXX) -> +212XXXXXXXXX
    - International non-MA numbers -> kept as-is (IRSF destinations)
    - Invalid -> returned as-is

    Args:
        phone: Raw phone number string

    Returns:
        Normalized phone number in E.164 format
    """
    if not phone or not isinstance(phone, str):
        return phone
    phone = phone.strip().replace(" ", "").replace("-", "")
    if MA_E164_PATTERN.match(phone):
        return phone
    local_match = MA_LOCAL_PATTERN.match(phone)
    if local_match:
        return f"+212{local_match.group(1)}"
    if INTL_PATTERN.match(phone):
        return phone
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


# -- Temporal Feature Enrichment -----------------------------------------------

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

    df = df.copy()
    df["hour_of_day"] = ts_morocco.dt.hour.astype("int8")
    df["day_of_week"] = ts_morocco.dt.dayofweek.astype("int8")
    df["is_weekend"] = (df["day_of_week"] >= 5).astype("bool")
    df["is_night"] = ((df["hour_of_day"] >= 22) | (df["hour_of_day"] <= 5)).astype("bool")
    df["month"] = ts_morocco.dt.month.astype("int8")
    df["week_of_year"] = ts_morocco.dt.isocalendar().week.astype("int8")
    return df


# -- Schema Enforcement --------------------------------------------------------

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

    # Null audit before
    null_counts_before = df.isnull().sum()
    audit["null_rates_before"] = (null_counts_before / n_raw * 100).to_dict()

    # Drop rows with missing critical fields
    critical_cols = ["event_id", "timestamp", "caller_id", "receiver_id", "call_type"]
    n_before_critical = len(df)
    df = df.dropna(subset=critical_cols)
    audit["critical_null_dropped"] = n_before_critical - len(df)

    # Fill non-critical nulls
    df = df.copy()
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

    # Clip/cast
    df["call_duration_sec"] = df["call_duration_sec"].clip(lower=0, upper=86400).astype("int32")
    df["latitude"] = df["latitude"].clip(-90, 90).astype("float32")
    df["longitude"] = df["longitude"].clip(-180, 180).astype("float32")
    df["fraud_flag"] = df["fraud_flag"].astype("int8")
    df["call_type"] = df["call_type"].astype("category")
    df["fraud_type"] = df["fraud_type"].astype("category")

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

    n_before_dedup = len(df)
    df = df.drop_duplicates(subset=["transaction_id"])
    audit["dedup_removed"] = n_before_dedup - len(df)

    null_counts_before = df.isnull().sum()
    audit["null_rates_before"] = (null_counts_before / n_raw * 100).to_dict()

    critical_cols = ["transaction_id", "timestamp", "user_id", "amount_mad"]
    n_before_critical = len(df)
    df = df.dropna(subset=critical_cols)
    audit["critical_null_dropped"] = n_before_critical - len(df)

    df = df.copy()
    df["counterparty_id"] = df["counterparty_id"].fillna("UNKNOWN")
    df["merchant_id"] = df["merchant_id"].fillna("UNKNOWN")
    df["fraud_type"] = df["fraud_type"].fillna("none")
    df["fraud_flag"] = df["fraud_flag"].fillna(0)
    df["channel"] = df["channel"].fillna("unknown")
    df["transaction_type"] = df["transaction_type"].fillna("unknown")

    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=False)
    df["user_id"] = normalize_phone_series(df["user_id"])
    df["counterparty_id"] = normalize_phone_series(df["counterparty_id"])

    df["amount_mad"] = df["amount_mad"].clip(lower=0.01).astype("float32")
    df["location_lat"] = df["location_lat"].clip(-90, 90).astype("float32")
    df["location_lon"] = df["location_lon"].clip(-180, 180).astype("float32")
    df["fraud_flag"] = df["fraud_flag"].astype("int8")
    df["transaction_type"] = df["transaction_type"].astype("category")
    df["channel"] = df["channel"].astype("category")
    df["fraud_type"] = df["fraud_type"].astype("category")

    null_counts_after = df.isnull().sum()
    audit["null_rates_after"] = (null_counts_after / len(df) * 100).to_dict()
    audit["rows_in"] = n_raw
    audit["rows_out"] = len(df)
    return df, audit


# -- ETL Pipeline --------------------------------------------------------------

def run_etl_pipeline() -> Tuple[pd.DataFrame, pd.DataFrame, dict, dict, float]:
    """
    Run the complete ETL pipeline for CDR and transaction data.

    Returns:
        Tuple of (cdr_df, txn_df, cdr_audit, txn_audit, elapsed_seconds)
    """
    t0 = time.time()
    os.makedirs(PROCESSED_DIR, exist_ok=True)

    logger.info("Loading raw CDR data...")
    df_cdr_raw = pd.read_csv(
        os.path.join(RAW_DIR, "cdr.csv"),
        dtype={"call_duration_sec": "float32", "fraud_flag": "float32"},
        low_memory=False,
    )
    logger.info(f"  CDR raw shape: {df_cdr_raw.shape}")

    logger.info("Loading raw transaction data...")
    df_txn_raw = pd.read_csv(
        os.path.join(RAW_DIR, "transactions.csv"),
        dtype={"amount_mad": "float32", "fraud_flag": "float32"},
        low_memory=False,
    )
    logger.info(f"  TXN raw shape: {df_txn_raw.shape}")

    logger.info("Enforcing CDR schema...")
    df_cdr, cdr_audit = enforce_cdr_schema(df_cdr_raw)
    logger.info(
        f"  CDR: {cdr_audit['rows_in']:,} -> {cdr_audit['rows_out']:,} rows | "
        f"dedup={cdr_audit['dedup_removed']} | null_drop={cdr_audit['critical_null_dropped']}"
    )

    logger.info("Enforcing transaction schema...")
    df_txn, txn_audit = enforce_txn_schema(df_txn_raw)
    logger.info(
        f"  TXN: {txn_audit['rows_in']:,} -> {txn_audit['rows_out']:,} rows | "
        f"dedup={txn_audit['dedup_removed']} | null_drop={txn_audit['critical_null_dropped']}"
    )

    logger.info("Adding temporal features to CDR...")
    df_cdr = add_temporal_features(df_cdr, "timestamp")

    logger.info("Adding temporal features to transactions...")
    df_txn = add_temporal_features(df_txn, "timestamp")

    cdr_out = os.path.join(PROCESSED_DIR, "cdr_processed.parquet")
    txn_out = os.path.join(PROCESSED_DIR, "transactions_processed.parquet")

    logger.info(f"Saving to {cdr_out}...")
    df_cdr.to_parquet(cdr_out, index=False, engine="pyarrow")

    logger.info(f"Saving to {txn_out}...")
    df_txn.to_parquet(txn_out, index=False, engine="pyarrow")

    return df_cdr, df_txn, cdr_audit, txn_audit, time.time() - t0


# -- Main ----------------------------------------------------------------------

def main() -> None:
    """Main entry point for the ETL pipeline."""
    print("=" * 60)
    print("  ETL Pipeline -- Telecom Fraud Detection")
    print("=" * 60)

    df_cdr, df_txn, cdr_audit, txn_audit, elapsed = run_etl_pipeline()

    print("\n" + "=" * 60)
    print("  ETL VERIFICATION REPORT")
    print("=" * 60)

    print(f"\n[CDR] Row counts:")
    print(f"  Before: {cdr_audit['rows_in']:>10,}")
    pct = cdr_audit['rows_out'] / cdr_audit['rows_in'] * 100
    print(f"  After:  {cdr_audit['rows_out']:>10,} ({pct:.2f}% retained)")
    print(f"  Duplicates removed:  {cdr_audit['dedup_removed']}")
    print(f"  Critical null drops: {cdr_audit['critical_null_dropped']}")

    print(f"\n[CDR] Null rates after cleaning:")
    any_null = False
    for col, rate in cdr_audit["null_rates_after"].items():
        if rate > 0:
            print(f"  {col:30s}: {rate:.4f}%")
            any_null = True
    if not any_null:
        print("  All columns: 0.0000% nulls")

    print(f"\n[CDR] Temporal features sample:")
    sample_cols = ["timestamp", "hour_of_day", "day_of_week", "is_weekend", "is_night"]
    print(df_cdr[sample_cols].head(3).to_string(index=False))

    print(f"\n[TXN] Row counts:")
    print(f"  Before: {txn_audit['rows_in']:>10,}")
    pct_t = txn_audit['rows_out'] / txn_audit['rows_in'] * 100
    print(f"  After:  {txn_audit['rows_out']:>10,} ({pct_t:.2f}% retained)")
    print(f"  Duplicates removed:  {txn_audit['dedup_removed']}")
    print(f"  Critical null drops: {txn_audit['critical_null_dropped']}")

    print(f"\n[TXN] Null rates after cleaning:")
    any_null_t = False
    for col, rate in txn_audit["null_rates_after"].items():
        if rate > 0:
            print(f"  {col:30s}: {rate:.4f}%")
            any_null_t = True
    if not any_null_t:
        print("  All columns: 0.0000% nulls")

    print(f"\n[OUTPUT] Saved to data/processed/:")
    for fname in ["cdr_processed.parquet", "transactions_processed.parquet"]:
        fpath = os.path.join("data/processed", fname)
        if os.path.exists(fpath):
            size_kb = os.path.getsize(fpath) / 1024
            print(f"  {fname}: {size_kb:.0f} KB")

    print(f"\n  Total ETL time: {elapsed:.2f}s")
    print("\nOK STEP 3 complete: ETL pipeline executed, data saved to data/processed/")


if __name__ == "__main__":
    main()
