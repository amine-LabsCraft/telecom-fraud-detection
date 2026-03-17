"""
Synthetic telecom fraud dataset generator for Moroccan mobile operator context.

Generates statistically realistic CDR events and mobile money transactions
with injected fraud patterns calibrated for Maroc Telecom / Orange Maroc.

Usage:
    python src/data_generation/generate_dataset.py
"""

import os
import sys
import time
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Tuple, List, Dict
import warnings

warnings.filterwarnings("ignore")

# ── Constants ─────────────────────────────────────────────────────────────────

SEED = 42
N_CDR = 100_000
N_TRANSACTIONS = 50_000
OUTPUT_DIR = "data/raw"

# Moroccan cell tower coordinates (real cities)
MOROCCAN_TOWERS: List[Dict] = [
    {"tower_id": "MA-CAS-001", "city": "Casablanca",   "lat": 33.5731,  "lon": -7.5898},
    {"tower_id": "MA-CAS-002", "city": "Casablanca",   "lat": 33.5950,  "lon": -7.6187},
    {"tower_id": "MA-CAS-003", "city": "Casablanca",   "lat": 33.5489,  "lon": -7.6328},
    {"tower_id": "MA-RAB-001", "city": "Rabat",        "lat": 33.9716,  "lon": -6.8498},
    {"tower_id": "MA-RAB-002", "city": "Rabat",        "lat": 34.0209,  "lon": -6.8345},
    {"tower_id": "MA-MAR-001", "city": "Marrakech",    "lat": 31.6295,  "lon": -7.9811},
    {"tower_id": "MA-MAR-002", "city": "Marrakech",    "lat": 31.6540,  "lon": -8.0083},
    {"tower_id": "MA-FES-001", "city": "Fes",          "lat": 34.0181,  "lon": -5.0078},
    {"tower_id": "MA-FES-002", "city": "Fes",          "lat": 34.0433,  "lon": -4.9998},
    {"tower_id": "MA-TAN-001", "city": "Tangier",      "lat": 35.7595,  "lon": -5.8340},
    {"tower_id": "MA-AGD-001", "city": "Agadir",       "lat": 30.4278,  "lon": -9.5981},
    {"tower_id": "MA-MEK-001", "city": "Meknes",       "lat": 33.8935,  "lon": -5.5473},
    {"tower_id": "MA-OUJ-001", "city": "Oujda",        "lat": 34.6814,  "lon": -1.9086},
    {"tower_id": "MA-KEN-001", "city": "Kenitra",      "lat": 34.2610,  "lon": -6.5802},
    {"tower_id": "MA-SAL-001", "city": "Sale",         "lat": 34.0365,  "lon": -6.7985},
    {"tower_id": "MA-TEM-001", "city": "Temara",       "lat": 33.9259,  "lon": -6.9074},
    {"tower_id": "MA-NAD-001", "city": "Nador",        "lat": 35.1681,  "lon": -2.9287},
    {"tower_id": "MA-SET-001", "city": "Settat",       "lat": 33.0012,  "lon": -7.6198},
    {"tower_id": "MA-BEN-001", "city": "Beni Mellal",  "lat": 32.3372,  "lon": -6.3498},
    {"tower_id": "MA-ELJ-001", "city": "El Jadida",    "lat": 33.2316,  "lon": -8.5007},
]

# High-risk IRSF destination countries
IRSF_COUNTRIES = ["GN", "CU", "LV", "SO", "KM", "PG", "SB", "ST"]
IRSF_COUNTRY_PREFIXES = {
    "GN": "+224", "CU": "+53", "LV": "+371",
    "SO": "+252", "KM": "+269", "PG": "+675",
    "SB": "+677", "ST": "+239",
}

# Moroccan mobile prefixes
MA_PREFIXES = ["0600", "0601", "0602", "0603", "0604", "0605",
               "0606", "0607", "0660", "0661", "0662", "0663",
               "0700", "0701", "0702", "0703", "0704", "0705"]


# ── Helper Functions ──────────────────────────────────────────────────────────

def generate_msisdn(rng: np.random.Generator, n: int) -> List[str]:
    """Generate realistic Moroccan MSISDNs in E.164 format."""
    prefixes = rng.choice(MA_PREFIXES, size=n)
    suffixes = rng.integers(100000, 999999, size=n)
    return [f"+212{p[1:]}{s}" for p, s in zip(prefixes, suffixes)]


def generate_irsf_number(rng: np.random.Generator) -> str:
    """Generate a premium international number for IRSF fraud."""
    country = rng.choice(IRSF_COUNTRIES)
    prefix = IRSF_COUNTRY_PREFIXES[country]
    suffix = rng.integers(1000000, 9999999)
    return f"{prefix}{suffix}", country


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Calculate distance in km between two coordinates."""
    R = 6371.0
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2) ** 2
    return R * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))


def generate_timestamps(
    rng: np.random.Generator,
    n: int,
    start: datetime,
    end: datetime,
    night_weighted: bool = False,
) -> List[datetime]:
    """Generate realistic timestamps with day/night activity patterns."""
    total_seconds = int((end - start).total_seconds())
    if night_weighted:
        # Fraud: weighted toward night hours (22:00-04:00 Moroccan time)
        seconds = rng.integers(0, total_seconds, size=n)
        # Apply night weighting
        hours = ((seconds % 86400) // 3600)
        night_mask = (hours >= 22) | (hours <= 4)
        # Resample ~40% to be night-time
        n_night = int(n * 0.4)
        night_secs = rng.integers(0, total_seconds, size=n_night * 10)
        night_hours = ((night_secs % 86400) // 3600)
        valid_night = night_secs[(night_hours >= 22) | (night_hours <= 4)][:n_night]
        seconds[:n_night] = valid_night if len(valid_night) >= n_night else seconds[:n_night]
    else:
        # Legitimate: weighted toward business hours with morning/evening peaks
        seconds = rng.integers(0, total_seconds, size=n)
        hours_arr = ((seconds % 86400) // 3600)
        business_mask = (hours_arr >= 8) & (hours_arr <= 20)
        n_business = int(n * 0.75)
        biz_secs = rng.integers(0, total_seconds, size=n_business * 5)
        biz_hours = ((biz_secs % 86400) // 3600)
        valid_biz = biz_secs[(biz_hours >= 8) & (biz_hours <= 20)][:n_business]
        if len(valid_biz) >= n_business:
            seconds[:n_business] = valid_biz

    timestamps = [start + timedelta(seconds=int(s)) for s in seconds]
    return sorted(timestamps)


# ── CDR Generation ────────────────────────────────────────────────────────────

def generate_legitimate_cdrs(
    rng: np.random.Generator,
    n: int,
    user_pool: List[str],
    towers: List[Dict],
    start_dt: datetime,
    end_dt: datetime,
) -> pd.DataFrame:
    """Generate legitimate CDR events with realistic distributions."""
    n_users = len(user_pool)
    tower_ids = [t["tower_id"] for t in towers]
    tower_lats = {t["tower_id"]: t["lat"] for t in towers}
    tower_lons = {t["tower_id"]: t["lon"] for t in towers}

    caller_indices = rng.integers(0, n_users, size=n)
    receiver_indices = rng.integers(0, n_users, size=n)
    # Avoid self-calls
    same = caller_indices == receiver_indices
    receiver_indices[same] = (receiver_indices[same] + 1) % n_users

    callers = [user_pool[i] for i in caller_indices]
    receivers = [user_pool[i] for i in receiver_indices]

    call_types = rng.choice(["voice", "sms", "data"], size=n, p=[0.45, 0.35, 0.20])
    durations = np.where(
        call_types == "voice",
        rng.exponential(scale=120, size=n).clip(5, 3600),
        np.where(call_types == "sms", rng.integers(0, 2, size=n), rng.integers(30, 3600, size=n)),
    ).astype(int)

    tower_assignments = rng.choice(tower_ids, size=n, p=None)
    lats = np.array([tower_lats[t] + rng.normal(0, 0.005) for t in tower_assignments])
    lons = np.array([tower_lons[t] + rng.normal(0, 0.005) for t in tower_assignments])

    timestamps = generate_timestamps(rng, n, start_dt, end_dt, night_weighted=False)

    return pd.DataFrame({
        "event_id": [f"CDR-{i:08d}" for i in range(n)],
        "timestamp": timestamps,
        "caller_id": callers,
        "receiver_id": receivers,
        "call_duration_sec": durations,
        "call_type": call_types,
        "cell_tower_id": tower_assignments,
        "latitude": lats.round(6),
        "longitude": lons.round(6),
        "country_code": "MA",
        "roaming_flag": False,
        "fraud_flag": 0,
        "fraud_type": "none",
    })


def inject_irsf_fraud(
    rng: np.random.Generator,
    n: int,
    user_pool: List[str],
    towers: List[Dict],
    start_dt: datetime,
    end_dt: datetime,
) -> pd.DataFrame:
    """Inject IRSF (International Revenue Share Fraud) events."""
    # IRSF: 0.8% of total CDR = 800 events
    # SIM farms: groups of 3-8 callers targeting same premium numbers
    n_farms = max(1, n // 8)
    records = []

    for farm_idx in range(n_farms):
        farm_size = rng.integers(3, 9)
        farm_callers = rng.choice(user_pool, size=farm_size, replace=False).tolist()
        irsf_number, country = generate_irsf_number(rng)

        # Burst of calls within a 2-hour window, night-heavy
        burst_start = start_dt + timedelta(
            seconds=int(rng.integers(0, int((end_dt - start_dt).total_seconds() - 7200)))
        )
        # Night time adjustment
        hour = burst_start.hour
        if hour < 22 and hour > 4:
            burst_start = burst_start.replace(hour=23, minute=rng.integers(0, 59))

        calls_per_caller = rng.integers(2, max(3, n // (n_farms * farm_size) + 2))

        for caller in farm_callers:
            for _ in range(calls_per_caller):
                offset_sec = int(rng.integers(0, 7200))
                ts = burst_start + timedelta(seconds=offset_sec)
                if ts > end_dt:
                    ts = end_dt - timedelta(seconds=60)

                # IRSF: long calls, round durations (auto-dialer)
                duration = int(rng.choice([60, 120, 180, 240, 300])) + int(rng.integers(-5, 5))
                tower = rng.choice(towers)

                records.append({
                    "event_id": f"CDR-IRSF-{farm_idx:04d}-{len(records):04d}",
                    "timestamp": ts,
                    "caller_id": caller,
                    "receiver_id": irsf_number,
                    "call_duration_sec": duration,
                    "call_type": "voice",
                    "cell_tower_id": tower["tower_id"],
                    "latitude": round(tower["lat"] + rng.normal(0, 0.003), 6),
                    "longitude": round(tower["lon"] + rng.normal(0, 0.003), 6),
                    "country_code": country,
                    "roaming_flag": False,
                    "fraud_flag": 1,
                    "fraud_type": "irsf",
                })

    df = pd.DataFrame(records)
    # Trim to exactly n
    if len(df) > n:
        df = df.sample(n=n, random_state=SEED)
    return df


def inject_sms_spam_fraud(
    rng: np.random.Generator,
    n: int,
    user_pool: List[str],
    towers: List[Dict],
    start_dt: datetime,
    end_dt: datetime,
) -> pd.DataFrame:
    """Inject SMS phishing campaign events (bulk sender behavior)."""
    records = []
    n_campaigns = max(1, n // 60)

    for camp_idx in range(n_campaigns):
        spammer = rng.choice(user_pool)
        tower = rng.choice(towers)
        campaign_start = start_dt + timedelta(
            seconds=int(rng.integers(0, int((end_dt - start_dt).total_seconds() - 600)))
        )
        # 50-70 SMS in ~8 minutes (machine speed)
        n_sms = int(rng.integers(50, 71))
        receivers_sample = rng.choice(
            [f"+2126{rng.integers(10000000, 99999999)}" for _ in range(n_sms * 2)],
            size=n_sms,
            replace=False,
        )

        for i, receiver in enumerate(receivers_sample[:min(n_sms, n - len(records))]):
            offset_sec = i * rng.integers(1, 4)  # 1-3 second intervals (machine)
            ts = campaign_start + timedelta(seconds=int(offset_sec))
            if ts > end_dt:
                ts = end_dt - timedelta(seconds=10)

            records.append({
                "event_id": f"CDR-SMS-{camp_idx:04d}-{i:04d}",
                "timestamp": ts,
                "caller_id": spammer,
                "receiver_id": receiver,
                "call_duration_sec": 0,
                "call_type": "sms",
                "cell_tower_id": tower["tower_id"],
                "latitude": round(tower["lat"] + rng.normal(0, 0.001), 6),
                "longitude": round(tower["lon"] + rng.normal(0, 0.001), 6),
                "country_code": "MA",
                "roaming_flag": False,
                "fraud_flag": 1,
                "fraud_type": "sms_spam",
            })

    df = pd.DataFrame(records)
    if len(df) > n:
        df = df.sample(n=n, random_state=SEED)
    return df


def inject_sim_swap_fraud(
    rng: np.random.Generator,
    n: int,
    user_pool: List[str],
    towers: List[Dict],
    start_dt: datetime,
    end_dt: datetime,
) -> pd.DataFrame:
    """Inject SIM swap fraud events (sudden behavior change post-swap)."""
    records = []
    n_swaps = max(1, n // 5)

    foreign_towers = [
        {"tower_id": "FR-PAR-001", "lat": 48.8566, "lon": 2.3522},
        {"tower_id": "ES-MAD-001", "lat": 40.4168, "lon": -3.7038},
        {"tower_id": "IT-ROM-001", "lat": 41.9028, "lon": 12.4964},
    ]

    for swap_idx in range(n_swaps):
        victim = rng.choice(user_pool)
        swap_time = start_dt + timedelta(
            seconds=int(rng.integers(3600, int((end_dt - start_dt).total_seconds() - 7200)))
        )

        # Post-swap: new location (foreign or different city), OTP SMS received
        post_tower = rng.choice(foreign_towers)
        n_post_events = int(rng.integers(2, 6))

        for i in range(min(n_post_events, n - len(records))):
            offset = int(rng.integers(0, 3600))
            ts = swap_time + timedelta(seconds=offset)
            if ts > end_dt:
                ts = end_dt - timedelta(seconds=10)

            # Post-swap events: receiving OTP SMS, making money transfers
            call_type = rng.choice(["sms", "voice"], p=[0.7, 0.3])
            is_roaming = post_tower["tower_id"].startswith(("FR", "ES", "IT"))

            records.append({
                "event_id": f"CDR-SWAP-{swap_idx:04d}-{i:04d}",
                "timestamp": ts,
                "caller_id": rng.choice(user_pool),
                "receiver_id": victim,
                "call_duration_sec": int(rng.integers(0, 30)),
                "call_type": call_type,
                "cell_tower_id": post_tower["tower_id"],
                "latitude": round(post_tower["lat"] + rng.normal(0, 0.005), 6),
                "longitude": round(post_tower["lon"] + rng.normal(0, 0.005), 6),
                "country_code": "MA" if not is_roaming else rng.choice(["FR", "ES", "IT"]),
                "roaming_flag": bool(is_roaming),
                "fraud_flag": 1,
                "fraud_type": "sim_swap",
            })

    df = pd.DataFrame(records)
    if len(df) > n:
        df = df.sample(n=n, random_state=SEED)
    return df


def inject_fraud_ring_cdrs(
    rng: np.random.Generator,
    n: int,
    towers: List[Dict],
    start_dt: datetime,
    end_dt: datetime,
) -> Tuple[pd.DataFrame, List[str]]:
    """Inject fraud ring CDR events (tightly connected groups cycling calls)."""
    records = []
    ring_members_all = []

    n_rings = max(1, n // 20)

    for ring_idx in range(n_rings):
        ring_size = int(rng.integers(5, 16))
        ring_members = [
            f"+212{rng.integers(600000000, 699999999)}" for _ in range(ring_size)
        ]
        ring_members_all.extend(ring_members)
        tower = rng.choice(towers)

        # Ring: members call each other in dense pattern, synchronized bursts
        ring_start = start_dt + timedelta(
            seconds=int(rng.integers(0, int((end_dt - start_dt).total_seconds() - 86400)))
        )

        calls_per_pair = int(rng.integers(1, 4))
        for caller in ring_members:
            for receiver in ring_members:
                if caller != receiver:
                    for _ in range(calls_per_pair):
                        if len(records) >= n:
                            break
                        offset = int(rng.integers(0, 86400))
                        ts = ring_start + timedelta(seconds=offset)
                        if ts > end_dt:
                            ts = end_dt - timedelta(seconds=10)

                        records.append({
                            "event_id": f"CDR-RING-{ring_idx:04d}-{len(records):05d}",
                            "timestamp": ts,
                            "caller_id": caller,
                            "receiver_id": receiver,
                            "call_duration_sec": int(rng.integers(5, 120)),
                            "call_type": rng.choice(["voice", "sms"], p=[0.6, 0.4]),
                            "cell_tower_id": tower["tower_id"],
                            "latitude": round(tower["lat"] + rng.normal(0, 0.002), 6),
                            "longitude": round(tower["lon"] + rng.normal(0, 0.002), 6),
                            "country_code": "MA",
                            "roaming_flag": False,
                            "fraud_flag": 1,
                            "fraud_type": "fraud_ring",
                        })

    df = pd.DataFrame(records)
    if len(df) > n:
        df = df.sample(n=n, random_state=SEED)
    return df, list(set(ring_members_all))


def generate_cdr_dataset(
    rng: np.random.Generator,
    n_total: int,
    start_dt: datetime,
    end_dt: datetime,
) -> pd.DataFrame:
    """
    Generate complete CDR dataset with injected fraud patterns.

    Args:
        rng: NumPy random generator (seeded)
        n_total: Total number of CDR events
        start_dt: Start datetime for the dataset
        end_dt: End datetime for the dataset

    Returns:
        DataFrame with all CDR events including fraud labels
    """
    # Calculate fraud counts per type
    n_irsf = int(n_total * 0.008)        # 0.8%
    n_sim_swap = int(n_total * 0.005)    # 0.5%
    n_sms_spam = int(n_total * 0.012)    # 1.2%
    n_fraud_ring = int(n_total * 0.003)  # 0.3%
    n_fraud_total = n_irsf + n_sim_swap + n_sms_spam + n_fraud_ring
    n_legit = n_total - n_fraud_total

    print(f"  Generating {n_legit:,} legitimate CDR events...")
    # Generate user pool
    user_pool = generate_msisdn(rng, 5000)

    df_legit = generate_legitimate_cdrs(rng, n_legit, user_pool, MOROCCAN_TOWERS, start_dt, end_dt)

    print(f"  Injecting IRSF fraud: {n_irsf:,} events...")
    df_irsf = inject_irsf_fraud(rng, n_irsf, user_pool, MOROCCAN_TOWERS, start_dt, end_dt)

    print(f"  Injecting SIM swap fraud: {n_sim_swap:,} events...")
    df_sim_swap = inject_sim_swap_fraud(rng, n_sim_swap, user_pool, MOROCCAN_TOWERS, start_dt, end_dt)

    print(f"  Injecting SMS spam fraud: {n_sms_spam:,} events...")
    df_sms_spam = inject_sms_spam_fraud(rng, n_sms_spam, user_pool, MOROCCAN_TOWERS, start_dt, end_dt)

    print(f"  Injecting fraud ring CDRs: {n_fraud_ring:,} events...")
    df_ring, ring_members = inject_fraud_ring_cdrs(
        rng, n_fraud_ring, MOROCCAN_TOWERS, start_dt, end_dt
    )

    df = pd.concat([df_legit, df_irsf, df_sim_swap, df_sms_spam, df_ring], ignore_index=True)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)

    # Reassign sequential event_ids
    df["event_id"] = [f"CDR-{i:08d}" for i in range(len(df))]

    return df, ring_members


# ── Transaction Generation ────────────────────────────────────────────────────

def generate_legitimate_transactions(
    rng: np.random.Generator,
    n: int,
    user_pool: List[str],
    start_dt: datetime,
    end_dt: datetime,
) -> pd.DataFrame:
    """Generate legitimate mobile money transactions."""
    n_users = len(user_pool)
    sender_indices = rng.integers(0, n_users, size=n)
    receiver_indices = rng.integers(0, n_users, size=n)
    same = sender_indices == receiver_indices
    receiver_indices[same] = (receiver_indices[same] + 1) % n_users

    # Amount distribution: mostly small (50-500 MAD), some medium (500-5000), few large
    amounts = rng.choice(
        [
            rng.uniform(50, 500, size=n),
            rng.uniform(500, 5000, size=n),
            rng.uniform(5000, 20000, size=n),
        ],
        axis=0,
    )
    # Actually pick with probability weights
    which = rng.choice([0, 1, 2], size=n, p=[0.70, 0.25, 0.05])
    amounts_final = np.where(
        which == 0,
        rng.uniform(50, 500, size=n),
        np.where(
            which == 1,
            rng.uniform(500, 5000, size=n),
            rng.uniform(5000, 20000, size=n),
        ),
    ).round(2)

    timestamps = generate_timestamps(rng, n, start_dt, end_dt)

    tx_types = rng.choice(
        ["transfer", "payment", "cash_in", "cash_out", "recharge"],
        size=n,
        p=[0.35, 0.30, 0.15, 0.15, 0.05],
    )
    channels = rng.choice(["app", "ussd", "agent", "pos"], size=n, p=[0.40, 0.35, 0.15, 0.10])

    merchant_ids = [f"MERCH-{rng.integers(1000, 9999)}" for _ in range(n)]

    lats = rng.uniform(27.5, 36.0, size=n)
    lons = rng.uniform(-13.5, -1.0, size=n)

    return pd.DataFrame({
        "transaction_id": [f"TXN-{i:08d}" for i in range(n)],
        "user_id": [user_pool[i] for i in sender_indices],
        "amount_mad": amounts_final,
        "timestamp": timestamps,
        "merchant_id": merchant_ids,
        "location_lat": lats.round(6),
        "location_lon": lons.round(6),
        "transaction_type": tx_types,
        "channel": channels,
        "counterparty_id": [user_pool[i] for i in receiver_indices],
        "fraud_flag": 0,
        "fraud_type": "none",
    })


def inject_mobile_money_fraud(
    rng: np.random.Generator,
    n: int,
    user_pool: List[str],
    start_dt: datetime,
    end_dt: datetime,
) -> pd.DataFrame:
    """Inject mobile money fraud: large transfers + rapid cash-out patterns."""
    records = []
    n_incidents = max(1, n // 3)

    for inc_idx in range(n_incidents):
        victim = rng.choice(user_pool)
        mule = rng.choice(user_pool)
        while mule == victim:
            mule = rng.choice(user_pool)

        incident_time = start_dt + timedelta(
            seconds=int(rng.integers(3600, int((end_dt - start_dt).total_seconds() - 7200)))
        )

        # Large transfer to mule
        amount = round(float(rng.uniform(5001, 15000)), 2)
        lat = float(rng.uniform(30.0, 35.0))
        lon = float(rng.uniform(-8.0, -3.0))

        if len(records) < n:
            records.append({
                "transaction_id": f"TXN-MM-{inc_idx:04d}-T",
                "user_id": victim,
                "amount_mad": amount,
                "timestamp": incident_time,
                "merchant_id": f"MM-AGENT-{rng.integers(100, 999)}",
                "location_lat": round(lat, 6),
                "location_lon": round(lon, 6),
                "transaction_type": "transfer",
                "channel": rng.choice(["app", "ussd"]),
                "counterparty_id": mule,
                "fraud_flag": 1,
                "fraud_type": "mobile_money_fraud",
            })

        # Rapid cash-out within 2 hours
        cashout_time = incident_time + timedelta(minutes=int(rng.integers(15, 119)))
        if len(records) < n:
            records.append({
                "transaction_id": f"TXN-MM-{inc_idx:04d}-C",
                "user_id": mule,
                "amount_mad": round(amount * float(rng.uniform(0.90, 1.0)), 2),
                "timestamp": cashout_time,
                "merchant_id": f"MM-AGENT-{rng.integers(100, 999)}",
                "location_lat": round(lat + float(rng.uniform(-0.5, 0.5)), 6),
                "location_lon": round(lon + float(rng.uniform(-0.5, 0.5)), 6),
                "transaction_type": "cash_out",
                "channel": "agent",
                "counterparty_id": victim,
                "fraud_flag": 1,
                "fraud_type": "mobile_money_fraud",
            })

    df = pd.DataFrame(records)
    if len(df) > n:
        df = df.sample(n=n, random_state=SEED)
    return df


def inject_fraud_ring_transactions(
    rng: np.random.Generator,
    n: int,
    ring_members: List[str],
    start_dt: datetime,
    end_dt: datetime,
) -> pd.DataFrame:
    """Inject fraud ring transaction events (cycling small amounts)."""
    if not ring_members or n == 0:
        return pd.DataFrame()

    records = []
    ring_size = len(ring_members)

    # Cycling: AtoBtoCto...toA with small amounts
    cycle_amount = round(float(rng.uniform(200, 999)), 2)  # Below monitoring threshold
    n_cycles = max(1, n // max(1, ring_size))

    for cycle_idx in range(n_cycles):
        cycle_start = start_dt + timedelta(
            seconds=int(rng.integers(0, int((end_dt - start_dt).total_seconds() - 3600)))
        )
        # Rotate through ring
        for i, sender in enumerate(ring_members):
            receiver = ring_members[(i + 1) % ring_size]
            ts = cycle_start + timedelta(minutes=int(i * rng.integers(1, 10)))
            if ts > end_dt:
                ts = end_dt - timedelta(seconds=30)

            if len(records) >= n:
                break

            records.append({
                "transaction_id": f"TXN-RING-{cycle_idx:04d}-{i:04d}",
                "user_id": sender,
                "amount_mad": round(cycle_amount * float(rng.uniform(0.95, 1.05)), 2),
                "timestamp": ts,
                "merchant_id": f"MM-AGENT-{rng.integers(100, 999)}",
                "location_lat": round(float(rng.uniform(30.0, 35.0)), 6),
                "location_lon": round(float(rng.uniform(-8.0, -3.0)), 6),
                "transaction_type": "transfer",
                "channel": rng.choice(["ussd", "app"]),
                "counterparty_id": receiver,
                "fraud_flag": 1,
                "fraud_type": "fraud_ring",
            })

    df = pd.DataFrame(records)
    if len(df) > n:
        df = df.sample(n=n, random_state=SEED)
    return df


def generate_transaction_dataset(
    rng: np.random.Generator,
    n_total: int,
    user_pool: List[str],
    ring_members: List[str],
    start_dt: datetime,
    end_dt: datetime,
) -> pd.DataFrame:
    """
    Generate complete transaction dataset with fraud patterns.

    Args:
        rng: NumPy random generator
        n_total: Total number of transactions
        user_pool: Pool of legitimate user MSISDNs
        ring_members: List of fraud ring member IDs
        start_dt: Dataset start datetime
        end_dt: Dataset end datetime

    Returns:
        DataFrame with all transactions including fraud labels
    """
    n_mm_fraud = int(n_total * 0.004)    # 0.4% mobile money fraud
    n_ring_txn = int(n_total * 0.003)    # 0.3% fraud ring transactions
    n_fraud_total = n_mm_fraud + n_ring_txn
    n_legit = n_total - n_fraud_total

    print(f"  Generating {n_legit:,} legitimate transactions...")
    df_legit = generate_legitimate_transactions(rng, n_legit, user_pool, start_dt, end_dt)

    print(f"  Injecting mobile money fraud: {n_mm_fraud:,} events...")
    df_mm = inject_mobile_money_fraud(rng, n_mm_fraud, user_pool, start_dt, end_dt)

    print(f"  Injecting fraud ring transactions: {n_ring_txn:,} events...")
    if ring_members:
        df_ring_txn = inject_fraud_ring_transactions(
            rng, n_ring_txn, ring_members, start_dt, end_dt
        )
        df = pd.concat([df_legit, df_mm, df_ring_txn], ignore_index=True)
    else:
        df = pd.concat([df_legit, df_mm], ignore_index=True)

    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)
    df["transaction_id"] = [f"TXN-{i:08d}" for i in range(len(df))]

    return df


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    """Main entry point for dataset generation."""
    t0 = time.time()
    rng = np.random.default_rng(SEED)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    start_dt = datetime(2025, 1, 1, 0, 0, 0)
    end_dt = datetime(2025, 3, 31, 23, 59, 59)

    print("=" * 60)
    print("  Telecom Fraud Synthetic Dataset Generator")
    print(f"  Period: {start_dt.date()} to {end_dt.date()}")
    print(f"  CDR target: {N_CDR:,} | Transaction target: {N_TRANSACTIONS:,}")
    print("=" * 60)

    # ── CDR Generation ────────────────────────────────────────
    print("\n[1/2] Generating CDR dataset...")
    user_pool = generate_msisdn(rng, 5000)
    df_cdr, ring_members = generate_cdr_dataset(rng, N_CDR, start_dt, end_dt)

    cdr_path = os.path.join(OUTPUT_DIR, "cdr.csv")
    df_cdr.to_csv(cdr_path, index=False)
    print(f"  Saved: {cdr_path} ({os.path.getsize(cdr_path)/1e6:.1f} MB)")

    # ── Transaction Generation ────────────────────────────────
    print("\n[2/2] Generating transaction dataset...")
    df_txn = generate_transaction_dataset(
        rng, N_TRANSACTIONS, user_pool, ring_members, start_dt, end_dt
    )

    txn_path = os.path.join(OUTPUT_DIR, "transactions.csv")
    df_txn.to_csv(txn_path, index=False)
    print(f"  Saved: {txn_path} ({os.path.getsize(txn_path)/1e6:.1f} MB)")

    # ── Verification ──────────────────────────────────────────
    elapsed = time.time() - t0
    print("\n" + "=" * 60)
    print("  DATASET VERIFICATION")
    print("=" * 60)

    print(f"\nCDR Dataset: {df_cdr.shape[0]:,} rows × {df_cdr.shape[1]} cols")
    print(f"  Date range: {df_cdr['timestamp'].min()} to {df_cdr['timestamp'].max()}")
    fraud_by_type = df_cdr.groupby("fraud_type")["fraud_flag"].agg(["count", "sum"])
    fraud_by_type["rate_%"] = (fraud_by_type["sum"] / len(df_cdr) * 100).round(3)
    print("\n  CDR Fraud rates by type:")
    for idx, row in fraud_by_type.iterrows():
        print(f"    {idx:20s}: {int(row['sum']):5,} events ({row['rate_%']:.3f}%)")
    print(f"\n  CDR First 3 rows (key columns):")
    print(df_cdr[["event_id", "timestamp", "caller_id", "call_type", "fraud_type"]].head(3).to_string(index=False))

    print(f"\nTransaction Dataset: {df_txn.shape[0]:,} rows × {df_txn.shape[1]} cols")
    txn_fraud = df_txn.groupby("fraud_type")["fraud_flag"].agg(["count", "sum"])
    txn_fraud["rate_%"] = (txn_fraud["sum"] / len(df_txn) * 100).round(3)
    print("\n  Transaction Fraud rates by type:")
    for idx, row in txn_fraud.iterrows():
        print(f"    {idx:25s}: {int(row['sum']):5,} events ({row['rate_%']:.3f}%)")
    print(f"\n  Transaction First 3 rows (key columns):")
    print(df_txn[["transaction_id", "timestamp", "user_id", "amount_mad", "fraud_type"]].head(3).to_string(index=False))

    print(f"\n  Generation time: {elapsed:.1f}s")
    print("\nOK STEP 2 complete: Synthetic datasets saved to data/raw/")


if __name__ == "__main__":
    main()
