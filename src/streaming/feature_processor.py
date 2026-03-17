"""
Real-time Feature Processor for CDR stream.

Subscribes to: telecom.cdr.raw
Maintains sliding window state (last 60 min per caller_id) with TTL
Computes real-time velocity + geo features
Publishes to: telecom.cdr.features

Usage:
    python src/streaming/feature_processor.py [--simulate]
"""

import os
import sys
import json
import time
import logging
import argparse
import threading
from collections import defaultdict
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

import numpy as np

# Optional confluent-kafka
try:
    from confluent_kafka import Consumer, Producer, KafkaError
    KAFKA_AVAILABLE = True
except ImportError:
    KAFKA_AVAILABLE = False

# -- Logging -------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

# -- Constants -----------------------------------------------------------------

KAFKA_BOOTSTRAP = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
TOPIC_CDR_RAW = "telecom.cdr.raw"
TOPIC_CDR_FEATURES = "telecom.cdr.features"
WINDOW_MINUTES = 60
TTL_SECONDS = WINDOW_MINUTES * 60


# -- Sliding Window State Manager ----------------------------------------------

class SlidingWindowState:
    """
    In-memory sliding window state for per-caller CDR event history.

    Maintains the last WINDOW_MINUTES minutes of events per caller_id.
    Automatically evicts stale events based on TTL.

    This simulates stateful stream processing (equivalent to Flink/Kafka Streams
    windowed aggregation) for production use.

    Args:
        window_minutes: Size of the rolling window in minutes
        ttl_seconds: Time-to-live for cached states (cleanup trigger)
    """

    def __init__(self, window_minutes: int = WINDOW_MINUTES, ttl_seconds: int = TTL_SECONDS) -> None:
        self.window_sec = window_minutes * 60
        self.ttl_seconds = ttl_seconds
        # caller_id -> list of events within window
        self._state: Dict[str, List[dict]] = defaultdict(list)
        self._last_event_time: Dict[str, float] = {}
        self._lock = threading.Lock()

    def add_event(self, caller_id: str, event: dict) -> None:
        """
        Add a CDR event to the caller's sliding window.

        Args:
            caller_id: Phone number identifier
            event: CDR event dict with timestamp field
        """
        event_time = time.time()
        with self._lock:
            self._state[caller_id].append({
                "event": event,
                "wall_time": event_time,
            })
            self._last_event_time[caller_id] = event_time
            # Evict events outside window
            cutoff = event_time - self.window_sec
            self._state[caller_id] = [
                e for e in self._state[caller_id]
                if e["wall_time"] >= cutoff
            ]

    def get_window(self, caller_id: str) -> List[dict]:
        """
        Get all events for a caller within the current window.

        Args:
            caller_id: Phone number identifier

        Returns:
            List of CDR event dicts within the sliding window
        """
        with self._lock:
            events = self._state.get(caller_id, [])
            cutoff = time.time() - self.window_sec
            return [e["event"] for e in events if e["wall_time"] >= cutoff]

    def cleanup_stale(self) -> int:
        """
        Remove caller states that haven't been updated beyond TTL.

        Returns:
            Number of states cleaned up
        """
        now = time.time()
        stale_keys = [
            k for k, t in self._last_event_time.items()
            if now - t > self.ttl_seconds
        ]
        with self._lock:
            for k in stale_keys:
                del self._state[k]
                del self._last_event_time[k]
        return len(stale_keys)

    @property
    def active_callers(self) -> int:
        """Number of callers with active state."""
        return len(self._state)


# -- Feature Computation -------------------------------------------------------

def compute_realtime_features(
    caller_id: str,
    current_event: dict,
    window_events: List[dict],
) -> dict:
    """
    Compute real-time fraud features from sliding window events.

    Computes velocity and geographic features for the current event
    based on the caller's history within the sliding window.

    Args:
        caller_id: Phone number identifier
        current_event: The new CDR event being processed
        window_events: All events for this caller in the window

    Returns:
        Feature dict enriched with computed features
    """
    n_events = len(window_events) + 1  # include current

    # Velocity features
    n_sms = sum(1 for e in window_events if e.get("call_type") == "sms")
    n_voice = sum(1 for e in window_events if e.get("call_type") == "voice")
    n_calls = n_events

    # SMS count in last 5 minutes (approx: last min(n, 5) events if rate ~1/min)
    recent_5min = min(5, len(window_events))
    recent_sms_5min = sum(
        1 for e in window_events[-recent_5min:]
        if e.get("call_type") == "sms"
    )

    # Unique contacts in window
    unique_receivers = len(set(
        e.get("receiver_id", "") for e in window_events
    ))

    # Geographic features
    lats = [e.get("latitude", 0) for e in window_events if e.get("latitude")]
    lons = [e.get("longitude", 0) for e in window_events if e.get("longitude")]

    curr_lat = float(current_event.get("latitude", 0) or 0)
    curr_lon = float(current_event.get("longitude", 0) or 0)

    geo_speed_kmh = 0.0
    if lats and lons:
        prev_lat = float(lats[-1])
        prev_lon = float(lons[-1])
        # Simple distance estimation
        lat_diff = abs(curr_lat - prev_lat) * 111.0  # ~111 km/degree
        lon_diff = abs(curr_lon - prev_lon) * 111.0 * np.cos(np.radians(curr_lat))
        dist_km = np.sqrt(lat_diff ** 2 + lon_diff ** 2)
        # Assume ~1 min between events
        geo_speed_kmh = min(dist_km * 60.0, 1000.0)

    # Country change detection
    countries = [e.get("country_code", "MA") for e in window_events]
    country_change = (
        1 if countries and countries[-1] != current_event.get("country_code", "MA") else 0
    )

    # Behavioral ratios
    international_ratio = sum(
        1 for e in window_events if e.get("country_code", "MA") != "MA"
    ) / max(n_events, 1)

    # SMS-to-voice ratio
    sms_to_voice_ratio = n_sms / max(n_voice, 1)

    return {
        **current_event,
        # Velocity (Group A)
        "feature_calls_last_hour": n_calls,
        "feature_sms_last_5min": recent_sms_5min,
        "feature_sms_last_hour": n_sms,
        "feature_unique_contacts_1h": unique_receivers,
        # Geographic (Group B)
        "feature_geo_movement_speed_kmh": round(geo_speed_kmh, 2),
        "feature_country_change_flag": country_change,
        # Behavioral (Group C)
        "feature_international_call_ratio": round(international_ratio, 4),
        "feature_sms_to_voice_ratio": round(sms_to_voice_ratio, 4),
        # Window metadata
        "window_size": n_events,
        "feature_computed_at": datetime.utcnow().isoformat() + "Z",
    }


# -- Feature Processor Class ---------------------------------------------------

class FeatureProcessor:
    """
    Real-time feature processor subscribing to CDR Kafka topic.

    Maintains per-caller sliding window state and computes features
    for each incoming event before publishing enriched records.

    Args:
        bootstrap_servers: Kafka bootstrap servers
        simulate: If True, process a sample without Kafka
    """

    def __init__(
        self,
        bootstrap_servers: str = KAFKA_BOOTSTRAP,
        simulate: bool = False,
    ) -> None:
        self.bootstrap_servers = bootstrap_servers
        self.simulate = simulate or not KAFKA_AVAILABLE
        self.state = SlidingWindowState()
        self._consumer: Optional[object] = None
        self._producer: Optional[object] = None

        if not self.simulate:
            self._init_kafka()

    def _init_kafka(self) -> None:
        """Initialize Kafka consumer and producer."""
        consumer_config = {
            "bootstrap.servers": self.bootstrap_servers,
            "group.id": "feature-processor-v1",
            "auto.offset.reset": "latest",
            "enable.auto.commit": True,
            "auto.commit.interval.ms": 1000,
        }
        producer_config = {
            "bootstrap.servers": self.bootstrap_servers,
            "compression.type": "lz4",
            "linger.ms": 5,
        }
        self._consumer = Consumer(consumer_config)
        self._consumer.subscribe([TOPIC_CDR_RAW])
        self._producer = Producer(producer_config)
        logger.info(f"Feature processor connected to Kafka: {self.bootstrap_servers}")

    def process_event(self, raw_event: dict) -> dict:
        """
        Process a single CDR event: update state and compute features.

        Args:
            raw_event: Raw CDR event dict

        Returns:
            Enriched event dict with computed features
        """
        caller_id = raw_event.get("caller_id", "unknown")
        window = self.state.get_window(caller_id)
        features = compute_realtime_features(caller_id, raw_event, window)
        self.state.add_event(caller_id, raw_event)
        return features

    def simulate_processing(self, n_events: int = 100) -> dict:
        """
        Simulate processing without Kafka broker.

        Args:
            n_events: Number of events to simulate

        Returns:
            Performance stats dict
        """
        import pandas as pd
        df = pd.read_csv("data/raw/cdr.csv", nrows=n_events)
        events = df.to_dict("records")

        latencies = []
        processed = 0

        for event in events:
            t0 = time.time()
            enriched = self.process_event(event)
            latency_ms = (time.time() - t0) * 1000
            latencies.append(latency_ms)
            processed += 1

        # Cleanup stale state
        cleaned = self.state.cleanup_stale()

        return {
            "processed": processed,
            "active_callers": self.state.active_callers,
            "cleaned_states": cleaned,
            "avg_latency_ms": round(np.mean(latencies), 3),
            "p99_latency_ms": round(np.percentile(latencies, 99), 3),
        }


# -- Main ----------------------------------------------------------------------

def main() -> None:
    """Main entry point for feature processor."""
    parser = argparse.ArgumentParser(description="CDR Feature Processor")
    parser.add_argument("--simulate", action="store_true")
    parser.add_argument("--n-events", type=int, default=500)
    args = parser.parse_args()

    print("=" * 60)
    print("  Real-Time Feature Processor")
    print("=" * 60)

    processor = FeatureProcessor(simulate=True)
    stats = processor.simulate_processing(n_events=args.n_events)

    print(f"\n[Processing Stats]")
    print(f"  Events processed:    {stats['processed']:,}")
    print(f"  Active caller states: {stats['active_callers']}")
    print(f"  Stale states cleaned: {stats['cleaned_states']}")
    print(f"  Avg latency:         {stats['avg_latency_ms']:.3f} ms")
    print(f"  P99 latency:         {stats['p99_latency_ms']:.3f} ms")
    print(f"\nOK Feature processor simulation complete")


if __name__ == "__main__":
    main()
