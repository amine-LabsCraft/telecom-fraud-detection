"""
CDR Kafka Producer for real-time fraud detection pipeline.

Reads data/raw/cdr.csv, publishes to topic: telecom.cdr.raw
Rate: 100 events/second, inject live fraud (10% of stream)
Uses confluent-kafka with JSON serialization.

Falls back to simulation mode (no Kafka required) for testing.

Usage:
    python src/streaming/cdr_producer.py [--simulate]
"""

import os
import sys
import json
import time
import argparse
import logging
import threading
from datetime import datetime
from typing import Optional

import pandas as pd
import numpy as np

# Optional confluent-kafka import
try:
    from confluent_kafka import Producer, KafkaError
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

RAW_DIR = "data/raw"
KAFKA_BOOTSTRAP = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
TOPIC_CDR_RAW = "telecom.cdr.raw"
PRODUCE_RATE = 100  # events per second
FRAUD_INJECT_RATE = 0.10  # 10% of stream will be flagged as fraud


# -- Delivery Callback ---------------------------------------------------------

def delivery_report(err: Optional[Exception], msg: object) -> None:
    """
    Kafka delivery report callback.

    Args:
        err: Error if delivery failed, None on success
        msg: Kafka message object
    """
    if err is not None:
        logger.error(f"Message delivery failed: {err}")
    else:
        logger.debug(f"Message delivered to {msg.topic()} [{msg.partition()}] @ {msg.offset()}")


# -- CDR Record Serialization --------------------------------------------------

def serialize_cdr_record(record: dict) -> bytes:
    """
    Serialize a CDR record to JSON bytes for Kafka.

    Args:
        record: Dict containing CDR event fields

    Returns:
        JSON-encoded bytes
    """
    # Add processing metadata
    record["kafka_ingestion_time"] = datetime.utcnow().isoformat() + "Z"
    record["source"] = "cdr_producer_v1"
    return json.dumps(record, default=str).encode("utf-8")


# -- Producer Class ------------------------------------------------------------

class CDRProducer:
    """
    Kafka producer for CDR events.

    Reads CDR CSV data, enriches with live fraud injection,
    and produces to Kafka topic at controlled rate.

    Args:
        bootstrap_servers: Kafka bootstrap servers
        topic: Kafka topic name
        simulate: If True, run in simulation mode (no Kafka)
    """

    def __init__(
        self,
        bootstrap_servers: str = KAFKA_BOOTSTRAP,
        topic: str = TOPIC_CDR_RAW,
        simulate: bool = False,
    ) -> None:
        self.topic = topic
        self.simulate = simulate or not KAFKA_AVAILABLE
        self.bootstrap_servers = bootstrap_servers
        self.producer: Optional[object] = None
        self._stats = {
            "total_sent": 0,
            "fraud_sent": 0,
            "errors": 0,
            "start_time": None,
        }

        if not self.simulate:
            self._init_kafka()
        else:
            logger.info("Running in SIMULATION mode (no Kafka broker required)")

    def _init_kafka(self) -> None:
        """Initialize Kafka producer with retry logic."""
        if not KAFKA_AVAILABLE:
            logger.warning("confluent-kafka not installed — switching to simulation mode")
            self.simulate = True
            return

        config = {
            "bootstrap.servers": self.bootstrap_servers,
            "acks": "all",
            "retries": 3,
            "retry.backoff.ms": 200,
            "compression.type": "lz4",
            "linger.ms": 10,
            "batch.size": 65536,
            "queue.buffering.max.messages": 100000,
        }
        self.producer = Producer(config)
        logger.info(f"Kafka producer initialized: {self.bootstrap_servers}")

    def _load_cdr_data(self) -> pd.DataFrame:
        """Load and prepare CDR data for streaming."""
        cdr_path = os.path.join(RAW_DIR, "cdr.csv")
        logger.info(f"Loading CDR data from {cdr_path}...")
        df = pd.read_csv(cdr_path, nrows=10000)  # Use first 10k for demo
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        logger.info(f"  Loaded {len(df):,} CDR events")
        return df

    def _inject_live_fraud(self, record: dict, rng: np.random.Generator) -> dict:
        """
        Inject a live fraud pattern into a CDR record (10% rate).

        Args:
            record: CDR record dict
            rng: NumPy random generator

        Returns:
            Modified record with injected fraud
        """
        fraud_type = rng.choice(["irsf", "sms_spam", "sim_swap"])
        record["fraud_flag"] = 1
        record["fraud_type"] = fraud_type
        record["live_injected"] = True

        if fraud_type == "irsf":
            record["country_code"] = rng.choice(["GN", "CU", "LV"])
            record["receiver_id"] = f"+{rng.integers(224, 680)}{rng.integers(1000000, 9999999)}"
            record["call_duration_sec"] = int(rng.choice([60, 120, 180]))

        elif fraud_type == "sms_spam":
            record["call_type"] = "sms"
            record["call_duration_sec"] = 0

        return record

    def produce_stream(self, duration_sec: int = 10, rate: int = PRODUCE_RATE) -> dict:
        """
        Produce CDR stream to Kafka at specified rate.

        Args:
            duration_sec: How many seconds to run the producer
            rate: Events per second to produce

        Returns:
            Stats dict with throughput metrics
        """
        df = self._load_cdr_data()
        rng = np.random.default_rng(42)
        records = df.to_dict("records")
        n_records = len(records)

        self._stats["start_time"] = time.time()
        interval = 1.0 / rate
        idx = 0
        msgs_sent = []
        latencies = []

        logger.info(f"Starting CDR stream: {rate} events/sec for {duration_sec}s")
        end_time = time.time() + duration_sec

        while time.time() < end_time:
            t0 = time.time()
            record = dict(records[idx % n_records])

            # Override timestamp to "now" for real-time feel
            record["timestamp"] = datetime.utcnow().isoformat() + "Z"

            # Inject live fraud at FRAUD_INJECT_RATE
            if rng.random() < FRAUD_INJECT_RATE:
                record = self._inject_live_fraud(record, rng)
                self._stats["fraud_sent"] += 1
            else:
                record["live_injected"] = False

            msg_bytes = serialize_cdr_record(record)

            if not self.simulate:
                try:
                    self.producer.produce(
                        topic=self.topic,
                        key=record.get("caller_id", "").encode("utf-8"),
                        value=msg_bytes,
                        callback=delivery_report,
                    )
                    self.producer.poll(0)
                except Exception as e:
                    logger.error(f"Produce error: {e}")
                    self._stats["errors"] += 1
            else:
                # Simulation: just track the message
                msgs_sent.append(len(msg_bytes))

            latency_ms = (time.time() - t0) * 1000
            latencies.append(latency_ms)

            self._stats["total_sent"] += 1
            idx += 1

            # Rate limiting
            elapsed = time.time() - t0
            sleep_time = interval - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

        if not self.simulate and self.producer:
            self.producer.flush(timeout=10)

        elapsed_total = time.time() - self._stats["start_time"]
        throughput = self._stats["total_sent"] / elapsed_total

        return {
            "total_sent": self._stats["total_sent"],
            "fraud_sent": self._stats["fraud_sent"],
            "errors": self._stats["errors"],
            "throughput_msg_per_sec": round(throughput, 1),
            "avg_latency_ms": round(np.mean(latencies), 2),
            "p99_latency_ms": round(np.percentile(latencies, 99), 2),
            "elapsed_sec": round(elapsed_total, 2),
        }


# -- Main ----------------------------------------------------------------------

def main() -> None:
    """Main entry point for CDR producer."""
    parser = argparse.ArgumentParser(description="CDR Kafka Producer")
    parser.add_argument("--simulate", action="store_true", help="Run without Kafka broker")
    parser.add_argument("--duration", type=int, default=5, help="Duration in seconds")
    parser.add_argument("--rate", type=int, default=100, help="Events per second")
    args = parser.parse_args()

    print("=" * 60)
    print("  CDR Kafka Producer")
    print("=" * 60)

    producer = CDRProducer(simulate=args.simulate or True)  # Default simulate for testing
    stats = producer.produce_stream(duration_sec=args.duration, rate=args.rate)

    print(f"\n[Streaming Stats]")
    print(f"  Total messages sent:   {stats['total_sent']:,}")
    print(f"  Fraud injected:        {stats['fraud_sent']:,} ({stats['fraud_sent']/max(stats['total_sent'],1)*100:.1f}%)")
    print(f"  Errors:                {stats['errors']}")
    print(f"  Throughput:            {stats['throughput_msg_per_sec']} msg/s")
    print(f"  Avg latency:           {stats['avg_latency_ms']:.2f} ms")
    print(f"  P99 latency:           {stats['p99_latency_ms']:.2f} ms")
    print(f"  Duration:              {stats['elapsed_sec']}s")
    print(f"\nOK CDR producer test complete (simulate={args.simulate or True})")


if __name__ == "__main__":
    main()
