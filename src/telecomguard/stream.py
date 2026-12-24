"""Kafka producer and scoring worker."""

from __future__ import annotations

import json
import logging
import time
from collections import Counter

import pandas as pd
from confluent_kafka import Consumer, KafkaError, KafkaException, Producer
from confluent_kafka.admin import AdminClient, NewTopic
from pydantic import ValidationError

from telecomguard.config import TOPIC_ALERTS, TOPIC_EVENTS, Settings
from telecomguard.schemas import CallEvent
from telecomguard.scoring import NORMAL, FraudScorer

logger = logging.getLogger(__name__)
BATCH_SIZE = 200


def create_topics(settings: Settings) -> None:
    """Create the topics if they do not exist."""
    admin = AdminClient({"bootstrap.servers": settings.kafka_servers})
    topics = [NewTopic(name, 3, 1) for name in (TOPIC_EVENTS, TOPIC_ALERTS)]
    for name, future in admin.create_topics(topics).items():
        try:
            future.result(timeout=30)
            logger.info("Topic %s created", name)
        except KafkaException as error:
            if error.args[0].code() != KafkaError.TOPIC_ALREADY_EXISTS:
                raise


def _producer(settings: Settings) -> Producer:
    return Producer(
        {"bootstrap.servers": settings.kafka_servers, "enable.idempotence": True, "linger.ms": 10}
    )


class _Outbox:
    """Producer wrapper that remembers delivery failures."""

    def __init__(self, settings: Settings):
        self._producer, self._failures = _producer(settings), 0

    def _delivered(self, error: KafkaError | None, _message: object) -> None:
        self._failures += error is not None

    def send(self, topic: str, key: str, value: str) -> None:
        while True:
            try:
                self._producer.produce(topic, value, key, on_delivery=self._delivered)
                break
            except BufferError:  # local queue full: let it drain
                self._producer.poll(0.1)
        self._producer.poll(0)

    def flush(self) -> None:
        """Wait for every delivery and fail loudly if one was lost."""
        pending = self._producer.flush(30)
        if pending or self._failures:
            raise RuntimeError(f"{pending} messages pending, {self._failures} not delivered")


def produce(settings: Settings, events: pd.DataFrame, rate: float = 0) -> int:
    """Publish call records in time order; ``rate`` limits events per second (0 = no limit)."""
    outbox = _Outbox(settings)
    started = time.monotonic()
    fields = list(CallEvent.model_fields)
    for i, record in enumerate(events[fields].to_dict("records"), start=1):
        record["timestamp"] = record["timestamp"].isoformat()
        outbox.send(TOPIC_EVENTS, record["caller_id"], json.dumps(record))
        if rate > 0:
            time.sleep(max(0.0, started + i / rate - time.monotonic()))
    outbox.flush()
    return len(events)


def score_messages(scorer: FraudScorer, payloads: list[bytes]) -> tuple[list[dict], Counter]:
    """Validate and score raw messages; return the alerts and the decision counts."""
    events, counts = [], Counter()
    for payload in payloads:
        try:
            events.append(CallEvent.model_validate_json(payload).record())
        except ValidationError as error:
            counts["INVALID"] += 1
            logger.warning("Message ignored: %s invalid field(s)", error.error_count())
    if not events:
        return [], counts
    # Partitions are read in turn, so a batch can mix times: restore the order.
    events.sort(key=lambda event: event["epoch"])
    results, _ = scorer.score_calls(events)
    counts.update(result["decision"] for result in results)
    alerts = [
        {
            **result,
            "caller_id": event["caller_id"],
            "receiver_id": event["receiver_id"],
            "timestamp": event["timestamp"].isoformat(),
        }
        for event, result in zip(events, results)
        if result["decision"] != NORMAL
    ]
    return alerts, counts


def run_worker(
    settings: Settings, scorer: FraudScorer, idle_timeout: float | None = None
) -> Counter:
    """Consume events and publish alerts until interrupted, or idle for too long.

    Offsets are committed only after the alerts are delivered: a crash can
    repeat an alert, never lose one.
    """
    consumer = Consumer(
        {
            "bootstrap.servers": settings.kafka_servers,
            "group.id": settings.consumer_group,
            "auto.offset.reset": "earliest",
            "enable.auto.commit": False,
        }
    )
    outbox, totals = _Outbox(settings), Counter()
    consumer.subscribe([TOPIC_EVENTS])
    last_event = time.monotonic()
    try:
        while idle_timeout is None or time.monotonic() - last_event < idle_timeout:
            messages = consumer.consume(BATCH_SIZE, timeout=0.5)
            for message in messages:
                if message.error():
                    raise KafkaException(message.error())
            if not messages:
                continue
            last_event = time.monotonic()
            alerts, counts = score_messages(scorer, [m.value() or b"" for m in messages])
            for alert in alerts:
                outbox.send(TOPIC_ALERTS, alert["caller_id"], json.dumps(alert))
            outbox.flush()
            consumer.commit(asynchronous=False)
            totals.update(counts)
    except KeyboardInterrupt:
        logger.info("Stopping")
    finally:
        consumer.close()
    return totals
