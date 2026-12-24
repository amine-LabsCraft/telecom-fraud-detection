"""Paths, runtime settings and shared constants."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

SEED = 42
START_DATE = "2025-01-06"  # a Monday, so that weekly snapshots match calendar weeks
N_WEEKS = 13
TRAIN_WEEKS = range(0, 8)
VALID_WEEKS = range(8, 10)
TEST_WEEKS = range(10, 13)

UTC_OFFSET_HOURS = 1  # Morocco; the temporary Ramadan change is ignored
IRSF_COUNTRIES = frozenset({"GN", "CU", "LV", "SO", "KM", "PG", "SB", "ST"})

TOPIC_EVENTS = "telecom.cdr.raw"
TOPIC_ALERTS = "telecom.fraud.alerts"


def _env_path(name: str, default: str) -> Path:
    return Path(os.getenv(name, default))


@dataclass(frozen=True)
class Settings:
    """Settings read from environment variables when the object is created."""

    data_dir: Path = field(default_factory=lambda: _env_path("DATA_DIR", "data"))
    models_dir: Path = field(default_factory=lambda: _env_path("MODELS_DIR", "models"))
    reports_dir: Path = field(default_factory=lambda: _env_path("REPORTS_DIR", "reports"))
    kafka_servers: str = field(
        default_factory=lambda: os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
    )
    consumer_group: str = field(
        default_factory=lambda: os.getenv("KAFKA_CONSUMER_GROUP", "telecomguard-scorer")
    )

    @property
    def model_path(self) -> Path:
        return self.models_dir / "telecomguard.joblib"
