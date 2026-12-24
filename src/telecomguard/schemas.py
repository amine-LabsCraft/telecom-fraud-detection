"""Input validation shared by the API and the Kafka worker."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Annotated, Literal

from pydantic import BaseModel, BeforeValidator, Field, field_validator

from telecomguard.features import to_epoch

Account = Annotated[str, Field(min_length=3, max_length=32, pattern=r"^\+?[0-9A-Za-z_-]+$")]
MAX_CLOCK_SKEW = timedelta(days=1)


def _lower(value: object) -> object:
    return value.lower() if isinstance(value, str) else value


def _upper(value: object) -> object:
    return value.upper() if isinstance(value, str) else value


class _Timestamped(BaseModel):
    timestamp: datetime = Field(description="ISO 8601; read as UTC when no offset is given")

    @field_validator("timestamp")
    @classmethod
    def _not_in_the_future(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            value = value.replace(tzinfo=UTC)
        if value > datetime.now(UTC) + MAX_CLOCK_SKEW:
            raise ValueError("timestamp is in the future")
        return value

    def record(self) -> dict:
        """Return the event in the form expected by the feature stores."""
        return {**self.model_dump(), "epoch": to_epoch(self.timestamp)}


class CallEvent(_Timestamped):
    """One call detail record."""

    caller_id: Account
    receiver_id: Account
    call_duration_sec: int = Field(default=0, ge=0, le=86_400)
    call_type: Annotated[Literal["voice", "sms", "data"], BeforeValidator(_lower)] = "voice"
    cell_tower_id: str = Field(default="MA-CAS-001", max_length=32)
    country_code: Annotated[
        str, BeforeValidator(_upper), Field(pattern=r"^[A-Z]{2}$", description="Destination")
    ] = "MA"
    latitude: float = Field(default=33.5731, ge=-90, le=90)
    longitude: float = Field(default=-7.5898, ge=-180, le=180)
    roaming_flag: bool = False


class MoneyEvent(_Timestamped):
    """One mobile money transaction."""

    user_id: Account
    counterparty_id: Account
    amount_mad: float = Field(gt=0, le=1_000_000)
    transaction_type: Annotated[
        Literal["transfer", "payment", "cash_in", "cash_out", "recharge"], BeforeValidator(_lower)
    ] = "transfer"


class CallBatch(BaseModel):
    """Up to 1,000 calls, in chronological order."""

    events: list[CallEvent] = Field(min_length=1, max_length=1000)


class ScoringResult(BaseModel):
    """Decision for one event."""

    fraud_score: float = Field(ge=0, le=1, description="Classifier probability")
    anomaly_score: float = Field(ge=0, le=1, description="0.5 = top 1 % of legitimate traffic")
    decision: Literal["NORMAL", "SUSPICIOUS", "FRAUD"]
    triggered_rules: list[str]
    model_scores: dict[str, float]
    account_risk: float | None = Field(description="Weekly graph score, null if unknown")
    processing_time_ms: float
    request_id: str


class BatchResult(BaseModel):
    """Decisions for a batch."""

    results: list[ScoringResult]
    total_events: int
    fraud_count: int
    suspicious_count: int
    total_processing_time_ms: float
