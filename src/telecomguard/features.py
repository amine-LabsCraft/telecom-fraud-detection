"""Causal behavioural features, computed one event at a time.

The same stores build the training table and serve live events, so a model sees
exactly the same numbers offline and online. Each feature depends only on the
current event and on earlier ones.
"""

from __future__ import annotations

import math
from bisect import insort
from collections import Counter, defaultdict
from datetime import UTC, datetime
from operator import itemgetter

import pandas as pd

from telecomguard.config import UTC_OFFSET_HOURS

FIVE_MINUTES, HOUR, TWO_HOURS, DAY = 300, 3600, 7200, 86400
MAX_SPEED_KMH = 1000.0
MIN_DISTANCE_KM = 5.0  # below this, a tower change is not a trip
MAX_NEIGHBOURS = 25  # bounds the cost of the clustering feature

CDR_FEATURES = [
    "events_5m", "events_1h", "events_24h", "sms_5m", "sms_1h",
    "contacts_1h", "contacts_24h", "max_calls_same_receiver_24h",
    "speed_kmh", "roaming", "tower_entropy_24h",
    "international_ratio_24h", "night_ratio_24h", "mean_voice_duration_24h", "sms_share_24h",
    "in_contacts_24h", "reciprocity_24h", "clustering_24h",
]  # fmt: skip
TXN_FEATURES = [
    "amount", "volume_24h", "transactions_1h", "cash_out_24h",
    "received_2h", "senders_24h", "cashed_out_share_2h",
]  # fmt: skip

_by_time = itemgetter(0)


def to_epoch(value: str | datetime | pd.Timestamp) -> float:
    """Convert a timestamp to epoch seconds. Naive values are read as UTC."""
    if isinstance(value, str):
        value = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if value.tzinfo is None:
        value = value.replace(tzinfo=UTC)
    return value.timestamp()


def is_night(epoch: float) -> bool:
    """True between 22:00 and 05:59, Moroccan time."""
    hour = int(epoch // HOUR + UTC_OFFSET_HOURS) % 24
    return hour >= 22 or hour < 6


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance between two points."""
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    a = (
        math.sin((phi2 - phi1) / 2) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    )
    return 12742.0 * math.asin(math.sqrt(min(a, 1.0)))


def _entropy(values: list[str]) -> float:
    counts = Counter(values)
    if len(counts) == 1:
        return 0.0
    total = len(values)
    return -sum(c / total * math.log2(c / total) for c in counts.values())


class _WindowStore:
    """Per-account history covering the last 24 hours."""

    SWEEP_EVERY = 20_000

    def __init__(self) -> None:
        self._sent: defaultdict[str, list[tuple]] = defaultdict(list)
        self._received: defaultdict[str, list[tuple]] = defaultdict(list)
        self._updates = 0
        self._latest = 0.0

    @staticmethod
    def _push(history: list[tuple], record: tuple) -> None:
        """Insert in time order and drop records older than the event's own window.

        The cutoff follows the event, not the newest record, so that an event
        arriving more than a day late still finds itself in its window.
        """
        insort(history, record, key=_by_time)
        cutoff = record[0] - DAY
        expired = 0
        while history[expired][0] < cutoff:
            expired += 1
        if expired:
            del history[:expired]

    @staticmethod
    def _window(history: list[tuple], now: float, seconds: float = DAY) -> list[tuple]:
        return [row for row in history if now - seconds <= row[0] <= now]

    def _after_update(self, now: float) -> None:
        self._latest = max(self._latest, now)
        self._updates += 1
        if self._updates % self.SWEEP_EVERY == 0:
            for table in (self._sent, self._received):
                for key in [k for k, v in table.items() if v[-1][0] < self._latest - DAY]:
                    del table[key]

    @property
    def active_accounts(self) -> int:
        """Accounts with an event in memory."""
        return len(self._sent)


class CallFeatureStore(_WindowStore):
    """Features for calls, SMS and data sessions."""

    def __init__(self) -> None:
        super().__init__()
        self._last_place: dict[str, tuple[float, float, float]] = {}

    def update(self, event: dict) -> dict[str, float]:
        """Record an event and return its features."""
        now, caller, receiver = event["epoch"], event["caller_id"], event["receiver_id"]
        kind = event["call_type"]
        record = (
            now, receiver, kind, event["cell_tower_id"],
            event["country_code"] != "MA", is_night(now), event["call_duration_sec"],
        )  # fmt: skip
        self._push(self._sent[caller], record)
        self._push(self._received[receiver], (now, caller))

        day = self._window(self._sent[caller], now)
        hour = [row for row in day if row[0] >= now - HOUR]
        five = [row for row in hour if row[0] >= now - FIVE_MINUTES]
        per_contact = Counter(row[1] for row in day)
        voice = [row[6] for row in day if row[2] == "voice"]
        incoming = {row[1] for row in self._window(self._received.get(caller, []), now)}
        features = {
            "events_5m": len(five),
            "events_1h": len(hour),
            "events_24h": len(day),
            "sms_5m": sum(row[2] == "sms" for row in five),
            "sms_1h": sum(row[2] == "sms" for row in hour),
            "contacts_1h": len({row[1] for row in hour}),
            "contacts_24h": len(per_contact),
            "max_calls_same_receiver_24h": max(per_contact.values()),
            "speed_kmh": self._speed(caller, now, event["latitude"], event["longitude"]),
            "roaming": float(event["roaming_flag"]),
            "tower_entropy_24h": _entropy([row[3] for row in day]),
            "international_ratio_24h": sum(row[4] for row in day) / len(day),
            "night_ratio_24h": sum(row[5] for row in day) / len(day),
            "mean_voice_duration_24h": sum(voice) / len(voice) if voice else 0.0,
            "sms_share_24h": sum(row[2] == "sms" for row in day) / len(day),
            "in_contacts_24h": len(incoming),
            "reciprocity_24h": len(incoming & per_contact.keys()) / len(per_contact),
            "clustering_24h": self._clustering(per_contact, now),
        }
        self._after_update(now)
        return features

    def _speed(self, caller: str, now: float, lat: float, lon: float) -> float:
        previous = self._last_place.get(caller)
        if previous is None:
            self._last_place[caller] = (now, lat, lon)
            return 0.0
        then, old_lat, old_lon = previous
        if now < then:  # late event: do not move the reference point backwards
            return 0.0
        self._last_place[caller] = (now, lat, lon)
        distance = haversine_km(old_lat, old_lon, lat, lon)
        if distance < MIN_DISTANCE_KM:
            return 0.0
        return min(distance / (max(now - then, 60) / HOUR), MAX_SPEED_KMH)

    def _clustering(self, contacts: Counter, now: float) -> float:
        """Share of ordered pairs of contacts who called each other within 24 h."""
        group = [name for name, _ in contacts.most_common(MAX_NEIGHBOURS)]
        if len(group) < 2:
            return 0.0
        members, links = set(group), 0
        for name in group:
            history = self._sent.get(name)
            if history:
                called = {row[1] for row in self._window(history, now)}
                links += len((called & members) - {name})
        return links / (len(group) * (len(group) - 1))


class MoneyFeatureStore(_WindowStore):
    """Features for mobile money transactions."""

    def update(self, event: dict) -> dict[str, float]:
        """Record a transaction and return its features."""
        now, user, other = event["epoch"], event["user_id"], event["counterparty_id"]
        amount, kind = float(event["amount_mad"]), event["transaction_type"]
        self._push(self._sent[user], (now, amount, kind))
        if kind == "transfer":
            self._push(self._received[other], (now, amount, user))

        day = self._window(self._sent[user], now)
        incoming = self._window(self._received.get(user, []), now)
        received = sum(row[1] for row in incoming if row[0] >= now - TWO_HOURS)
        withdrawn = sum(r[1] for r in day if r[2] == "cash_out" and r[0] >= now - TWO_HOURS)
        features = {
            "amount": amount,
            "volume_24h": sum(row[1] for row in day),
            "transactions_1h": sum(row[0] >= now - HOUR for row in day),
            "cash_out_24h": sum(row[2] == "cash_out" for row in day),
            "received_2h": received,
            "senders_24h": len({row[2] for row in incoming}),
            "cashed_out_share_2h": min(withdrawn / received, 1.0) if received else 0.0,
        }
        self._after_update(now)
        return features


def build_features(events: pd.DataFrame, store: CallFeatureStore | MoneyFeatureStore):
    """Replay a time-ordered table through a store and return the feature table."""
    epochs = (events["timestamp"] - pd.Timestamp(0)) / pd.Timedelta(seconds=1)
    records = events.assign(epoch=epochs).to_dict("records")
    return pd.DataFrame([store.update(r) for r in records], index=events.index, dtype="float32")
