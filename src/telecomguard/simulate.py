"""Synthetic call records and mobile money transactions for a Moroccan operator.

Legitimate traffic deliberately contains behaviour that looks like fraud:
international callers, travellers, companies sending SMS campaigns, night
workers, busy families and people who cash out a transfer straight away.
Without these cases a single rule would separate fraud perfectly and the
reported metrics would mean nothing.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from telecomguard.config import N_WEEKS, SEED, START_DATE, UTC_OFFSET_HOURS

HOUR, DAY = 3600, 86400
SPAN = N_WEEKS * 7 * DAY

TOWERS = [
    ("MA-CAS-001", 33.5731, -7.5898),
    ("MA-CAS-002", 33.5950, -7.6187),
    ("MA-CAS-003", 33.5489, -7.6328),
    ("MA-RAB-001", 33.9716, -6.8498),
    ("MA-RAB-002", 34.0209, -6.8345),
    ("MA-MAR-001", 31.6295, -7.9811),
    ("MA-MAR-002", 31.6540, -8.0083),
    ("MA-FES-001", 34.0181, -5.0078),
    ("MA-FES-002", 34.0433, -4.9998),
    ("MA-TAN-001", 35.7595, -5.8340),
    ("MA-AGD-001", 30.4278, -9.5981),
    ("MA-MEK-001", 33.8935, -5.5473),
    ("MA-OUJ-001", 34.6814, -1.9086),
    ("MA-KEN-001", 34.2610, -6.5802),
    ("MA-SAL-001", 34.0365, -6.7985),
    ("MA-TEM-001", 33.9259, -6.9074),
    ("MA-NAD-001", 35.1681, -2.9287),
    ("MA-SET-001", 33.0012, -7.6198),
    ("MA-BEN-001", 32.3372, -6.3498),
    ("MA-ELJ-001", 33.2316, -8.5007),
]
FOREIGN_TOWERS = [
    ("FR-PAR-001", 48.8566, 2.3522),
    ("ES-MAD-001", 40.4168, -3.7038),
    ("IT-ROM-001", 41.9028, 12.4964),
]
FOREIGN_COUNTRIES = ["FR", "ES", "IT", "BE", "DE"]
PREMIUM_PREFIXES = {
    "GN": "+224", "CU": "+53", "LV": "+371", "SO": "+252",
    "KM": "+269", "PG": "+675", "SB": "+677", "ST": "+239",
}  # fmt: skip
PREFIXES = ["600", "601", "606", "610", "650", "660", "661", "662", "670", "700", "701", "770"]

# Local hour weights: quiet nights, peaks around noon and in the evening.
DAY_HOURS = np.array(
    [1.2, 0.6, 0.3, 0.2, 0.2, 0.4, 1, 2, 4, 5, 6, 6.5, 7, 6, 5, 5, 6, 7, 8, 8, 7, 6, 4, 2.5]
)
NIGHT_HOURS = np.roll(DAY_HOURS, 11)

CDR_COLUMNS = [
    "event_id", "timestamp", "caller_id", "receiver_id", "call_type", "call_duration_sec",
    "cell_tower_id", "latitude", "longitude", "country_code", "roaming_flag",
    "fraud_flag", "fraud_type", "incident_id",
]  # fmt: skip
TXN_COLUMNS = [
    "transaction_id", "timestamp", "user_id", "counterparty_id", "amount_mad",
    "transaction_type", "channel", "fraud_flag", "fraud_type", "incident_id",
]  # fmt: skip


@dataclass
class Population:
    """Subscribers and their habits."""

    ids: list[str]
    home: np.ndarray
    contacts: list[np.ndarray]
    activity: np.ndarray
    night: np.ndarray
    international: np.ndarray


class Simulator:
    """Generates both event streams from one shared population."""

    def __init__(self, n_events: int = 100_000, n_transactions: int = 50_000, seed: int = SEED):
        self.rng = np.random.default_rng(seed)
        self.n_events = n_events
        self.n_transactions = n_transactions
        self.people = self._make_population(max(200, n_events // 40))
        self.cdr: list[tuple] = []
        self.txn: list[tuple] = []
        self.incident = 0  # ground truth: groups the events of one attack

    # -- Helpers -------------------------------------------------------------

    def _make_population(self, n: int) -> Population:
        rng = self.rng
        numbers: set[str] = set()
        while len(numbers) < n:
            numbers.add(f"+212{rng.choice(PREFIXES)}{rng.integers(0, 10**6):06d}")
        activity = rng.lognormal(0, 0.8, n)
        return Population(
            ids=sorted(numbers),
            home=rng.integers(0, len(TOWERS), n),
            contacts=[rng.choice(n, size=rng.integers(5, 20), replace=False) for _ in range(n)],
            activity=activity / activity.sum(),
            night=rng.random(n) < 0.05,
            international=rng.random(n) < 0.06,
        )

    def _random_number(self) -> str:
        return f"+212{self.rng.choice(PREFIXES)}{self.rng.integers(0, 10**6):06d}"

    def _time(self, night: bool = False) -> float:
        weights = NIGHT_HOURS if night else DAY_HOURS
        hour = self.rng.choice(24, p=weights / weights.sum())
        return float(self.rng.integers(0, N_WEEKS * 7) * DAY + (hour + self.rng.random()) * HOUR)

    def _tower(self, user: int) -> tuple:
        if self.rng.random() < 0.88:
            return TOWERS[self.people.home[user]]
        return TOWERS[self.rng.integers(len(TOWERS))]

    def _duration(self, call_type: str) -> int:
        if call_type == "sms":
            return 0
        scale = 150 if call_type == "voice" else 600
        return int(np.clip(self.rng.exponential(scale), 3, 3 * HOUR))

    def _call(
        self, t: float, caller: str, receiver: str, call_type: str, tower: tuple,
        duration: int | None = None, country: str = "MA", fraud: str = "none",
    ) -> None:  # fmt: skip
        if not 0 <= t < SPAN:
            return
        jitter = self.rng.normal(0, 0.004, 2)
        self.cdr.append((
            t, caller, receiver, call_type,
            self._duration(call_type) if duration is None else int(duration),
            tower[0], round(tower[1] + jitter[0], 5), round(tower[2] + jitter[1], 5),
            country, not tower[0].startswith("MA"), int(fraud != "none"), fraud,
            self.incident if fraud != "none" else 0,
        ))  # fmt: skip

    def _transfer(
        self, t: float, user: str, other: str, amount: float, kind: str, fraud: str = "none"
    ) -> None:
        if 0 <= t < SPAN:
            channel = (
                "agent" if kind in {"cash_out", "cash_in"} else self.rng.choice(["app", "ussd"])
            )
            flag = int(fraud != "none")
            self.txn.append(
                (t, user, other, round(float(amount), 2), kind, channel, flag, fraud,
                 self.incident if flag else 0)
            )  # fmt: skip

    # -- Legitimate calls ----------------------------------------------------

    def _ordinary_calls(self, target: int) -> None:
        rng, people = self.rng, self.people
        while len(self.cdr) < target:
            user = int(rng.choice(len(people.ids), p=people.activity))
            t = self._time(people.night[user])
            tower = self._tower(user)
            burst = rng.geometric(0.6) if rng.random() < 0.7 else rng.integers(2, 6)
            for _ in range(burst):
                call_type = str(rng.choice(["voice", "sms", "data"], p=[0.48, 0.34, 0.18]))
                country = "MA"
                if rng.random() < (0.30 if people.international[user] else 0.004):
                    country = str(rng.choice(FOREIGN_COUNTRIES))
                    receiver = f"+33{rng.integers(6 * 10**8, 8 * 10**8)}"
                elif rng.random() < 0.8:
                    receiver = people.ids[int(rng.choice(people.contacts[user]))]
                else:
                    receiver = people.ids[int(rng.integers(len(people.ids)))]
                if receiver != people.ids[user]:
                    self._call(t, people.ids[user], receiver, call_type, tower, country=country)
                t += rng.exponential(12 * 60)

    def _travellers(self, trips: int) -> None:
        rng = self.rng
        for _ in range(trips):
            user = int(rng.integers(len(self.people.ids)))
            tower = FOREIGN_TOWERS[rng.integers(len(FOREIGN_TOWERS))]
            t = self._time()
            for _ in range(rng.integers(3, 14)):
                receiver = self.people.ids[int(rng.choice(self.people.contacts[user]))]
                kind = str(rng.choice(["voice", "sms", "data"]))
                self._call(t, self.people.ids[user], receiver, kind, tower)
                t += rng.exponential(9 * HOUR)

    def _company_campaigns(self, events: int) -> None:
        rng = self.rng
        senders = rng.choice(len(self.people.ids), size=8, replace=False)
        goal = len(self.cdr) + events
        while len(self.cdr) < goal:
            user = int(rng.choice(senders))
            t, tower = self._time(), TOWERS[self.people.home[user]]
            for _ in range(rng.integers(20, 60)):
                receiver = self.people.ids[int(rng.integers(len(self.people.ids)))]
                self._call(t, self.people.ids[user], receiver, "sms", tower)
                t += rng.exponential(40)

    def _busy_families(self, events: int) -> None:
        rng = self.rng
        goal = len(self.cdr) + events
        while len(self.cdr) < goal:
            group = rng.choice(len(self.people.ids), size=rng.integers(3, 6), replace=False)
            start = self._time()
            for _ in range(rng.integers(8, 25)):
                a, b = rng.choice(group, size=2, replace=False)
                kind = str(rng.choice(["voice", "sms"]))
                t = start + rng.uniform(0, 8 * HOUR)
                self._call(t, self.people.ids[a], self.people.ids[b], kind, self._tower(int(a)))

    # -- Fraudulent calls ----------------------------------------------------

    def _irsf(self, events: int) -> None:
        """Hijacked lines calling premium numbers abroad to share the revenue."""
        rng = self.rng
        goal = len(self.cdr) + events
        while len(self.cdr) < goal:
            self.incident += 1
            user = int(rng.integers(len(self.people.ids)))
            country = str(rng.choice(list(PREMIUM_PREFIXES)))
            prefix = PREMIUM_PREFIXES[country]
            targets = [f"{prefix}{rng.integers(10**6, 10**7)}" for _ in range(rng.integers(1, 4))]
            t = self._time(night=rng.random() < 0.6)
            for _ in range(rng.integers(5, 22)):
                self._call(
                    t, self.people.ids[user], str(rng.choice(targets)), "voice",
                    TOWERS[self.people.home[user]], rng.integers(60, 1500), country, "irsf",
                )  # fmt: skip
                t += rng.exponential(6 * 60)

    def _sms_spam(self, events: int) -> None:
        """Phishing campaigns, some of them slowed down to stay discreet."""
        rng = self.rng
        goal = len(self.cdr) + events
        while len(self.cdr) < goal:
            self.incident += 1
            user = int(rng.integers(len(self.people.ids)))
            t, tower = self._time(), self._tower(user)
            gap = float(rng.choice([3, 20, 90]))
            for _ in range(rng.integers(30, 110)):
                self._call(
                    t, self.people.ids[user], self._random_number(), "sms", tower, fraud="sms_spam"
                )
                t += rng.exponential(gap)

    def _sim_swap(self, events: int) -> None:
        """The victim's number suddenly appears elsewhere."""
        rng = self.rng
        goal = len(self.cdr) + events
        while len(self.cdr) < goal:
            self.incident += 1
            user = int(rng.integers(len(self.people.ids)))
            t = self._time()
            contact = self.people.ids[int(rng.choice(self.people.contacts[user]))]
            self._call(t, self.people.ids[user], contact, "voice", TOWERS[self.people.home[user]])
            t += rng.uniform(0.3, 3) * HOUR
            towers = FOREIGN_TOWERS if rng.random() < 0.5 else TOWERS
            tower = towers[rng.integers(len(towers))]
            for _ in range(rng.integers(3, 9)):
                kind = str(rng.choice(["sms", "voice"], p=[0.7, 0.3]))
                self._call(
                    t, self.people.ids[user], self._random_number(), kind, tower, fraud="sim_swap"
                )
                t += rng.exponential(8 * 60)

    def _stolen_sim(self, events: int) -> None:
        """Night burst of calls to strangers from an unusual place."""
        rng = self.rng
        goal = len(self.cdr) + events
        while len(self.cdr) < goal:
            self.incident += 1
            user = int(rng.integers(len(self.people.ids)))
            t, tower = self._time(night=True), TOWERS[rng.integers(len(TOWERS))]
            for _ in range(rng.integers(6, 16)):
                self._call(
                    t, self.people.ids[user], self._random_number(), "voice", tower,
                    rng.integers(20, 900), fraud="stolen_sim",
                )  # fmt: skip
                t += rng.exponential(7 * 60)

    def _fraud_rings(self, events: int) -> None:
        """Colluding accounts calling each other and cycling money."""
        rng = self.rng
        goal = len(self.cdr) + events
        while len(self.cdr) < goal:
            self.incident += 1
            size = int(rng.integers(5, 9))
            members = rng.choice(len(self.people.ids), size=size, replace=False)
            start, tower = self._time(), TOWERS[rng.integers(len(TOWERS))]
            for _ in range(size * 3):
                a, b = rng.choice(members, size=2, replace=False)
                kind = str(rng.choice(["voice", "sms"], p=[0.6, 0.4]))
                self._call(
                    start + rng.uniform(0, 12 * HOUR), self.people.ids[a], self.people.ids[b],
                    kind, tower, rng.integers(5, 120) if kind == "voice" else 0, fraud="fraud_ring",
                )  # fmt: skip
            amount, t = rng.uniform(200, 950), start
            for i in range(size * 2):
                a, b = members[i % size], members[(i + 1) % size]
                self._transfer(
                    t, self.people.ids[a], self.people.ids[b], amount * rng.uniform(0.95, 1.05),
                    "transfer", "fraud_ring",
                )  # fmt: skip
                t += rng.exponential(10 * 60)

    # -- Mobile money --------------------------------------------------------

    def _ordinary_transactions(self, target: int) -> None:
        rng, people = self.rng, self.people
        kinds = ["transfer", "payment", "cash_in", "cash_out", "recharge"]
        while len(self.txn) < target:
            user = int(rng.choice(len(people.ids), p=people.activity))
            other = int(rng.choice(people.contacts[user]))
            if other == user:
                continue
            kind = str(rng.choice(kinds, p=[0.35, 0.30, 0.13, 0.12, 0.10]))
            amount = np.clip(rng.lognormal(5.6, 1.1), 10, 20_000)
            t = self._time(people.night[user])
            self._transfer(t, people.ids[user], people.ids[other], amount, kind)
            if kind == "transfer" and rng.random() < 0.06:  # honest quick cash-out
                t += rng.uniform(0.1, 6) * HOUR
                cash = amount * rng.uniform(0.3, 1)
                self._transfer(t, people.ids[other], people.ids[user], cash, "cash_out")

    def _mobile_money_fraud(self, events: int) -> None:
        """Victims drained towards a mule who withdraws the cash quickly."""
        rng, ids = self.rng, self.people.ids
        goal = len(self.txn) + events
        while len(self.txn) < goal:
            self.incident += 1
            people = rng.choice(len(ids), size=rng.integers(2, 5), replace=False)
            mule, victims = ids[people[0]], [ids[i] for i in people[1:]]
            t, total = self._time(), 0.0
            for victim in victims:
                amount = rng.uniform(1500, 9000)
                total += amount
                self._transfer(t, victim, mule, amount, "transfer", "mobile_money_fraud")
                t += rng.exponential(12 * 60)
            t += rng.uniform(5, 60) * 60
            for share in rng.dirichlet(np.ones(rng.integers(1, 4))):
                cash = max(50.0, total * share * 0.95)
                self._transfer(t, mule, victims[0], cash, "cash_out", "mobile_money_fraud")
                t += rng.exponential(10 * 60)

    # -- Public API ----------------------------------------------------------

    def run(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Return the call records and the transactions, sorted by time."""
        n, m = self.n_events, self.n_transactions
        self._irsf(int(n * 0.008))
        self._sms_spam(int(n * 0.012))
        self._sim_swap(int(n * 0.005))
        self._stolen_sim(int(n * 0.004))
        self._fraud_rings(int(n * 0.007))
        self._travellers(max(4, n // 800))
        self._company_campaigns(int(n * 0.012))
        self._busy_families(int(n * 0.015))
        self._ordinary_calls(n)
        self._mobile_money_fraud(int(m * 0.006))
        self._ordinary_transactions(m)
        return (
            self._to_frame(self.cdr, CDR_COLUMNS, "CDR", n),
            self._to_frame(self.txn, TXN_COLUMNS, "TXN", m),
        )

    @staticmethod
    def _to_frame(rows: list[tuple], columns: list[str], prefix: str, limit: int) -> pd.DataFrame:
        rows = sorted(rows[:limit], key=lambda row: row[0])
        frame = pd.DataFrame(rows, columns=columns[1:])
        # Hours were drawn in local time; events are stored in UTC.
        seconds = frame["timestamp"].astype(int) - UTC_OFFSET_HOURS * HOUR
        frame["timestamp"] = pd.Timestamp(START_DATE) + pd.to_timedelta(seconds, unit="s")
        frame.insert(0, columns[0], [f"{prefix}-{i:07d}" for i in range(len(frame))])
        return frame


def simulate(
    n_events: int = 100_000, n_transactions: int = 50_000, seed: int = SEED
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Simulate a labelled quarter of traffic."""
    return Simulator(n_events, n_transactions, seed).run()
