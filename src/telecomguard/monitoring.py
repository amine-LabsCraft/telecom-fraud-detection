"""Feature drift between the training data and live traffic."""

from __future__ import annotations

import threading
from collections import deque

import numpy as np

STABLE, WATCH = 0.10, 0.25  # usual PSI limits


def reference_profile(X: np.ndarray, names: list[str], bins: int = 10) -> dict[str, dict]:
    """Keep the bin edges and shares of each training feature."""
    profile = {}
    for column, name in enumerate(names):
        values = X[:, column]
        edges = np.unique(np.quantile(values, np.linspace(0, 1, bins + 1)[1:-1]))
        profile[name] = {"edges": edges, "shares": _shares(values, edges)}
    return profile


def _shares(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    # Left + right gives values equal to an edge a bin of their own. Without it,
    # a feature that is almost always 0 would fall into a single bin and never drift.
    index = np.searchsorted(edges, values, "left") + np.searchsorted(edges, values, "right")
    counts = np.bincount(index, minlength=2 * len(edges) + 1) + 0.5  # avoids log(0)
    return counts / counts.sum()


def psi(reference: dict, values: np.ndarray) -> float:
    """Population stability index of live values against the reference."""
    expected, actual = reference["shares"], _shares(values, reference["edges"])
    return float(np.sum((actual - expected) * np.log(actual / expected)))


class DriftMonitor:
    """Compare the latest events with the training profile."""

    def __init__(self, profile: dict[str, dict], window: int = 5000, minimum: int = 500):
        self.profile, self.minimum = profile, minimum
        self._rows: deque[np.ndarray] = deque(maxlen=window)
        self._lock = threading.Lock()

    def add(self, X: np.ndarray) -> None:
        """Remember the features of scored events."""
        with self._lock:
            self._rows.extend(X)

    def report(self) -> dict:
        """Return the PSI of every feature, or say that more events are needed."""
        with self._lock:
            rows = list(self._rows)
        if len(rows) < self.minimum:
            return {"status": "insufficient_data", "events": len(rows), "required": self.minimum}
        X = np.stack(rows)
        values = {
            name: round(psi(reference, X[:, i]), 4)
            for i, (name, reference) in enumerate(self.profile.items())
        }
        worst = max(values.values())
        status = "stable" if worst < STABLE else "watch" if worst < WATCH else "drift"
        return {"status": status, "events": len(rows), "max_psi": worst, "psi": values}
