"""Event-level models: a supervised classifier and an anomaly ensemble.

The classifier recognises the fraud types present in the labelled history. The
anomaly ensemble only learns legitimate traffic, so it can flag new patterns.
"""

from __future__ import annotations

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import OneClassSVM
from torch import nn

from telecomguard.config import SEED


def fit_classifier(X: np.ndarray, y: np.ndarray) -> HistGradientBoostingClassifier:
    """Fit the supervised fraud classifier."""
    return HistGradientBoostingClassifier(
        learning_rate=0.05,
        max_iter=250,
        max_leaf_nodes=15,
        min_samples_leaf=30,
        l2_regularization=1.0,
        early_stopping=False,
        random_state=SEED,
    ).fit(X, y)


class Autoencoder:
    """Small dense autoencoder; the reconstruction error is the anomaly score."""

    def __init__(self, epochs: int = 30, batch_size: int = 256, lr: float = 1e-3):
        self.epochs, self.batch_size, self.lr = epochs, batch_size, lr
        self.net: nn.Module | None = None

    def fit(self, X: np.ndarray) -> Autoencoder:
        """Learn to rebuild legitimate events through a narrow bottleneck."""
        torch.manual_seed(SEED)
        width = X.shape[1]
        code = max(2, width // 3)
        self.net = nn.Sequential(
            nn.Linear(width, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, code),
            nn.ReLU(), nn.Linear(code, 32), nn.ReLU(), nn.Linear(32, 64), nn.ReLU(),
            nn.Linear(64, width),
        )  # fmt: skip
        data = torch.as_tensor(X, dtype=torch.float32)
        optimizer = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        for _ in range(self.epochs):
            for index in torch.randperm(len(data)).split(self.batch_size):
                batch = data[index]
                optimizer.zero_grad()
                nn.functional.mse_loss(self.net(batch), batch).backward()
                optimizer.step()
        self.net.eval()
        return self

    @torch.no_grad()
    def score_samples(self, X: np.ndarray) -> np.ndarray:
        """Return the negative error: lower is more abnormal, as in scikit-learn."""
        data = torch.as_tensor(X, dtype=torch.float32)
        return -((self.net(data) - data) ** 2).mean(dim=1).numpy()


class AnomalyEnsemble:
    """Average of several detectors, each calibrated on held-out legitimate data.

    A calibrated score of 0.5 means "as unusual as the top 1 % of legitimate
    events". Scores are therefore comparable between detectors and stable from
    one request to the next.
    """

    MAX_ROWS = {"isolation_forest": 50_000, "ocsvm": 8_000, "autoencoder": 60_000}

    def __init__(self, epochs: int = 30):
        self.epochs = epochs

    def _make(self, name: str):
        return {
            "isolation_forest": lambda: IsolationForest(
                n_estimators=100, max_samples=512, random_state=SEED
            ),
            "ocsvm": lambda: OneClassSVM(nu=0.01, gamma="scale"),
            "autoencoder": lambda: Autoencoder(epochs=self.epochs),
        }[name]()

    def fit(self, X_train: np.ndarray, X_calibration: np.ndarray) -> AnomalyEnsemble:
        """Fit on legitimate events, then calibrate on later legitimate events."""
        self.scaler = make_pipeline(FunctionTransformer(np.log1p), StandardScaler()).fit(X_train)
        train, held_out = self.scaler.transform(X_train), self.scaler.transform(X_calibration)
        rng = np.random.default_rng(SEED)
        self.models, self.calibration = {}, {}
        for name in self.MAX_ROWS:
            size = min(len(train), self.MAX_ROWS[name])
            sample = train[rng.choice(len(train), size=size, replace=False)]
            self.models[name] = self._make(name).fit(sample)
            raw = -self.models[name].score_samples(held_out)
            median, high = np.quantile(raw, [0.5, 0.99])
            self.calibration[name] = (float(median), float(max(high - median, 1e-9)))
        return self

    def score(self, X: np.ndarray) -> dict[str, np.ndarray]:
        """Return one score in [0, 1) per detector, plus their mean as ``ensemble``."""
        scaled = self.scaler.transform(X)
        scores = {}
        for name, model in self.models.items():
            median, spread = self.calibration[name]
            distance = np.maximum((-model.score_samples(scaled) - median) / spread, 0.0)
            scores[name] = distance / (1.0 + distance)
        scores["ensemble"] = np.mean(list(scores.values()), axis=0)
        return scores
