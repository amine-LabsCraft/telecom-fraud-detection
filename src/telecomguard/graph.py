"""Account-level fraud detection on weekly interaction graphs.

Each week becomes one graph: a node is an active account, an edge is a call or a
money transfer. The model is inductive: it trains on past weeks and scores
later weeks it has never seen.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler
from torch import nn

from telecomguard.config import SEED


@dataclass
class Snapshot:
    """One week of activity as a graph."""

    week: int
    accounts: pd.Index
    x: np.ndarray
    y: np.ndarray
    calls: np.ndarray  # shape (2, edges), both directions
    transfers: np.ndarray


def _edges(frame: pd.DataFrame, source: str, target: str, index: pd.Index) -> np.ndarray:
    """Unique edges between known accounts, in both directions."""
    pairs = np.stack([index.get_indexer(frame[source]), index.get_indexer(frame[target])])
    pairs = pairs[:, (pairs >= 0).all(axis=0) & (pairs[0] != pairs[1])]
    return np.unique(np.concatenate([pairs, pairs[::-1]], axis=1), axis=1)


def build_snapshot(
    week: int,
    cdr: pd.DataFrame,
    cdr_features: pd.DataFrame,
    txn: pd.DataFrame,
    txn_features: pd.DataFrame,
) -> Snapshot:
    """Summarise one week per account and link the accounts that interacted."""
    calls = cdr_features.groupby(cdr["caller_id"]).agg(["mean", "max"])
    money = txn_features.groupby(txn["user_id"]).agg(["mean", "max"])
    calls.columns = [f"call_{name}_{stat}" for name, stat in calls.columns]
    money.columns = [f"money_{name}_{stat}" for name, stat in money.columns]
    table = calls.join(money, how="outer").fillna(0.0).sort_index()
    labels = pd.concat(
        [cdr.groupby("caller_id")["fraud_flag"].max(), txn.groupby("user_id")["fraud_flag"].max()]
    )
    labels = labels.groupby(level=0).max().reindex(table.index)
    return Snapshot(
        week=week,
        accounts=table.index,
        x=np.log1p(table.to_numpy(dtype=np.float32)),
        y=labels.to_numpy(dtype=np.float32),
        calls=_edges(cdr, "caller_id", "receiver_id", table.index),
        transfers=_edges(txn, "user_id", "counterparty_id", table.index),
    )


class SAGELayer(nn.Module):
    """GraphSAGE mean aggregation with one weight matrix per relation."""

    def __init__(self, width_in: int, width_out: int, relations: int = 2):
        super().__init__()
        self.own = nn.Linear(width_in, width_out)
        self.neighbours = nn.ModuleList(
            nn.Linear(width_in, width_out, bias=False) for _ in range(relations)
        )

    def forward(self, x: torch.Tensor, relations: list[torch.Tensor]) -> torch.Tensor:
        """Combine each node with the mean of its neighbours."""
        out = self.own(x)
        for layer, (source, target) in zip(self.neighbours, relations):
            total = torch.zeros_like(x).index_add_(0, target, x[source])
            degree = torch.bincount(target, minlength=len(x)).clamp(min=1).unsqueeze(1)
            out = out + layer(total / degree)
        return out


class GraphSAGE(nn.Module):
    """Two message-passing layers followed by a linear classifier."""

    def __init__(self, width: int, hidden: int = 48, dropout: float = 0.3):
        super().__init__()
        self.first, self.second = SAGELayer(width, hidden), SAGELayer(hidden, hidden)
        self.head, self.dropout = nn.Linear(hidden, 1), nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, relations: list[torch.Tensor]) -> torch.Tensor:
        """Return one logit per account."""
        x = self.dropout(torch.relu(self.first(x, relations)))
        x = self.dropout(torch.relu(self.second(x, relations)))
        return self.head(x).squeeze(1)


class AccountModel:
    """Scaler and network used to score the accounts of a snapshot.

    ``use_edges=False`` trains the same network without the graph, which shows
    how much the relations really contribute.
    """

    def __init__(self, use_edges: bool = True, epochs: int = 150, patience: int = 30):
        self.use_edges, self.epochs, self.patience = use_edges, epochs, patience

    def _tensors(self, snapshot: Snapshot) -> tuple[torch.Tensor, list[torch.Tensor]]:
        x = torch.as_tensor(self.scaler.transform(snapshot.x), dtype=torch.float32)
        edges = [snapshot.calls, snapshot.transfers]
        if not self.use_edges:
            edges = [np.zeros((2, 0), dtype=np.int64)] * 2
        return x, [torch.as_tensor(e, dtype=torch.long) for e in edges]

    def fit(self, train: list[Snapshot], valid: list[Snapshot]) -> AccountModel:
        """Train on past weeks and keep the epoch that is best on validation weeks."""
        torch.manual_seed(SEED)
        self.scaler = StandardScaler().fit(np.concatenate([s.x for s in train]))
        inputs = [(*self._tensors(s), torch.as_tensor(s.y)) for s in train]
        positives = sum(float(s.y.sum()) for s in train)
        negatives = sum(len(s.y) for s in train) - positives
        weight = torch.tensor((negatives / max(positives, 1.0)) ** 0.5)
        self.net = GraphSAGE(train[0].x.shape[1])
        optimizer = torch.optim.Adam(self.net.parameters(), lr=3e-3, weight_decay=1e-3)
        y_valid = np.concatenate([s.y for s in valid])
        best, best_state, waited = -1.0, None, 0
        for _ in range(self.epochs):
            self.net.train()
            for x, relations, y in inputs:
                optimizer.zero_grad()
                logits = self.net(x, relations)
                nn.functional.binary_cross_entropy_with_logits(
                    logits, y, pos_weight=weight
                ).backward()
                optimizer.step()
            precision = average_precision_score(
                y_valid, np.concatenate([self.score(s) for s in valid])
            )
            if precision > best:
                best, best_state, waited = precision, copy.deepcopy(self.net.state_dict()), 0
            else:
                waited += 1
                if waited >= self.patience:
                    break
        self.net.load_state_dict(best_state)
        self.net.eval()
        return self

    @torch.no_grad()
    def score(self, snapshot: Snapshot) -> np.ndarray:
        """Return the fraud risk of each account of the snapshot."""
        self.net.eval()
        return torch.sigmoid(self.net(*self._tensors(snapshot))).numpy()
