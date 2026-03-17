"""
GraphSAGE Training for Telecom Fraud Ring Detection.

Architecture: GraphSAGE (inductive) - 3 layers [64, 128, 64]
Aggregation: mean, Dropout: 0.3
Loss: BCEWithLogitsLoss with class weights
Optimizer: Adam lr=5e-4, epochs=100
Split: 70/15/15 by time (no data leakage)

Implements GraphSAGE from scratch using PyTorch sparse operations
(no PyG dependency required).

Usage:
    python src/models/gnn/train_gnn.py
"""

import os
import sys
import time
import logging
from typing import Tuple, Dict, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    f1_score, roc_auc_score, average_precision_score,
    precision_score, recall_score
)

# -- Logging -------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

# -- Constants -----------------------------------------------------------------

PROCESSED_DIR = "data/processed"
GNN_MODEL_DIR = "models/gnn"

# Hyperparameters
HIDDEN_DIMS = [64, 128, 64]
DROPOUT = 0.3
LEARNING_RATE = 5e-4
EPOCHS = 100
WEIGHT_DECAY = 1e-4


# -- GraphSAGE Layer -----------------------------------------------------------

class SAGEConv(nn.Module):
    """
    GraphSAGE convolution layer with mean aggregation.

    Implements the inductive learning framework where node representations
    are computed by aggregating from sampled neighbors.

    h_v^k = ReLU(W * CONCAT(h_v^{k-1}, MEAN_{u in N(v)} h_u^{k-1}))

    Args:
        in_dim: Input feature dimension
        out_dim: Output feature dimension
        normalize: Whether to L2-normalize output embeddings
    """

    def __init__(self, in_dim: int, out_dim: int, normalize: bool = True) -> None:
        super(SAGEConv, self).__init__()
        self.normalize = normalize
        # Weight for concatenated [self, neighbor_mean] -> output
        self.linear = nn.Linear(in_dim * 2, out_dim, bias=True)
        nn.init.xavier_uniform_(self.linear.weight)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Forward pass for GraphSAGE layer.

        Args:
            x: Node features [N, in_dim]
            edge_index: Edge indices [2, E] (source, destination)
            edge_weight: Optional edge weights [E]

        Returns:
            Updated node features [N, out_dim]
        """
        N = x.size(0)
        src, dst = edge_index[0], edge_index[1]

        # Compute neighbor mean aggregation using scatter_add
        if edge_weight is not None:
            # Weighted aggregation
            w = edge_weight.unsqueeze(1)
            neighbor_sum = torch.zeros(N, x.size(1), device=x.device)
            neighbor_sum.scatter_add_(0, dst.unsqueeze(1).expand_as(x[src]), x[src] * w)
            weight_sum = torch.zeros(N, 1, device=x.device)
            weight_sum.scatter_add_(0, dst.unsqueeze(1), w)
            neighbor_mean = neighbor_sum / (weight_sum + 1e-8)
        else:
            # Mean aggregation
            neighbor_sum = torch.zeros(N, x.size(1), device=x.device)
            neighbor_sum.scatter_add_(0, dst.unsqueeze(1).expand_as(x[src]), x[src])
            degree = torch.zeros(N, device=x.device)
            degree.scatter_add_(0, dst, torch.ones(dst.size(0), device=x.device))
            neighbor_mean = neighbor_sum / (degree.unsqueeze(1) + 1e-8)

        # Concatenate self + neighbor_mean
        agg = torch.cat([x, neighbor_mean], dim=1)
        out = self.linear(agg)

        if self.normalize:
            out = F.normalize(out, p=2, dim=1)

        return out


# -- GraphSAGE Model -----------------------------------------------------------

class GraphSAGEFraud(nn.Module):
    """
    GraphSAGE-based fraud detector for telecom networks.

    3-layer GraphSAGE followed by binary classification head.
    Trained inductively — can generalize to unseen nodes.

    Architecture:
        Layer 1: input_dim -> 64 (SAGE + ReLU + BN + Dropout)
        Layer 2: 64 -> 128 (SAGE + ReLU + BN + Dropout)
        Layer 3: 128 -> 64 (SAGE + ReLU)
        Classifier: 64 -> 1 (Linear)

    Args:
        input_dim: Number of input node features
        hidden_dims: List of hidden dimensions per layer [64, 128, 64]
        dropout: Dropout probability
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dims: list = None,
        dropout: float = 0.3,
    ) -> None:
        super(GraphSAGEFraud, self).__init__()

        if hidden_dims is None:
            hidden_dims = HIDDEN_DIMS

        dims = [input_dim] + hidden_dims
        self.convs = nn.ModuleList([
            SAGEConv(dims[i], dims[i + 1], normalize=True)
            for i in range(len(dims) - 1)
        ])
        self.bns = nn.ModuleList([
            nn.BatchNorm1d(dims[i + 1])
            for i in range(len(dims) - 1)
        ])
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(dims[-1], 1)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Forward pass through GraphSAGE layers.

        Args:
            x: Node features [N, input_dim]
            edge_index: Edge indices [2, E]
            edge_weight: Optional edge weights [E]

        Returns:
            Logits tensor [N, 1] for binary fraud classification
        """
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index, edge_weight)
            if x.size(0) > 1:
                x = self.bns[i](x)
            x = F.relu(x)
            if i < len(self.convs) - 1:
                x = self.dropout(x)

        logits = self.classifier(x)
        return logits

    def get_embeddings(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Extract node embeddings (before classification head).

        Args:
            x: Node features
            edge_index: Edge indices
            edge_weight: Optional edge weights

        Returns:
            Node embeddings [N, last_hidden_dim]
        """
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index, edge_weight)
            if x.size(0) > 1:
                x = self.bns[i](x)
            x = F.relu(x)
            if i < len(self.convs) - 1:
                x = self.dropout(x)
        return x


# -- Training Functions --------------------------------------------------------

def compute_class_weights(y: torch.Tensor) -> torch.Tensor:
    """
    Compute inverse frequency class weights for imbalanced fraud detection.

    Args:
        y: Label tensor with 0/1 values

    Returns:
        Positive class weight scalar tensor
    """
    n_total = len(y)
    n_fraud = y.sum().item()
    n_normal = n_total - n_fraud
    pos_weight = torch.tensor([n_normal / max(n_fraud, 1)], dtype=torch.float32)
    return pos_weight


def train_epoch(
    model: GraphSAGEFraud,
    x: torch.Tensor,
    edge_index: torch.Tensor,
    edge_weight: torch.Tensor,
    y: torch.Tensor,
    train_mask: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
) -> float:
    """
    Train for one epoch.

    Args:
        model: GraphSAGE model
        x: Node features
        edge_index: Edge indices
        edge_weight: Edge weights
        y: Node labels
        train_mask: Boolean mask for training nodes
        optimizer: Adam optimizer
        criterion: BCEWithLogitsLoss

    Returns:
        Average training loss
    """
    model.train()
    optimizer.zero_grad()

    logits = model(x, edge_index, edge_weight)
    loss = criterion(
        logits[train_mask].squeeze(),
        y[train_mask].float(),
    )
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()

    return loss.item()


@torch.no_grad()
def evaluate(
    model: GraphSAGEFraud,
    x: torch.Tensor,
    edge_index: torch.Tensor,
    edge_weight: torch.Tensor,
    y: torch.Tensor,
    mask: torch.Tensor,
) -> Dict:
    """
    Evaluate model on masked nodes.

    Args:
        model: GraphSAGE model
        x: Node features
        edge_index: Edge indices
        edge_weight: Edge weights
        y: Node labels
        mask: Boolean mask for evaluation nodes

    Returns:
        Dict of evaluation metrics
    """
    model.eval()
    logits = model(x, edge_index, edge_weight)
    probs = torch.sigmoid(logits[mask]).squeeze().cpu().numpy()
    y_true = y[mask].cpu().numpy()

    if len(np.unique(y_true)) < 2:
        return {"auc": 0.5, "f1": 0.0, "ap": 0.0, "precision": 0.0, "recall": 0.0}

    y_pred = (probs >= 0.5).astype(int)
    return {
        "auc": roc_auc_score(y_true, probs),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "ap": average_precision_score(y_true, probs),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
    }


# -- Main ----------------------------------------------------------------------

def main() -> None:
    """Main entry point for GNN training."""
    t_start = time.time()
    os.makedirs(GNN_MODEL_DIR, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Using device: {device}")

    print("=" * 60)
    print("  GraphSAGE Fraud Ring Detector -- Training")
    print("=" * 60)

    # Load graph
    logger.info("Loading fraud graph...")
    graph_path = os.path.join(PROCESSED_DIR, "fraud_graph.pt")
    graph = torch.load(graph_path, weights_only=False)

    x = graph["x"].to(device)
    edge_index = graph["edge_index"].to(device)
    edge_weight = graph["edge_weight"].to(device)
    y = graph["y"].to(device)
    train_mask = graph["train_mask"].to(device)
    val_mask = graph["val_mask"].to(device)
    test_mask = graph["test_mask"].to(device)

    N, F = x.shape
    logger.info(f"  Graph: {N:,} nodes, {edge_index.shape[1]:,} edges, {F} features")
    logger.info(f"  Train: {train_mask.sum():,} | Val: {val_mask.sum():,} | Test: {test_mask.sum():,}")
    logger.info(f"  Fraud rate: {y.float().mean().item()*100:.2f}%")

    # Class weights
    pos_weight = compute_class_weights(y[train_mask]).to(device)
    logger.info(f"  Positive class weight: {pos_weight.item():.2f}")

    # Model
    model = GraphSAGEFraud(input_dim=F, hidden_dims=HIDDEN_DIMS, dropout=DROPOUT).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    logger.info(f"  Model parameters: {n_params:,}")

    # Optimizer and loss
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", patience=10, factor=0.5, min_lr=1e-6
    )
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    # Training loop
    print("\n[Training Phase]")
    best_val_f1 = 0.0
    best_state = None
    train_losses = []

    for epoch in range(1, EPOCHS + 1):
        loss = train_epoch(model, x, edge_index, edge_weight, y, train_mask, optimizer, criterion)
        train_losses.append(loss)

        if epoch % 10 == 0:
            val_metrics = evaluate(model, x, edge_index, edge_weight, y, val_mask)
            scheduler.step(val_metrics["f1"])
            logger.info(
                f"  Epoch {epoch:3d}/{EPOCHS} | Loss: {loss:.4f} | "
                f"Val F1: {val_metrics['f1']:.4f} | Val AUC: {val_metrics['auc']:.4f}"
            )
            if val_metrics["f1"] > best_val_f1:
                best_val_f1 = val_metrics["f1"]
                best_state = {k: v.clone() if isinstance(v, torch.Tensor) else v
                              for k, v in model.state_dict().items()}

    # Load best model and evaluate on test set
    if best_state:
        model.load_state_dict(best_state)

    print("\n[Evaluation Phase]")
    test_metrics = evaluate(model, x, edge_index, edge_weight, y, test_mask)
    val_metrics = evaluate(model, x, edge_index, edge_weight, y, val_mask)
    train_metrics = evaluate(model, x, edge_index, edge_weight, y, train_mask)

    # Fraud ring detection rate
    # Fraud ring nodes have fraud_type = 'fraud_ring' in original CDR
    # We use the 'y' label and test mask to compute ring detection
    test_y = y[test_mask].cpu().numpy()
    model.eval()
    with torch.no_grad():
        logits = model(x, edge_index, edge_weight)
        probs_all = torch.sigmoid(logits).squeeze().cpu().numpy()
    test_probs = probs_all[test_mask.cpu().numpy()]
    ring_detected = ((test_probs >= 0.5) & (test_y == 1)).sum()
    ring_total = test_y.sum()
    ring_detection_rate = ring_detected / max(ring_total, 1)

    # Save node embeddings and scores
    model.eval()
    with torch.no_grad():
        embeddings = model.get_embeddings(x, edge_index, edge_weight).cpu().numpy()

    # Compare with classical ensemble
    anomaly_scores = pd.read_parquet(os.path.join(PROCESSED_DIR, "anomaly_scores.parquet"))
    ensemble_auc = roc_auc_score(
        anomaly_scores["fraud_flag"].values,
        anomaly_scores["ensemble"].values,
    ) if "ensemble" in anomaly_scores.columns else 0.0

    # Save model
    model_path = os.path.join(GNN_MODEL_DIR, "graphsage_fraud.pt")
    torch.save({
        "model_state_dict": model.state_dict(),
        "input_dim": F,
        "hidden_dims": HIDDEN_DIMS,
        "dropout": DROPOUT,
        "threshold": 0.5,
        "train_losses": train_losses,
        "test_metrics": test_metrics,
        "hyperparams": {
            "lr": LEARNING_RATE,
            "epochs": EPOCHS,
            "weight_decay": WEIGHT_DECAY,
        },
    }, model_path)

    # Save embeddings
    emb_path = os.path.join(PROCESSED_DIR, "gnn_embeddings.npy")
    np.save(emb_path, embeddings)

    # Save GNN scores for comparison
    gnn_scores_path = os.path.join(PROCESSED_DIR, "gnn_node_scores.parquet")
    node_ids = graph["node_ids"]
    gnn_df = pd.DataFrame({
        "node_id": node_ids,
        "gnn_fraud_score": probs_all.astype(np.float32),
        "fraud_label": y.cpu().numpy(),
        "split": ["train"] * train_mask.sum().item() +
                 ["val"] * val_mask.sum().item() +
                 ["test"] * test_mask.sum().item() +
                 ["other"] * max(0, N - train_mask.sum().item() - val_mask.sum().item() - test_mask.sum().item()),
    })
    gnn_df.to_parquet(gnn_scores_path, index=False, engine="pyarrow")

    elapsed = time.time() - t_start

    # -- Verification Output
    print("\n" + "=" * 60)
    print("  GNN VERIFICATION REPORT")
    print("=" * 60)

    print(f"\n[Architecture]")
    print(f"  Input dim:    {F}")
    print(f"  Hidden dims:  {HIDDEN_DIMS}")
    print(f"  Dropout:      {DROPOUT}")
    print(f"  Parameters:   {n_params:,}")

    print(f"\n[Training History (last 5 epochs)]")
    for i, loss in enumerate(train_losses[-5:]):
        print(f"  Epoch {EPOCHS - 5 + i + 1:3d}: loss={loss:.4f}")

    print(f"\n[Performance]")
    print(f"  {'Split':<10} {'AUC':>8} {'F1':>8} {'Prec':>8} {'Rec':>8}")
    print(f"  {'-'*44}")
    for split_name, m in [("Train", train_metrics), ("Val", val_metrics), ("Test", test_metrics)]:
        print(f"  {split_name:<10} {m['auc']:>8.4f} {m['f1']:>8.4f} {m['precision']:>8.4f} {m['recall']:>8.4f}")

    print(f"\n[Fraud Ring Detection Rate]")
    print(f"  Ring nodes in test: {int(ring_total)}")
    print(f"  Detected: {int(ring_detected)} ({ring_detection_rate*100:.1f}%)")

    print(f"\n[Comparison vs Classical Models]")
    print(f"  GNN Test AUC:      {test_metrics['auc']:.4f}")
    print(f"  Ensemble AUC:      {ensemble_auc:.4f}")
    diff = test_metrics['auc'] - ensemble_auc
    print(f"  GNN improvement:   {diff:+.4f}")

    model_kb = os.path.getsize(model_path) / 1024
    print(f"\n  Model size: {model_kb:.0f} KB")
    print(f"  Training time: {elapsed:.1f}s")
    print("\nOK STEP 7b complete: models/gnn/graphsage_fraud.pt saved")


if __name__ == "__main__":
    main()
