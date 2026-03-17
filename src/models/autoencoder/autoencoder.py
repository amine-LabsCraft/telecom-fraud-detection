"""
PyTorch Autoencoder for Telecom Fraud Anomaly Detection.

Architecture:
  Encoder: input_dim -> 64 -> 32 -> 16
  Decoder: 16 -> 32 -> 64 -> input_dim

Loss: MSE reconstruction error
Optimizer: Adam lr=1e-3, epochs=50, batch=256
Threshold: 95th percentile on train reconstruction errors

Usage:
    python src/models/autoencoder/autoencoder.py
"""

import os
import sys
import time
import logging
from typing import Tuple, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
import joblib

# -- Logging -------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

# -- Constants -----------------------------------------------------------------

PROCESSED_DIR = "data/processed"
MODEL_DIR = "models/autoencoder"

FEATURE_COLS_SCALED = [
    "calls_last_5min_scaled", "calls_last_hour_scaled", "calls_last_24h_scaled",
    "sms_last_5min_scaled", "sms_last_hour_scaled",
    "unique_contacts_1h_scaled", "unique_contacts_24h_scaled",
    "geo_movement_speed_kmh_scaled", "country_change_flag_scaled",
    "cell_tower_entropy_scaled",
    "international_call_ratio_scaled", "night_activity_ratio_scaled",
    "avg_call_duration_sec_scaled", "sms_to_voice_ratio_scaled",
    "new_contact_ratio_scaled",
    "degree_centrality_scaled", "clustering_coefficient_scaled",
    "betweenness_proxy_scaled",
]

# Hyperparameters
LEARNING_RATE = 1e-3
EPOCHS = 50
BATCH_SIZE = 256
THRESHOLD_PERCENTILE = 95


# -- Model Architecture --------------------------------------------------------

class FraudAutoencoder(nn.Module):
    """
    Autoencoder for anomaly detection in telecom fraud.

    Encoder compresses input to a 16-dimensional latent representation.
    Decoder reconstructs the input from the latent space.
    High reconstruction error indicates anomalous (potentially fraudulent) input.

    Architecture:
        Encoder: input_dim -> 64 -> 32 -> 16
        Decoder: 16 -> 32 -> 64 -> input_dim
        Activation: ReLU (hidden), identity (output)
        Batch normalization after each encoder/decoder layer

    Args:
        input_dim: Number of input features
    """

    def __init__(self, input_dim: int) -> None:
        super(FraudAutoencoder, self).__init__()

        self.input_dim = input_dim

        # Encoder
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(32, 16),
            nn.ReLU(),
        )

        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(16, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(32, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, input_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass: encode then decode input.

        Args:
            x: Input tensor of shape (batch_size, input_dim)

        Returns:
            Reconstructed tensor of shape (batch_size, input_dim)
        """
        latent = self.encoder(x)
        reconstructed = self.decoder(latent)
        return reconstructed

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """
        Encode input to latent space.

        Args:
            x: Input tensor of shape (batch_size, input_dim)

        Returns:
            Latent tensor of shape (batch_size, 16)
        """
        return self.encoder(x)

    def reconstruction_error(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute per-sample MSE reconstruction error.

        Args:
            x: Input tensor of shape (batch_size, input_dim)

        Returns:
            Per-sample MSE error tensor of shape (batch_size,)
        """
        x_hat = self.forward(x)
        return torch.mean((x - x_hat) ** 2, dim=1)


# -- Training ------------------------------------------------------------------

def train_autoencoder(
    model: FraudAutoencoder,
    X_train: np.ndarray,
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
    lr: float = LEARNING_RATE,
    device: str = "cpu",
) -> Tuple[FraudAutoencoder, list]:
    """
    Train the autoencoder on normal samples.

    Args:
        model: FraudAutoencoder instance
        X_train: Training feature matrix (normal samples only)
        epochs: Number of training epochs
        batch_size: Mini-batch size
        lr: Adam learning rate
        device: Device to train on ('cpu' or 'cuda')

    Returns:
        Tuple of (trained model, loss history list)
    """
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    criterion = nn.MSELoss()

    X_tensor = torch.FloatTensor(X_train).to(device)
    dataset = TensorDataset(X_tensor)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)

    loss_history = []
    model.train()

    for epoch in range(epochs):
        epoch_losses = []
        for (batch_x,) in loader:
            optimizer.zero_grad()
            x_hat = model(batch_x)
            loss = criterion(x_hat, batch_x)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            epoch_losses.append(loss.item())

        scheduler.step()
        avg_loss = np.mean(epoch_losses)
        loss_history.append(avg_loss)

        if (epoch + 1) % 10 == 0:
            logger.info(f"    Epoch {epoch+1:3d}/{epochs} | Loss: {avg_loss:.6f} | LR: {scheduler.get_last_lr()[0]:.6f}")

    return model, loss_history


# -- Threshold Computation -----------------------------------------------------

def compute_threshold(
    model: FraudAutoencoder,
    X_train: np.ndarray,
    percentile: int = THRESHOLD_PERCENTILE,
    device: str = "cpu",
) -> float:
    """
    Compute anomaly detection threshold at given percentile of train errors.

    Args:
        model: Trained FraudAutoencoder
        X_train: Training feature matrix (normal samples)
        percentile: Percentile of reconstruction errors to use as threshold
        device: Compute device

    Returns:
        Threshold value as float
    """
    model.eval()
    model = model.to(device)
    X_tensor = torch.FloatTensor(X_train).to(device)

    with torch.no_grad():
        errors = model.reconstruction_error(X_tensor)

    errors_np = errors.cpu().numpy()
    threshold = float(np.percentile(errors_np, percentile))
    return threshold


# -- Inference -----------------------------------------------------------------

def score_samples(
    model: FraudAutoencoder,
    X: np.ndarray,
    device: str = "cpu",
    batch_size: int = 1024,
) -> np.ndarray:
    """
    Score samples using reconstruction error.

    Args:
        model: Trained FraudAutoencoder
        X: Feature matrix to score
        device: Compute device
        batch_size: Batch size for inference

    Returns:
        Array of per-sample reconstruction errors
    """
    model.eval()
    model = model.to(device)
    all_errors = []

    X_tensor = torch.FloatTensor(X).to(device)
    dataset = TensorDataset(X_tensor)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    with torch.no_grad():
        for (batch_x,) in loader:
            errors = model.reconstruction_error(batch_x)
            all_errors.append(errors.cpu().numpy())

    return np.concatenate(all_errors).astype(np.float32)


# -- Data Loading --------------------------------------------------------------

def load_features() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Load scaled CDR features for autoencoder training.

    Returns:
        Tuple of (X_train_normal, X_all, y_all)
    """
    logger.info("Loading features...")
    df = pd.read_parquet(os.path.join(PROCESSED_DIR, "features.parquet"))

    cols_present = [c for c in FEATURE_COLS_SCALED if c in df.columns]
    X = df[cols_present].values.astype(np.float32)
    y = df["fraud_flag"].values.astype(int)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    normal_mask = y == 0
    X_train = X[normal_mask]

    logger.info(f"  Total: {len(X):,} | Train (normal): {len(X_train):,} | Fraud: {(~normal_mask).sum():,}")
    return X_train, X, y


# -- Main ----------------------------------------------------------------------

def main() -> None:
    """Main entry point for autoencoder training."""
    t_start = time.time()
    os.makedirs(MODEL_DIR, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Using device: {device}")

    print("=" * 60)
    print("  Autoencoder Training -- Telecom Fraud Detection")
    print("=" * 60)

    # Load data
    X_train, X_all, y_all = load_features()
    input_dim = X_train.shape[1]
    logger.info(f"  Input dimension: {input_dim}")

    # Initialize model
    model = FraudAutoencoder(input_dim=input_dim)
    n_params = sum(p.numel() for p in model.parameters())
    logger.info(f"  Model parameters: {n_params:,}")

    # Train
    print("\n[Training Phase]")
    logger.info(f"  Training for {EPOCHS} epochs on {len(X_train):,} normal samples...")
    model, loss_history = train_autoencoder(model, X_train, device=device)

    # Compute threshold
    threshold = compute_threshold(model, X_train, THRESHOLD_PERCENTILE, device)
    logger.info(f"  Anomaly threshold (p{THRESHOLD_PERCENTILE}): {threshold:.6f}")

    # Score all samples
    print("\n[Scoring Phase]")
    errors = score_samples(model, X_all, device)
    # Normalize to [0, 1] using threshold as reference
    errors_normalized = np.clip(errors / (threshold * 3 + 1e-8), 0, 1).astype(np.float32)

    # Evaluate
    y_pred = (errors >= threshold).astype(int)
    auc = roc_auc_score(y_all, errors) if len(np.unique(y_all)) > 1 else 0.0
    ap = average_precision_score(y_all, errors) if len(np.unique(y_all)) > 1 else 0.0
    f1 = f1_score(y_all, y_pred, zero_division=0)

    # Save model
    model_path = os.path.join(MODEL_DIR, "autoencoder.pt")
    torch.save({
        "model_state_dict": model.state_dict(),
        "input_dim": input_dim,
        "threshold": threshold,
        "feature_cols": FEATURE_COLS_SCALED,
        "loss_history": loss_history,
        "hyperparams": {
            "lr": LEARNING_RATE,
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "threshold_percentile": THRESHOLD_PERCENTILE,
        },
    }, model_path)
    logger.info(f"  Model saved: {model_path}")

    # Save scores
    scores_df = pd.read_parquet(os.path.join(PROCESSED_DIR, "anomaly_scores.parquet"))
    scores_df["autoencoder"] = errors_normalized
    scores_df.to_parquet(os.path.join(PROCESSED_DIR, "anomaly_scores.parquet"), index=False, engine="pyarrow")

    elapsed = time.time() - t_start

    # -- Verification Output
    print("\n" + "=" * 60)
    print("  AUTOENCODER VERIFICATION REPORT")
    print("=" * 60)

    print(f"\n[Architecture]")
    print(f"  Input dim: {input_dim}")
    print(f"  Encoder: {input_dim} -> 64 -> 32 -> 16")
    print(f"  Decoder: 16 -> 32 -> 64 -> {input_dim}")
    print(f"  Parameters: {n_params:,}")
    print(f"  Device: {device}")

    print(f"\n[Training Loss (last 5 epochs)]")
    for i, loss in enumerate(loss_history[-5:]):
        epoch_num = EPOCHS - 5 + i + 1
        print(f"  Epoch {epoch_num:3d}: {loss:.6f}")

    print(f"\n[Threshold]")
    print(f"  P{THRESHOLD_PERCENTILE} reconstruction error: {threshold:.6f}")
    print(f"  Fraud alert rate: {y_pred.mean()*100:.2f}%")

    print(f"\n[Performance]")
    print(f"  AUC-ROC:          {auc:.4f}")
    print(f"  Avg Precision:    {ap:.4f}")
    print(f"  F1 (at p{THRESHOLD_PERCENTILE} thresh): {f1:.4f}")

    print(f"\n[Error Distribution]")
    print(f"  Normal samples:  mean={errors[y_all==0].mean():.6f} | std={errors[y_all==0].std():.6f}")
    print(f"  Fraud samples:   mean={errors[y_all==1].mean():.6f} | std={errors[y_all==1].std():.6f}")

    model_size_kb = os.path.getsize(model_path) / 1024
    print(f"\n  Model size: {model_size_kb:.0f} KB")
    print(f"  Training time: {elapsed:.1f}s")
    print("\nOK STEP 6 complete: models/autoencoder/autoencoder.pt saved")


if __name__ == "__main__":
    main()
