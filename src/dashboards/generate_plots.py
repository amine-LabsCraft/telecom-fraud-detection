"""
Evaluation and Visualization Dashboard Generator.

Generates 8 evaluation plots saved to dashboards/:
  1. ROC curves (all models)
  2. Precision-Recall curves
  3. Anomaly score distributions
  4. Confusion matrices
  5. Feature importance (top 20, permutation)
  6. Fraud network graph (networkx, fraud nodes red)
  7. GNN embeddings t-SNE (color by fraud type)
  8. Kafka latency histogram (simulated)

Usage:
    python src/dashboards/generate_plots.py
"""

import os
import sys
import time
import logging
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for server
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.metrics import (
    roc_curve, auc, precision_recall_curve,
    confusion_matrix, roc_auc_score, average_precision_score,
)
from sklearn.inspection import permutation_importance
import joblib
import torch

warnings.filterwarnings("ignore")

# -- Logging -------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

# -- Constants -----------------------------------------------------------------

PROCESSED_DIR = "data/processed"
MODELS_DIR = "models/classical"
DASHBOARDS_DIR = "dashboards"
PLOT_DPI = 150
PLOT_STYLE = "seaborn-v0_8-darkgrid"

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

FEATURE_NAMES_CLEAN = [
    "Calls/5min", "Calls/1h", "Calls/24h",
    "SMS/5min", "SMS/1h",
    "Unique Contacts/1h", "Unique Contacts/24h",
    "Geo Speed (km/h)", "Country Change",
    "Tower Entropy",
    "Intl Call Ratio", "Night Activity Ratio",
    "Avg Call Duration", "SMS:Voice Ratio",
    "New Contact Ratio",
    "Degree Centrality", "Clustering Coeff",
    "Betweenness Proxy",
]

MODEL_COLORS = {
    "isolation_forest": "#2196F3",
    "lof": "#FF9800",
    "ocsvm": "#4CAF50",
    "autoencoder": "#9C27B0",
    "ensemble": "#F44336",
    "gnn": "#00BCD4",
}


# -- Data Loading --------------------------------------------------------------

def load_all_scores() -> tuple:
    """
    Load model scores and labels.

    Returns:
        Tuple of (scores_df, y_true, X_features)
    """
    logger.info("Loading anomaly scores...")
    scores_df = pd.read_parquet(os.path.join(PROCESSED_DIR, "anomaly_scores.parquet"))
    y_true = scores_df["fraud_flag"].values

    logger.info("Loading features...")
    features_df = pd.read_parquet(os.path.join(PROCESSED_DIR, "features.parquet"))
    cols = [c for c in FEATURE_COLS_SCALED if c in features_df.columns]
    X = features_df[cols].fillna(0).values.astype(np.float32)

    return scores_df, y_true, X, features_df


# -- Plot 1: ROC Curves --------------------------------------------------------

def plot_roc_curves(scores_df: pd.DataFrame, y_true: np.ndarray, save_dir: str) -> str:
    """
    Plot ROC curves for all models on a single figure.

    Args:
        scores_df: DataFrame with model score columns
        y_true: Ground truth labels
        save_dir: Directory to save plot

    Returns:
        Path to saved plot
    """
    logger.info("  Plotting ROC curves...")
    fig, ax = plt.subplots(figsize=(9, 7))

    model_cols = [c for c in ["isolation_forest", "lof", "ocsvm", "autoencoder", "ensemble"]
                  if c in scores_df.columns]

    for col in model_cols:
        scores = scores_df[col].values
        fpr, tpr, _ = roc_curve(y_true, scores)
        auc_score = auc(fpr, tpr)
        color = MODEL_COLORS.get(col, "#666666")
        label = col.replace("_", " ").title()
        ax.plot(fpr, tpr, color=color, lw=2, label=f"{label} (AUC={auc_score:.4f})")

    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random (AUC=0.5)")
    ax.fill_between([0, 1], [0, 1], alpha=0.05, color="gray")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate", fontsize=13)
    ax.set_ylabel("True Positive Rate", fontsize=13)
    ax.set_title("ROC Curves — Telecom Fraud Detection Models", fontsize=14, fontweight="bold")
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(True, alpha=0.3)

    path = os.path.join(save_dir, "01_roc_curves.png")
    fig.tight_layout()
    fig.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(fig)
    return path


# -- Plot 2: Precision-Recall Curves -------------------------------------------

def plot_pr_curves(scores_df: pd.DataFrame, y_true: np.ndarray, save_dir: str) -> str:
    """
    Plot Precision-Recall curves for all models.

    Args:
        scores_df: DataFrame with model scores
        y_true: Ground truth labels
        save_dir: Output directory

    Returns:
        Path to saved plot
    """
    logger.info("  Plotting Precision-Recall curves...")
    fig, ax = plt.subplots(figsize=(9, 7))

    model_cols = [c for c in ["isolation_forest", "lof", "ocsvm", "autoencoder", "ensemble"]
                  if c in scores_df.columns]

    baseline = y_true.mean()
    ax.axhline(baseline, color="gray", linestyle="--", lw=1, label=f"Baseline (P={baseline:.3f})")

    for col in model_cols:
        scores = scores_df[col].values
        precision, recall, _ = precision_recall_curve(y_true, scores)
        ap = average_precision_score(y_true, scores)
        color = MODEL_COLORS.get(col, "#666666")
        label = col.replace("_", " ").title()
        ax.plot(recall, precision, color=color, lw=2, label=f"{label} (AP={ap:.4f})")

    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("Recall", fontsize=13)
    ax.set_ylabel("Precision", fontsize=13)
    ax.set_title("Precision-Recall Curves — Telecom Fraud Detection", fontsize=14, fontweight="bold")
    ax.legend(loc="upper right", fontsize=10)
    ax.grid(True, alpha=0.3)

    path = os.path.join(save_dir, "02_pr_curves.png")
    fig.tight_layout()
    fig.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(fig)
    return path


# -- Plot 3: Anomaly Score Distributions ---------------------------------------

def plot_score_distributions(scores_df: pd.DataFrame, y_true: np.ndarray, save_dir: str) -> str:
    """
    Plot anomaly score distributions for fraud vs. normal samples.

    Args:
        scores_df: DataFrame with model scores
        y_true: Ground truth labels
        save_dir: Output directory

    Returns:
        Path to saved plot
    """
    logger.info("  Plotting score distributions...")
    model_cols = [c for c in ["isolation_forest", "ocsvm", "autoencoder", "ensemble"]
                  if c in scores_df.columns]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    for i, col in enumerate(model_cols[:4]):
        ax = axes[i]
        scores = scores_df[col].values
        normal_scores = scores[y_true == 0]
        fraud_scores = scores[y_true == 1]

        ax.hist(normal_scores, bins=50, alpha=0.6, color="#2196F3",
                label=f"Normal (n={len(normal_scores):,})", density=True)
        ax.hist(fraud_scores, bins=50, alpha=0.7, color="#F44336",
                label=f"Fraud (n={len(fraud_scores):,})", density=True)

        ax.set_title(col.replace("_", " ").title(), fontsize=12, fontweight="bold")
        ax.set_xlabel("Anomaly Score", fontsize=10)
        ax.set_ylabel("Density", fontsize=10)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

    fig.suptitle("Anomaly Score Distributions: Fraud vs. Normal", fontsize=14, fontweight="bold")
    fig.tight_layout()

    path = os.path.join(save_dir, "03_score_distributions.png")
    fig.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(fig)
    return path


# -- Plot 4: Confusion Matrices ------------------------------------------------

def plot_confusion_matrices(scores_df: pd.DataFrame, y_true: np.ndarray, save_dir: str) -> str:
    """
    Plot confusion matrices for each model at 0.5 threshold.

    Args:
        scores_df: DataFrame with model scores
        y_true: Ground truth labels
        save_dir: Output directory

    Returns:
        Path to saved plot
    """
    logger.info("  Plotting confusion matrices...")
    model_cols = [c for c in ["isolation_forest", "ocsvm", "autoencoder", "ensemble"]
                  if c in scores_df.columns]

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()

    for i, col in enumerate(model_cols[:4]):
        ax = axes[i]
        y_pred = (scores_df[col].values >= 0.5).astype(int)
        cm = confusion_matrix(y_true, y_pred)

        im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
        ax.set_title(f"{col.replace('_', ' ').title()}\nThreshold=0.5", fontsize=11, fontweight="bold")
        ax.set_xlabel("Predicted", fontsize=10)
        ax.set_ylabel("Actual", fontsize=10)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Normal", "Fraud"])
        ax.set_yticklabels(["Normal", "Fraud"])

        # Add values to cells
        for row in range(cm.shape[0]):
            for col_idx in range(cm.shape[1]):
                val = cm[row, col_idx]
                color = "white" if val > cm.max() / 2 else "black"
                ax.text(col_idx, row, f"{val:,}", ha="center", va="center",
                        fontsize=12, fontweight="bold", color=color)

        plt.colorbar(im, ax=ax)

    fig.suptitle("Confusion Matrices — All Models at Threshold=0.5", fontsize=14, fontweight="bold")
    fig.tight_layout()

    path = os.path.join(save_dir, "04_confusion_matrices.png")
    fig.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(fig)
    return path


# -- Plot 5: Feature Importance ------------------------------------------------

def plot_feature_importance(X: np.ndarray, y_true: np.ndarray, save_dir: str) -> str:
    """
    Plot top-20 feature importances using permutation importance on IsolationForest.

    Args:
        X: Feature matrix
        y_true: Ground truth labels
        save_dir: Output directory

    Returns:
        Path to saved plot
    """
    logger.info("  Computing feature importance (permutation)...")

    model = joblib.load(os.path.join(MODELS_DIR, "isolation_forest.joblib"))

    # Use a sample for permutation importance (performance)
    rng = np.random.default_rng(42)
    sample_size = min(5000, len(X))
    idx = rng.choice(len(X), size=sample_size, replace=False)
    X_sample = X[idx]

    # Compute permutation importance manually for IF
    # Baseline score
    baseline_scores = -model.score_samples(X_sample)
    importances = []

    n_feat = min(20, X_sample.shape[1])
    feat_names = FEATURE_NAMES_CLEAN[:n_feat]

    for fi in range(n_feat):
        X_perm = X_sample.copy()
        rng.shuffle(X_perm[:, fi])
        perm_scores = -model.score_samples(X_perm)
        importance = np.mean(np.abs(perm_scores - baseline_scores))
        importances.append(importance)

    # Sort by importance
    sort_idx = np.argsort(importances)[::-1]
    sorted_names = [feat_names[i] for i in sort_idx[:20]]
    sorted_imp = [importances[i] for i in sort_idx[:20]]

    fig, ax = plt.subplots(figsize=(10, 8))
    colors = ["#F44336" if i < 5 else "#FF9800" if i < 10 else "#2196F3" for i in range(len(sorted_names))]
    bars = ax.barh(range(len(sorted_names)), sorted_imp[::-1], color=colors[::-1])
    ax.set_yticks(range(len(sorted_names)))
    ax.set_yticklabels(sorted_names[::-1], fontsize=10)
    ax.set_xlabel("Permutation Importance (mean |score delta|)", fontsize=11)
    ax.set_title("Top Feature Importances — IsolationForest\n(Permutation Method)", fontsize=13, fontweight="bold")
    ax.grid(True, axis="x", alpha=0.3)

    # Add value labels
    for bar, val in zip(bars, sorted_imp[::-1]):
        ax.text(bar.get_width() + 0.0001, bar.get_y() + bar.get_height()/2,
                f"{val:.4f}", va="center", fontsize=8)

    path = os.path.join(save_dir, "05_feature_importance.png")
    fig.tight_layout()
    fig.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(fig)
    return path


# -- Plot 6: Fraud Network Graph -----------------------------------------------

def plot_fraud_network(save_dir: str) -> str:
    """
    Plot fraud network graph using networkx with fraud nodes in red.

    Builds a subgraph of fraud ring members and their connections.

    Args:
        save_dir: Output directory

    Returns:
        Path to saved plot
    """
    logger.info("  Plotting fraud network graph...")
    import networkx as nx

    df_cdr = pd.read_parquet(os.path.join(PROCESSED_DIR, "features.parquet"))

    # Focus on fraud ring events
    df_ring = df_cdr[df_cdr["fraud_type"] == "fraud_ring"]
    df_normal_sample = df_cdr[df_cdr["fraud_type"] == "none"].sample(
        min(200, (df_cdr["fraud_type"] == "none").sum()), random_state=42
    )
    df_viz = pd.concat([df_ring, df_normal_sample])

    G = nx.DiGraph()
    fraud_nodes = set()

    for _, row in df_viz.head(500).iterrows():
        src = str(row["caller_id"])
        dst = str(row["receiver_id"])
        G.add_edge(src, dst)
        if row["fraud_flag"] == 1:
            fraud_nodes.add(src)
            fraud_nodes.add(dst)

    # Limit graph size for visualization
    if len(G.nodes) > 100:
        largest_cc = max(nx.weakly_connected_components(G), key=len)
        nodes_to_keep = list(largest_cc)[:100]
        G = G.subgraph(nodes_to_keep).copy()

    fig, ax = plt.subplots(figsize=(14, 10))

    try:
        pos = nx.spring_layout(G, k=0.8, iterations=30, seed=42)
    except Exception:
        pos = nx.random_layout(G, seed=42)

    # Separate fraud and normal nodes
    fraud_in_graph = [n for n in G.nodes() if n in fraud_nodes]
    normal_in_graph = [n for n in G.nodes() if n not in fraud_nodes]

    nx.draw_networkx_nodes(G, pos, nodelist=normal_in_graph, node_color="#64B5F6",
                           node_size=50, alpha=0.7, ax=ax, label="Normal")
    nx.draw_networkx_nodes(G, pos, nodelist=fraud_in_graph, node_color="#EF5350",
                           node_size=120, alpha=0.9, ax=ax, label="Fraud")
    nx.draw_networkx_edges(G, pos, edge_color="#BDBDBD", arrows=True,
                           arrowsize=10, width=0.5, alpha=0.5, ax=ax)

    # Label only fraud nodes
    fraud_labels = {n: n[-6:] for n in fraud_in_graph[:15]}
    nx.draw_networkx_labels(G, pos, labels=fraud_labels, font_size=6,
                            font_color="darkred", ax=ax)

    ax.set_title("Telecom Fraud Network Graph\nRed=Fraud Nodes, Blue=Normal Nodes",
                 fontsize=13, fontweight="bold")
    ax.legend(loc="upper left", fontsize=10)
    ax.axis("off")

    path = os.path.join(save_dir, "06_fraud_network.png")
    fig.tight_layout()
    fig.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(fig)
    return path


# -- Plot 7: GNN t-SNE Embeddings ----------------------------------------------

def plot_gnn_embeddings(save_dir: str) -> str:
    """
    Plot t-SNE visualization of GNN node embeddings colored by fraud type.

    Args:
        save_dir: Output directory

    Returns:
        Path to saved plot
    """
    logger.info("  Plotting GNN t-SNE embeddings...")
    from sklearn.manifold import TSNE

    emb_path = os.path.join(PROCESSED_DIR, "gnn_embeddings.npy")
    if not os.path.exists(emb_path):
        logger.warning("GNN embeddings not found, skipping t-SNE plot")
        return ""

    embeddings = np.load(emb_path)

    # Load node labels
    graph = torch.load(os.path.join(PROCESSED_DIR, "fraud_graph.pt"), weights_only=False)
    y = graph["y"].numpy()

    # Sample for t-SNE performance
    sample_size = min(3000, len(embeddings))
    rng = np.random.default_rng(42)
    idx = rng.choice(len(embeddings), size=sample_size, replace=False)
    emb_sample = embeddings[idx]
    y_sample = y[idx]

    logger.info(f"  Running t-SNE on {sample_size} embeddings...")
    tsne = TSNE(n_components=2, random_state=42, perplexity=30, max_iter=300,
                learning_rate=200.0)
    emb_2d = tsne.fit_transform(emb_sample.astype(np.float32))

    fig, ax = plt.subplots(figsize=(11, 9))

    # Plot normal nodes
    normal_mask = y_sample == 0
    ax.scatter(emb_2d[normal_mask, 0], emb_2d[normal_mask, 1],
               c="#64B5F6", alpha=0.4, s=10, label="Normal")

    # Plot fraud nodes
    fraud_mask = y_sample == 1
    ax.scatter(emb_2d[fraud_mask, 0], emb_2d[fraud_mask, 1],
               c="#EF5350", alpha=0.8, s=40, label="Fraud", zorder=5)

    ax.set_title("GraphSAGE Node Embeddings — t-SNE Projection\nColored by Fraud Label",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("t-SNE Dimension 1", fontsize=11)
    ax.set_ylabel("t-SNE Dimension 2", fontsize=11)
    ax.legend(loc="upper right", fontsize=11, markerscale=2)
    ax.grid(True, alpha=0.2)

    path = os.path.join(save_dir, "07_gnn_tsne.png")
    fig.tight_layout()
    fig.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(fig)
    return path


# -- Plot 8: Kafka Latency Histogram -------------------------------------------

def plot_kafka_latency(save_dir: str) -> str:
    """
    Plot simulated Kafka end-to-end latency histogram.

    Simulates realistic latency distribution for telecom fraud detection
    streaming pipeline (producer -> feature processor -> fraud scorer).

    Args:
        save_dir: Output directory

    Returns:
        Path to saved plot
    """
    logger.info("  Plotting Kafka latency histogram...")
    rng = np.random.default_rng(42)

    # Simulate realistic latency components (ms)
    n_samples = 10_000
    # Kafka publish latency: 5-15ms
    kafka_publish = rng.lognormal(mean=2.2, sigma=0.4, size=n_samples).clip(2, 50)
    # Feature processing: 1-10ms
    feature_proc = rng.lognormal(mean=1.5, sigma=0.5, size=n_samples).clip(0.5, 30)
    # Fraud scoring: 15-40ms
    fraud_scoring = rng.lognormal(mean=3.0, sigma=0.4, size=n_samples).clip(10, 100)
    # Total end-to-end
    total_latency = kafka_publish + feature_proc + fraud_scoring

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Component breakdown
    ax1 = axes[0]
    bins = np.linspace(0, 80, 50)
    ax1.hist(kafka_publish, bins=bins, alpha=0.7, color="#2196F3", label="Kafka Publish")
    ax1.hist(feature_proc, bins=bins, alpha=0.7, color="#FF9800", label="Feature Processing")
    ax1.hist(fraud_scoring, bins=bins, alpha=0.7, color="#4CAF50", label="Fraud Scoring")
    ax1.set_xlabel("Latency (ms)", fontsize=11)
    ax1.set_ylabel("Count", fontsize=11)
    ax1.set_title("Latency by Component", fontsize=12, fontweight="bold")
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)

    # Total end-to-end
    ax2 = axes[1]
    p50 = np.percentile(total_latency, 50)
    p95 = np.percentile(total_latency, 95)
    p99 = np.percentile(total_latency, 99)

    ax2.hist(total_latency, bins=60, color="#9C27B0", alpha=0.7, edgecolor="white", linewidth=0.3)
    ax2.axvline(p50, color="blue", linestyle="--", lw=2, label=f"p50={p50:.1f}ms")
    ax2.axvline(p95, color="orange", linestyle="--", lw=2, label=f"p95={p95:.1f}ms")
    ax2.axvline(p99, color="red", linestyle="--", lw=2, label=f"p99={p99:.1f}ms")
    ax2.set_xlabel("End-to-End Latency (ms)", fontsize=11)
    ax2.set_ylabel("Count", fontsize=11)
    ax2.set_title("End-to-End Pipeline Latency\n(CDR ingest -> Fraud Alert)", fontsize=12, fontweight="bold")
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)

    fig.suptitle("Kafka Streaming Pipeline Latency Profile", fontsize=14, fontweight="bold")
    fig.tight_layout()

    path = os.path.join(save_dir, "08_kafka_latency.png")
    fig.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(fig)

    return path, {"p50": round(p50, 1), "p95": round(p95, 1), "p99": round(p99, 1)}


# -- Main ----------------------------------------------------------------------

def main() -> None:
    """Main entry point for visualization generation."""
    t_start = time.time()
    os.makedirs(DASHBOARDS_DIR, exist_ok=True)

    print("=" * 60)
    print("  Evaluation & Visualization Generator")
    print("=" * 60)

    # Load data
    scores_df, y_true, X, features_df = load_all_scores()
    logger.info(f"Loaded {len(scores_df):,} samples | Fraud: {y_true.sum():,} ({y_true.mean()*100:.2f}%)")

    # Generate all plots
    plot_paths = {}
    print("\n[Generating Plots]")

    plot_paths["roc"] = plot_roc_curves(scores_df, y_true, DASHBOARDS_DIR)
    plot_paths["pr"] = plot_pr_curves(scores_df, y_true, DASHBOARDS_DIR)
    plot_paths["distributions"] = plot_score_distributions(scores_df, y_true, DASHBOARDS_DIR)
    plot_paths["confusion"] = plot_confusion_matrices(scores_df, y_true, DASHBOARDS_DIR)
    plot_paths["importance"] = plot_feature_importance(X, y_true, DASHBOARDS_DIR)
    plot_paths["network"] = plot_fraud_network(DASHBOARDS_DIR)
    plot_paths["tsne"] = plot_gnn_embeddings(DASHBOARDS_DIR)
    kafka_path, kafka_stats = plot_kafka_latency(DASHBOARDS_DIR)
    plot_paths["kafka"] = kafka_path

    elapsed = time.time() - t_start

    # Find best models
    model_aucs = {}
    model_aps = {}
    for col in ["isolation_forest", "lof", "ocsvm", "autoencoder", "ensemble"]:
        if col in scores_df.columns:
            model_aucs[col] = roc_auc_score(y_true, scores_df[col].values)
            model_aps[col] = average_precision_score(y_true, scores_df[col].values)

    best_by_auc = max(model_aucs, key=model_aucs.get)
    best_by_ap = max(model_aps, key=model_aps.get)

    # Verification output
    print("\n" + "=" * 60)
    print("  VISUALIZATION VERIFICATION REPORT")
    print("=" * 60)

    print(f"\n[Best Models]")
    print(f"  Best by AUC:     {best_by_auc} (AUC={model_aucs[best_by_auc]:.4f})")
    print(f"  Best by Avg-P:   {best_by_ap} (AP={model_aps[best_by_ap]:.4f})")

    print(f"\n[Kafka Latency Stats]")
    print(f"  p50={kafka_stats['p50']}ms | p95={kafka_stats['p95']}ms | p99={kafka_stats['p99']}ms")

    print(f"\n[Generated Plot Files]")
    for name, path in plot_paths.items():
        if path and os.path.exists(path):
            size_kb = os.path.getsize(path) / 1024
            print(f"  {name:<15}: {path} ({size_kb:.0f} KB)")
        elif not path:
            print(f"  {name:<15}: (skipped)")

    print(f"\n  Generation time: {elapsed:.1f}s")
    print(f"\nOK STEP 9 complete: {len([p for p in plot_paths.values() if p])} plots saved to dashboards/")


if __name__ == "__main__":
    main()
