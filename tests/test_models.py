"""
Tests for ML models (Classical + Autoencoder).

Verifies:
- Model file existence after training
- Score output shapes and ranges
- Autoencoder reconstruction error behavior
- Ensemble score computation
- Threshold-based classification
"""

import sys
import os
import pytest
import numpy as np
import joblib

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


# ---------------------------------------------------------------------------
# Classical Models Tests
# ---------------------------------------------------------------------------

class TestClassicalModels:
    """Tests for IsolationForest, LOF, OneClassSVM model artifacts."""

    MODEL_DIR = "models/classical"

    def test_isolation_forest_exists(self) -> None:
        path = os.path.join(self.MODEL_DIR, "isolation_forest.joblib")
        assert os.path.exists(path), f"Model not found: {path}"

    def test_lof_exists(self) -> None:
        path = os.path.join(self.MODEL_DIR, "lof.joblib")
        assert os.path.exists(path), f"Model not found: {path}"

    def test_ocsvm_exists(self) -> None:
        path = os.path.join(self.MODEL_DIR, "ocsvm.joblib")
        assert os.path.exists(path), f"Model not found: {path}"

    def test_scaler_exists(self) -> None:
        path = os.path.join(self.MODEL_DIR, "scaler_cdr.joblib")
        assert os.path.exists(path), f"Scaler not found: {path}"

    def test_isolation_forest_loadable(self) -> None:
        model = joblib.load(os.path.join(self.MODEL_DIR, "isolation_forest.joblib"))
        assert hasattr(model, "score_samples"), "IF should have score_samples method"

    def test_lof_loadable(self) -> None:
        model = joblib.load(os.path.join(self.MODEL_DIR, "lof.joblib"))
        assert hasattr(model, "score_samples"), "LOF should have score_samples method"

    def test_ocsvm_loadable(self) -> None:
        model = joblib.load(os.path.join(self.MODEL_DIR, "ocsvm.joblib"))
        assert hasattr(model, "score_samples"), "OCSVM should have score_samples method"

    def test_isolation_forest_inference(self) -> None:
        model = joblib.load(os.path.join(self.MODEL_DIR, "isolation_forest.joblib"))
        scaler = joblib.load(os.path.join(self.MODEL_DIR, "scaler_cdr.joblib"))
        X_raw = np.random.randn(10, scaler.n_features_in_)
        X_scaled = scaler.transform(X_raw)
        scores = model.score_samples(X_scaled)
        assert len(scores) == 10
        assert not np.isnan(scores).any()

    def test_scaler_transform_shape(self) -> None:
        scaler = joblib.load(os.path.join(self.MODEL_DIR, "scaler_cdr.joblib"))
        n_features = scaler.n_features_in_
        X = np.random.randn(5, n_features)
        X_scaled = scaler.transform(X)
        assert X_scaled.shape == (5, n_features)


class TestEnsembleScores:
    """Tests for ensemble score computation from train_classical.py."""

    @pytest.fixture(scope="class")
    def models(self):
        model_dir = "models/classical"
        if not os.path.exists(os.path.join(model_dir, "isolation_forest.joblib")):
            pytest.skip("Models not trained yet")
        return {
            "if": joblib.load(os.path.join(model_dir, "isolation_forest.joblib")),
            "lof": joblib.load(os.path.join(model_dir, "lof.joblib")),
            "ocsvm": joblib.load(os.path.join(model_dir, "ocsvm.joblib")),
            "scaler": joblib.load(os.path.join(model_dir, "scaler_cdr.joblib")),
        }

    def test_all_scores_in_range(self, models) -> None:
        from sklearn.preprocessing import MinMaxScaler
        scaler = models["scaler"]
        X_raw = np.random.randn(20, scaler.n_features_in_)
        X = scaler.transform(X_raw)

        raw_if = -models["if"].score_samples(X)
        raw_lof = -models["lof"].score_samples(X)
        raw_ocsvm = -models["ocsvm"].score_samples(X)

        mms = MinMaxScaler()
        scores = np.column_stack([raw_if, raw_lof, raw_ocsvm])
        norm = mms.fit_transform(scores)
        ensemble = 0.50 * norm[:, 0] + 0.30 * norm[:, 1] + 0.20 * norm[:, 2]

        assert (ensemble >= 0).all() and (ensemble <= 1).all()


# ---------------------------------------------------------------------------
# Autoencoder Tests
# ---------------------------------------------------------------------------

class TestFraudAutoencoder:
    """Tests for the PyTorch Autoencoder."""

    @pytest.fixture(scope="class")
    def autoencoder_module(self):
        try:
            from src.models.autoencoder.autoencoder import FraudAutoencoder
            return FraudAutoencoder
        except ImportError as e:
            pytest.skip(f"Cannot import autoencoder: {e}")

    def test_model_instantiation(self, autoencoder_module) -> None:
        model = autoencoder_module(input_dim=18)
        assert model is not None

    def test_forward_pass_shape(self, autoencoder_module) -> None:
        import torch
        model = autoencoder_module(input_dim=18)
        x = torch.randn(8, 18)
        out = model(x)
        assert out.shape == (8, 18), f"Expected (8,18), got {out.shape}"

    def test_encode_shape(self, autoencoder_module) -> None:
        import torch
        model = autoencoder_module(input_dim=18)
        x = torch.randn(8, 18)
        encoded = model.encode(x)
        assert encoded.shape[0] == 8, "Encoded should have same batch size"
        assert encoded.shape[1] < 18, "Encoded should be smaller than input"

    def test_reconstruction_error_positive(self, autoencoder_module) -> None:
        import torch
        model = autoencoder_module(input_dim=18)
        x = torch.randn(8, 18)
        errors = model.reconstruction_error(x)
        assert errors.shape == (8,), f"Expected (8,), got {errors.shape}"
        assert (errors >= 0).all(), "Reconstruction errors should be non-negative"

    def test_anomalous_input_higher_error(self, autoencoder_module) -> None:
        """Extremely anomalous inputs should produce higher reconstruction error."""
        import torch
        model = autoencoder_module(input_dim=18)
        model.eval()

        normal = torch.randn(50, 18) * 0.1  # low variance = easy to reconstruct
        anomalous = torch.randn(50, 18) * 100.0  # extreme values

        with torch.no_grad():
            normal_err = model.reconstruction_error(normal).mean().item()
            anomalous_err = model.reconstruction_error(anomalous).mean().item()

        assert anomalous_err > normal_err, (
            f"Anomalous error ({anomalous_err:.4f}) should > normal ({normal_err:.4f})"
        )

    def test_trained_model_file_exists(self) -> None:
        path = "models/autoencoder/autoencoder.pt"
        assert os.path.exists(path), f"Trained model not found: {path}"

    def test_threshold_in_checkpoint(self) -> None:
        """Threshold is stored in the model checkpoint, not a separate file."""
        import torch
        path = "models/autoencoder/autoencoder.pt"
        if not os.path.exists(path):
            pytest.skip("Model checkpoint not found")
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        assert "threshold" in checkpoint, "threshold not in checkpoint"

    def test_threshold_value_reasonable(self) -> None:
        import torch
        path = "models/autoencoder/autoencoder.pt"
        if not os.path.exists(path):
            pytest.skip("Model checkpoint not found")
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        threshold = checkpoint["threshold"]
        assert 0 < threshold < 100, f"Threshold {threshold} outside reasonable range"


# ---------------------------------------------------------------------------
# GNN Tests
# ---------------------------------------------------------------------------

class TestGNNArtifacts:
    """Tests for GNN model artifacts (no PyG required)."""

    def test_graph_file_exists(self) -> None:
        path = "data/processed/fraud_graph.pt"
        assert os.path.exists(path), f"Graph not found: {path}"

    def test_graphsage_model_exists(self) -> None:
        path = "models/gnn/graphsage_fraud.pt"
        assert os.path.exists(path), f"GNN model not found: {path}"

    def test_gnn_embeddings_exist(self) -> None:
        path = "data/processed/gnn_embeddings.npy"
        assert os.path.exists(path), f"GNN embeddings not found: {path}"

    def test_graph_loads_correctly(self) -> None:
        import torch
        graph = torch.load("data/processed/fraud_graph.pt", weights_only=False)
        assert "x" in graph
        assert "edge_index" in graph
        assert "y" in graph

    def test_graph_node_count(self) -> None:
        import torch
        graph = torch.load("data/processed/fraud_graph.pt", weights_only=False)
        x = graph["x"]
        assert len(x) > 1000, f"Expected >1000 nodes, got {len(x)}"

    def test_graph_has_edges(self) -> None:
        import torch
        graph = torch.load("data/processed/fraud_graph.pt", weights_only=False)
        ei = graph["edge_index"]
        assert ei.shape[1] > 0, "Graph has no edges"

    def test_embeddings_shape(self) -> None:
        import torch
        graph = torch.load("data/processed/fraud_graph.pt", weights_only=False)
        embeddings = np.load("data/processed/gnn_embeddings.npy")
        assert embeddings.shape[0] == len(graph["x"]), "Embedding count mismatch"
        assert embeddings.shape[1] > 0, "Empty embedding dimension"
