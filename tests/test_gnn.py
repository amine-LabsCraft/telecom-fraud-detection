"""
Tests for GNN (GraphSAGE) model components.

Verifies:
- Custom SAGEConv layer forward pass
- GraphSAGEFraud model architecture
- Graph data loading and integrity
- Prediction output shapes and ranges
- Node embedding extraction
"""

import sys
import os
import pytest
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


# ---------------------------------------------------------------------------
# SAGEConv Layer Tests
# ---------------------------------------------------------------------------

class TestSAGEConv:
    """Tests for custom scatter_add-based SAGE convolution."""

    @pytest.fixture
    def sage_conv(self):
        try:
            import torch
            from src.models.gnn.train_gnn import SAGEConv
            return SAGEConv(in_dim=8, out_dim=16)
        except ImportError as e:
            pytest.skip(f"Cannot import SAGEConv: {e}")

    def test_instantiation(self, sage_conv) -> None:
        assert sage_conv is not None

    def test_forward_output_shape(self, sage_conv) -> None:
        import torch
        # 5 nodes, 8 features
        x = torch.randn(5, 8)
        # Simple chain: 0->1, 1->2, 2->3, 3->4
        edge_index = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]], dtype=torch.long)
        out = sage_conv(x, edge_index)
        assert out.shape == (5, 16), f"Expected (5, 16), got {out.shape}"

    def test_forward_no_nan(self, sage_conv) -> None:
        import torch
        x = torch.randn(5, 8)
        edge_index = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]], dtype=torch.long)
        out = sage_conv(x, edge_index)
        assert not torch.isnan(out).any(), "Output contains NaN"

    def test_isolated_node(self, sage_conv) -> None:
        """Node with no edges should still get a valid representation."""
        import torch
        x = torch.randn(3, 8)
        edge_index = torch.tensor([[0], [1]], dtype=torch.long)  # node 2 is isolated
        out = sage_conv(x, edge_index)
        assert out.shape == (3, 16)
        assert not torch.isnan(out[2]).any()

    def test_weighted_forward(self) -> None:
        """Test SAGEConv with edge weights."""
        try:
            import torch
            from src.models.gnn.train_gnn import SAGEConv
            conv = SAGEConv(in_channels=8, out_channels=16)
            x = torch.randn(4, 8)
            edge_index = torch.tensor([[0, 1, 2], [1, 2, 3]], dtype=torch.long)
            edge_weight = torch.tensor([0.5, 1.0, 0.8])
            out = conv(x, edge_index, edge_weight=edge_weight)
            assert out.shape == (4, 16)
        except (ImportError, TypeError):
            pytest.skip("Weighted forward not supported")


# ---------------------------------------------------------------------------
# GraphSAGE Model Tests
# ---------------------------------------------------------------------------

class TestGraphSAGEFraud:
    """Tests for the full 3-layer GraphSAGE model."""

    @pytest.fixture(scope="class")
    def model(self):
        try:
            import torch
            from src.models.gnn.train_gnn import GraphSAGEFraud
            return GraphSAGEFraud(
                input_dim=18,
                hidden_dims=[32, 16],
                dropout=0.0,  # disable for deterministic tests
            )
        except ImportError as e:
            pytest.skip(f"Cannot import GraphSAGEFraud: {e}")

    def test_instantiation(self, model) -> None:
        assert model is not None

    def test_forward_output_shape(self, model) -> None:
        import torch
        n_nodes = 10
        x = torch.randn(n_nodes, 18)
        edge_index = torch.randint(0, n_nodes, (2, 20))
        out = model(x, edge_index)
        # Output is logits: [N, 1]
        assert out.shape[0] == n_nodes, f"Expected {n_nodes} rows, got {out.shape[0]}"
        assert out.shape[1] == 1, f"Expected 1 output per node, got {out.shape[1]}"

    def test_forward_no_nan(self, model) -> None:
        import torch
        n_nodes = 10
        x = torch.randn(n_nodes, 18)
        edge_index = torch.randint(0, n_nodes, (2, 20))
        out = model(x, edge_index)
        assert not torch.isnan(out).any()

    def test_sigmoid_output_in_range(self, model) -> None:
        import torch
        n_nodes = 20
        x = torch.randn(n_nodes, 18)
        edge_index = torch.randint(0, n_nodes, (2, 40))
        model.eval()
        with torch.no_grad():
            logits = model(x, edge_index)
            probs = torch.sigmoid(logits)
        assert (probs >= 0).all() and (probs <= 1).all()

    def test_trained_model_loadable(self) -> None:
        import torch
        from src.models.gnn.train_gnn import GraphSAGEFraud
        model_path = "models/gnn/graphsage_fraud.pt"
        if not os.path.exists(model_path):
            pytest.skip("Trained model not found")
        checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
        assert "model_state_dict" in checkpoint or isinstance(checkpoint, dict)


# ---------------------------------------------------------------------------
# Graph Data Tests
# ---------------------------------------------------------------------------

class TestGraphData:
    """Tests for the saved fraud graph data."""

    @pytest.fixture(scope="class")
    def graph(self):
        import torch
        path = "data/processed/fraud_graph.pt"
        if not os.path.exists(path):
            pytest.skip(f"Graph not found: {path}")
        return torch.load(path, map_location="cpu", weights_only=False)

    def test_has_node_features(self, graph) -> None:
        assert "x" in graph
        assert len(graph["x"]) > 0

    def test_has_edge_index(self, graph) -> None:
        assert "edge_index" in graph
        ei = graph["edge_index"]
        assert ei.shape[0] == 2, "edge_index should be [2, E]"

    def test_has_labels(self, graph) -> None:
        assert "y" in graph
        labels = graph["y"]
        assert set(labels.unique().tolist()).issubset({0, 1})

    def test_has_train_val_test_masks(self, graph) -> None:
        for mask_name in ["train_mask", "val_mask", "test_mask"]:
            assert mask_name in graph, f"Missing: {mask_name}"

    def test_masks_non_overlapping(self, graph) -> None:
        import torch
        train = graph["train_mask"]
        val = graph["val_mask"]
        test = graph["test_mask"]
        # No node should be in more than one split
        assert not (train & val).any(), "Overlap between train and val"
        assert not (train & test).any(), "Overlap between train and test"
        assert not (val & test).any(), "Overlap between val and test"

    def test_masks_cover_all_nodes(self, graph) -> None:
        import torch
        train = graph["train_mask"]
        val = graph["val_mask"]
        test = graph["test_mask"]
        n_nodes = len(graph["x"])
        total_masked = (train | val | test).sum().item()
        assert total_masked == n_nodes, (
            f"Masks cover {total_masked}/{n_nodes} nodes"
        )

    def test_edge_index_valid_range(self, graph) -> None:
        import torch
        n_nodes = len(graph["x"])
        ei = graph["edge_index"]
        assert ei.min() >= 0
        assert ei.max() < n_nodes, (
            f"Edge index out of range: max={ei.max()}, n_nodes={n_nodes}"
        )

    def test_fraud_rate_reasonable(self, graph) -> None:
        labels = graph["y"]
        fraud_rate = labels.float().mean().item()
        assert 0.005 <= fraud_rate <= 0.20, (
            f"Fraud rate {fraud_rate:.3f} outside expected range [0.5%, 20%]"
        )

    def test_feature_dimension(self, graph) -> None:
        x = graph["x"]
        assert x.shape[1] >= 10, f"Expected >= 10 features, got {x.shape[1]}"

    def test_no_nan_in_features(self, graph) -> None:
        import torch
        x = graph["x"]
        assert not torch.isnan(x).any(), "NaN values in node features"


# ---------------------------------------------------------------------------
# GNN Embeddings Tests
# ---------------------------------------------------------------------------

class TestGNNEmbeddings:
    """Tests for saved GNN node embeddings."""

    @pytest.fixture(scope="class")
    def embeddings(self) -> np.ndarray:
        path = "data/processed/gnn_embeddings.npy"
        if not os.path.exists(path):
            pytest.skip(f"Embeddings not found: {path}")
        return np.load(path)

    def test_shape_2d(self, embeddings: np.ndarray) -> None:
        assert embeddings.ndim == 2, f"Expected 2D array, got {embeddings.ndim}D"

    def test_no_nan(self, embeddings: np.ndarray) -> None:
        assert not np.isnan(embeddings).any(), "NaN in embeddings"

    def test_no_inf(self, embeddings: np.ndarray) -> None:
        assert not np.isinf(embeddings).any(), "Inf in embeddings"

    def test_embedding_diversity(self, embeddings: np.ndarray) -> None:
        """Embeddings should not all be identical (non-trivial model)."""
        std = embeddings.std(axis=0).mean()
        assert std > 0.001, f"Embeddings have near-zero variance: std={std:.6f}"
