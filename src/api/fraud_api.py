"""
FastAPI Fraud Detection Scoring Service.

Endpoints:
  POST /score/event   - Score a single CDR event
  POST /score/batch   - Score a batch of CDR events
  GET  /health        - Health check
  GET  /metrics       - Prometheus metrics
  GET  /fraud/network/{user_id} - Fraud network neighborhood

Usage:
    uvicorn src.api.fraud_api:app --host 0.0.0.0 --port 8000
    # Or:
    python src/api/fraud_api.py
"""

import os
import sys
import time
import json
import logging
import threading
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Optional, List, Dict, Any

import numpy as np
import pandas as pd
import torch
import joblib
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import PlainTextResponse, JSONResponse
from pydantic import BaseModel, Field, field_validator

# Add project root to path
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

# -- Logging -------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

# -- Constants -----------------------------------------------------------------

MODELS_DIR = "models/classical"
AUTOENCODER_DIR = "models/autoencoder"
GNN_DIR = "models/gnn"
PROCESSED_DIR = "data/processed"
FRAUD_THRESHOLD = 0.75

FEATURE_NAMES = [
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

ENSEMBLE_WEIGHTS = {"isolation_forest": 0.50, "lof": 0.30, "ocsvm": 0.20}


# -- Pydantic Models -----------------------------------------------------------

class CDREvent(BaseModel):
    """CDR event input schema for fraud scoring."""
    caller_id: str = Field(..., description="Caller phone number (E.164)")
    receiver_id: str = Field(..., description="Receiver phone number (E.164)")
    timestamp: str = Field(..., description="ISO 8601 timestamp")
    call_duration_sec: int = Field(default=0, ge=0, le=86400)
    call_type: str = Field(default="voice", description="voice|sms|data")
    cell_tower_id: str = Field(default="MA-UNK-001")
    country_code: str = Field(default="MA", max_length=3)
    latitude: Optional[float] = Field(default=33.57, ge=-90, le=90)
    longitude: Optional[float] = Field(default=-7.59, ge=-180, le=180)
    roaming_flag: bool = Field(default=False)

    @field_validator("call_type")
    @classmethod
    def validate_call_type(cls, v: str) -> str:
        """Validate call type is one of the allowed values."""
        allowed = {"voice", "sms", "data"}
        if v.lower() not in allowed:
            raise ValueError(f"call_type must be one of {allowed}")
        return v.lower()


class BatchRequest(BaseModel):
    """Batch scoring request."""
    events: List[CDREvent] = Field(..., min_length=1, max_length=1000)


class ModelScores(BaseModel):
    """Individual model score breakdown."""
    isolation_forest: float
    autoencoder: float
    gnn: float


class FraudScoringResult(BaseModel):
    """Fraud scoring result for a single event."""
    fraud_score: float = Field(..., ge=0.0, le=1.0)
    decision: str = Field(..., description="FRAUD|NORMAL")
    triggered_rules: List[str]
    model_scores: ModelScores
    processing_time_ms: float
    request_id: str


class BatchResult(BaseModel):
    """Batch scoring result."""
    results: List[FraudScoringResult]
    total_events: int
    fraud_count: int
    fraud_rate: float
    total_processing_time_ms: float


# -- Model Store (singleton) ---------------------------------------------------

class ModelStore:
    """
    Thread-safe singleton for loaded ML models.

    Loads all models at startup and provides thread-safe inference.

    Attributes:
        classical_models: Dict of name -> scikit-learn model
        autoencoder: PyTorch autoencoder model
        ae_threshold: Reconstruction error threshold
        scaler: StandardScaler for CDR features
    """

    _instance: Optional["ModelStore"] = None
    _lock = threading.Lock()

    def __init__(self) -> None:
        self.classical_models: Dict = {}
        self.autoencoder = None
        self.ae_threshold: float = 0.02
        self.ae_input_dim: int = 18
        self.scaler = None
        self._node_scores: Dict[str, float] = {}
        self._cdr_graph: Optional[dict] = None
        self.loaded = False
        self.load_time: Optional[float] = None

    @classmethod
    def get_instance(cls) -> "ModelStore":
        """Get or create the singleton ModelStore instance."""
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    def load_all_models(self) -> None:
        """Load all models from disk into memory."""
        t0 = time.time()
        logger.info("Loading models...")

        # Classical models
        for name in ["isolation_forest", "lof", "ocsvm"]:
            path = os.path.join(MODELS_DIR, f"{name}.joblib")
            if os.path.exists(path):
                self.classical_models[name] = joblib.load(path)
                logger.info(f"  Loaded {name}")

        # Scaler
        scaler_path = os.path.join(MODELS_DIR, "scaler_cdr.joblib")
        if os.path.exists(scaler_path):
            self.scaler = joblib.load(scaler_path)

        # Autoencoder
        ae_path = os.path.join(AUTOENCODER_DIR, "autoencoder.pt")
        if os.path.exists(ae_path):
            ckpt = torch.load(ae_path, map_location="cpu", weights_only=False)
            self.ae_threshold = ckpt.get("threshold", 0.02)
            self.ae_input_dim = ckpt.get("input_dim", 18)

            from src.models.autoencoder.autoencoder import FraudAutoencoder
            self.autoencoder = FraudAutoencoder(input_dim=self.ae_input_dim)
            self.autoencoder.load_state_dict(ckpt["model_state_dict"])
            self.autoencoder.eval()
            logger.info(f"  Loaded autoencoder (threshold={self.ae_threshold:.6f})")

        # Load GNN node scores for lookup
        gnn_scores_path = os.path.join(PROCESSED_DIR, "gnn_node_scores.parquet")
        if os.path.exists(gnn_scores_path):
            gnn_df = pd.read_parquet(gnn_scores_path)
            self._node_scores = dict(
                zip(gnn_df["node_id"].astype(str), gnn_df["gnn_fraud_score"].astype(float))
            )
            logger.info(f"  Loaded {len(self._node_scores):,} GNN node scores")

        self.loaded = True
        self.load_time = time.time() - t0
        logger.info(f"Models loaded in {self.load_time:.2f}s")

    def get_gnn_score(self, caller_id: str) -> float:
        """
        Get pre-computed GNN fraud score for a caller.

        Falls back to 0.0 if caller not in training graph.

        Args:
            caller_id: Phone number identifier

        Returns:
            GNN fraud score [0, 1]
        """
        return float(self._node_scores.get(str(caller_id), 0.0))


# -- Scoring Logic -------------------------------------------------------------

def extract_features_from_event(event: CDREvent) -> np.ndarray:
    """
    Extract feature vector from a CDR event for model scoring.

    Approximates the 18 scaled features using event fields.
    In production: use real-time feature processor state.

    Args:
        event: CDR event input

    Returns:
        Feature array of shape (1, 18)
    """
    is_intl = float(event.country_code != "MA")
    is_night = _is_night(event.timestamp)
    is_sms = float(event.call_type == "sms")
    is_voice = float(event.call_type == "voice")

    features = [
        1.0,                         # calls_last_5min (cold start = 1)
        1.0,                         # calls_last_hour
        5.0,                         # calls_last_24h
        is_sms,                      # sms_last_5min
        is_sms,                      # sms_last_hour
        1.0,                         # unique_contacts_1h
        3.0,                         # unique_contacts_24h
        0.0,                         # geo_movement_speed_kmh
        is_intl,                     # country_change_flag
        0.5,                         # cell_tower_entropy (moderate)
        is_intl,                     # international_call_ratio
        is_night,                    # night_activity_ratio
        float(event.call_duration_sec),  # avg_call_duration_sec
        is_sms / max(is_voice, 0.01),    # sms_to_voice_ratio
        0.3,                         # new_contact_ratio
        0.01,                        # degree_centrality
        0.01,                        # clustering_coefficient
        0.0001,                      # betweenness_proxy
    ]
    return np.array(features, dtype=np.float32).reshape(1, -1)


def _is_night(timestamp_str: str) -> float:
    """Check if timestamp falls in night hours (22:00-05:59 Morocco time)."""
    try:
        dt = datetime.fromisoformat(timestamp_str.replace("Z", "+00:00"))
        hour = (dt.hour + 1) % 24  # UTC+1 Morocco
        return float(hour >= 22 or hour <= 5)
    except Exception:
        return 0.0


def _triggered_rules(event: CDREvent, model_scores: dict) -> List[str]:
    """
    Evaluate hard rules to identify triggered fraud signals.

    Args:
        event: CDR event
        model_scores: Dict of model scores

    Returns:
        List of triggered rule names
    """
    rules = []
    if event.country_code in ["GN", "CU", "LV", "SO", "KM", "PG", "SB"]:
        rules.append("IRSF_DESTINATION_COUNTRY")
    if event.country_code != "MA" and event.call_type == "voice":
        rules.append("INTERNATIONAL_VOICE_CALL")
    if event.call_type == "sms" and event.roaming_flag:
        rules.append("ROAMING_SMS")
    if model_scores.get("autoencoder", 0) > 0.8:
        rules.append("AUTOENCODER_ANOMALY")
    if model_scores.get("isolation_forest", 0) > 0.7:
        rules.append("ISOLATION_FOREST_ANOMALY")
    if model_scores.get("gnn", 0) > 0.6:
        rules.append("GNN_FRAUD_RING_SIGNAL")
    return rules


def score_single_event(event: CDREvent, store: ModelStore) -> dict:
    """
    Score a single CDR event using the full model ensemble.

    Args:
        event: CDR event to score
        store: Loaded ModelStore singleton

    Returns:
        Scoring result dict
    """
    X = extract_features_from_event(event)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    scores = {}

    # Classical models
    for name, model in store.classical_models.items():
        try:
            if hasattr(model, "score_samples"):
                raw = float(-model.score_samples(X)[0])
            elif hasattr(model, "decision_function"):
                raw = float(-model.decision_function(X)[0])
            else:
                raw = float(-model.predict(X)[0] == -1)
            scores[name] = float(1 / (1 + np.exp(-raw * 0.1)))
        except Exception:
            scores[name] = 0.0

    # Autoencoder
    if store.autoencoder is not None:
        try:
            x_tensor = torch.FloatTensor(X)
            with torch.no_grad():
                error = store.autoencoder.reconstruction_error(x_tensor).item()
            scores["autoencoder"] = float(min(error / (store.ae_threshold * 3 + 1e-8), 1.0))
        except Exception:
            scores["autoencoder"] = 0.0
    else:
        scores["autoencoder"] = 0.0

    # GNN
    scores["gnn"] = store.get_gnn_score(event.caller_id)

    # Ensemble
    ensemble = sum(ENSEMBLE_WEIGHTS.get(n, 0.2) * scores.get(n, 0.0)
                   for n in ["isolation_forest", "lof", "ocsvm"])
    scores["ensemble"] = float(np.clip(ensemble, 0.0, 1.0))

    # Final score: weighted combination
    final = (0.35 * scores.get("ensemble", 0) +
             0.40 * scores.get("autoencoder", 0) +
             0.25 * scores.get("gnn", 0))
    scores["final"] = float(np.clip(final, 0.0, 1.0))

    return scores


# -- Metrics Counter -----------------------------------------------------------

_request_count = 0
_fraud_count = 0
_total_latency_ms = 0.0
_startup_time = time.time()


# -- FastAPI App ---------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan: load models on startup."""
    global _startup_time
    _startup_time = time.time()
    logger.info("Starting Fraud Detection API...")
    store = ModelStore.get_instance()
    store.load_all_models()
    logger.info("API ready")
    yield
    logger.info("API shutting down")


app = FastAPI(
    title="Telecom Fraud Detection API",
    description="Real-time CDR fraud scoring using ML ensemble (IsolationForest + Autoencoder + GraphSAGE)",
    version="1.0.0",
    lifespan=lifespan,
)

# Mount dashboard router
from src.api.dashboard import router as dashboard_router  # noqa: E402
app.include_router(dashboard_router)


# -- Endpoints -----------------------------------------------------------------

@app.get("/health")
async def health_check() -> dict:
    """
    Health check endpoint.

    Returns:
        Health status dict with model availability
    """
    store = ModelStore.get_instance()
    return {
        "status": "healthy" if store.loaded else "loading",
        "models_loaded": list(store.classical_models.keys()),
        "autoencoder_loaded": store.autoencoder is not None,
        "gnn_scores_loaded": len(store._node_scores) > 0,
        "uptime_seconds": round(time.time() - _startup_time, 1),
        "timestamp": datetime.utcnow().isoformat() + "Z",
    }


@app.post("/score/event", response_model=FraudScoringResult)
async def score_event(event: CDREvent, request: Request) -> FraudScoringResult:
    """
    Score a single CDR event for fraud.

    Args:
        event: CDR event data

    Returns:
        FraudScoringResult with score, decision, model breakdowns, and latency
    """
    global _request_count, _fraud_count, _total_latency_ms
    t0 = time.time()

    store = ModelStore.get_instance()
    if not store.loaded:
        raise HTTPException(status_code=503, detail="Models not yet loaded")

    scores = score_single_event(event, store)
    fraud_score = scores["final"]
    decision = "FRAUD" if fraud_score > FRAUD_THRESHOLD else "NORMAL"
    rules = _triggered_rules(event, scores)

    processing_time_ms = (time.time() - t0) * 1000
    _request_count += 1
    _fraud_count += int(decision == "FRAUD")
    _total_latency_ms += processing_time_ms

    import uuid
    return FraudScoringResult(
        fraud_score=round(fraud_score, 6),
        decision=decision,
        triggered_rules=rules,
        model_scores=ModelScores(
            isolation_forest=round(scores.get("isolation_forest", 0.0), 4),
            autoencoder=round(scores.get("autoencoder", 0.0), 4),
            gnn=round(scores.get("gnn", 0.0), 4),
        ),
        processing_time_ms=round(processing_time_ms, 2),
        request_id=str(uuid.uuid4())[:8],
    )


@app.post("/score/batch", response_model=BatchResult)
async def score_batch(batch_req: BatchRequest) -> BatchResult:
    """
    Score a batch of CDR events.

    Args:
        batch_req: Batch of CDR events (max 1000)

    Returns:
        BatchResult with individual scores and aggregate statistics
    """
    global _request_count, _fraud_count, _total_latency_ms
    t0 = time.time()

    store = ModelStore.get_instance()
    if not store.loaded:
        raise HTTPException(status_code=503, detail="Models not yet loaded")

    results = []
    fraud_count = 0

    for event in batch_req.events:
        scores = score_single_event(event, store)
        fraud_score = scores["final"]
        decision = "FRAUD" if fraud_score > FRAUD_THRESHOLD else "NORMAL"
        if decision == "FRAUD":
            fraud_count += 1

        import uuid
        results.append(FraudScoringResult(
            fraud_score=round(fraud_score, 6),
            decision=decision,
            triggered_rules=_triggered_rules(event, scores),
            model_scores=ModelScores(
                isolation_forest=round(scores.get("isolation_forest", 0.0), 4),
                autoencoder=round(scores.get("autoencoder", 0.0), 4),
                gnn=round(scores.get("gnn", 0.0), 4),
            ),
            processing_time_ms=0.0,
            request_id=str(uuid.uuid4())[:8],
        ))

    total_ms = (time.time() - t0) * 1000
    _request_count += 1
    _fraud_count += fraud_count
    _total_latency_ms += total_ms

    return BatchResult(
        results=results,
        total_events=len(results),
        fraud_count=fraud_count,
        fraud_rate=round(fraud_count / max(len(results), 1), 4),
        total_processing_time_ms=round(total_ms, 2),
    )


@app.get("/metrics", response_class=PlainTextResponse)
async def prometheus_metrics() -> str:
    """
    Prometheus-compatible metrics endpoint.

    Returns:
        Plain text metrics in Prometheus exposition format
    """
    avg_latency = _total_latency_ms / max(_request_count, 1)
    fraud_rate = _fraud_count / max(_request_count, 1)
    store = ModelStore.get_instance()

    lines = [
        "# HELP fraud_api_requests_total Total number of scoring requests",
        "# TYPE fraud_api_requests_total counter",
        f"fraud_api_requests_total {_request_count}",
        "",
        "# HELP fraud_api_fraud_alerts_total Total fraud alerts triggered",
        "# TYPE fraud_api_fraud_alerts_total counter",
        f"fraud_api_fraud_alerts_total {_fraud_count}",
        "",
        "# HELP fraud_api_avg_latency_ms Average scoring latency in milliseconds",
        "# TYPE fraud_api_avg_latency_ms gauge",
        f"fraud_api_avg_latency_ms {avg_latency:.2f}",
        "",
        "# HELP fraud_api_fraud_rate Current fraud alert rate",
        "# TYPE fraud_api_fraud_rate gauge",
        f"fraud_api_fraud_rate {fraud_rate:.6f}",
        "",
        "# HELP fraud_api_models_loaded Number of models loaded",
        "# TYPE fraud_api_models_loaded gauge",
        f"fraud_api_models_loaded {len(store.classical_models)}",
        "",
        "# HELP fraud_api_uptime_seconds API uptime in seconds",
        "# TYPE fraud_api_uptime_seconds gauge",
        f"fraud_api_uptime_seconds {time.time() - _startup_time:.1f}",
    ]
    return "\n".join(lines)


@app.get("/fraud/network/{user_id}")
async def get_fraud_network(user_id: str) -> dict:
    """
    Get fraud network neighborhood for a given user.

    Returns the user's known connections and fraud scores for
    network visualization and investigation.

    Args:
        user_id: Phone number or user identifier

    Returns:
        Network neighborhood dict with node scores
    """
    store = ModelStore.get_instance()

    # Look up node score
    gnn_score = store.get_gnn_score(user_id)

    # Load CDR data for network edges (cached in production)
    try:
        df_cdr = pd.read_parquet(
            os.path.join(PROCESSED_DIR, "cdr_processed.parquet"),
            columns=["caller_id", "receiver_id", "call_type", "fraud_flag"],
        )
        outgoing = df_cdr[df_cdr["caller_id"] == user_id].head(20)
        incoming = df_cdr[df_cdr["receiver_id"] == user_id].head(20)

        neighbors = []
        for _, row in pd.concat([outgoing, incoming]).iterrows():
            neighbor_id = row["receiver_id"] if row["caller_id"] == user_id else row["caller_id"]
            neighbor_score = store.get_gnn_score(str(neighbor_id))
            neighbors.append({
                "node_id": str(neighbor_id),
                "edge_type": row["call_type"],
                "is_fraud": int(row["fraud_flag"]),
                "gnn_score": round(neighbor_score, 4),
            })
    except Exception as e:
        logger.warning(f"Could not load network for {user_id}: {e}")
        neighbors = []

    fraud_neighbors = sum(1 for n in neighbors if n["gnn_score"] > 0.5)

    return {
        "user_id": user_id,
        "gnn_fraud_score": round(gnn_score, 4),
        "risk_level": "HIGH" if gnn_score > 0.7 else "MEDIUM" if gnn_score > 0.3 else "LOW",
        "neighbor_count": len(neighbors),
        "fraud_neighbor_count": fraud_neighbors,
        "neighbors": neighbors[:10],  # top 10
        "query_time": datetime.utcnow().isoformat() + "Z",
    }


# -- Development Server --------------------------------------------------------

def main() -> None:
    """Start the FastAPI development server."""
    import uvicorn

    print("=" * 60)
    print("  Telecom Fraud Detection API")
    print("  Starting on http://0.0.0.0:8000")
    print("  Docs: http://localhost:8000/docs")
    print("=" * 60)

    uvicorn.run(
        "src.api.fraud_api:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        log_level="info",
    )


if __name__ == "__main__":
    main()
