"""HTTP scoring service."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, RedirectResponse
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

from telecomguard import __version__
from telecomguard.config import Settings
from telecomguard.monitoring import DriftMonitor
from telecomguard.schemas import BatchResult, CallBatch, CallEvent, MoneyEvent, ScoringResult
from telecomguard.scoring import FRAUD, SUSPICIOUS, FraudScorer

STATIC = Path(__file__).parent / "static"
MAX_NODES = 60


class Service:
    """Scorer, drift monitor and metrics of one application."""

    def __init__(self, scorer: FraudScorer):
        self.scorer = scorer
        self.drift = DriftMonitor(scorer.artifact["drift_profile"])
        self.registry = CollectorRegistry()
        self.decisions = Counter(
            "telecomguard_decisions", "Scored events", ["stream", "decision"],
            registry=self.registry,
        )  # fmt: skip
        self.latency = Histogram(
            "telecomguard_scoring_seconds", "Scoring time per request", ["endpoint"],
            buckets=(0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1), registry=self.registry,
        )  # fmt: skip
        accounts = Gauge(
            "telecomguard_active_accounts", "Accounts in memory", registry=self.registry
        )
        accounts.set_function(lambda: self.scorer.active_accounts)

    def score_calls(self, events: list[CallEvent], endpoint: str) -> list[dict]:
        """Score calls and record metrics and drift."""
        with self.latency.labels(endpoint).time():
            results, X = self.scorer.score_calls([event.record() for event in events])
        self.drift.add(X)
        self._count("calls", results)
        return results

    def score_transaction(self, event: MoneyEvent) -> dict:
        """Score one mobile money transaction."""
        with self.latency.labels("transaction").time():
            results, _ = self.scorer.score_transactions([event.record()])
        self._count("transactions", results)
        return results[0]

    def _count(self, stream: str, results: list[dict]) -> None:
        for result in results:
            self.decisions.labels(stream, result["decision"]).inc()


def create_app(scorer: FraudScorer | None = None) -> FastAPI:
    """Build the application; the model is loaded at startup unless one is given."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.service = Service(scorer or FraudScorer.load(Settings().model_path))
        yield

    app = FastAPI(
        title="TelecomGuard",
        version=__version__,
        description="Fraud scoring for calls, SMS and mobile money.",
        lifespan=lifespan,
    )

    # Plain functions: FastAPI runs them in threads, so scoring never blocks the event loop.
    @app.post("/score/event", response_model=ScoringResult, tags=["scoring"])
    def score_event(event: CallEvent, request: Request) -> dict:
        """Score one call record."""
        return request.app.state.service.score_calls([event], "event")[0]

    @app.post("/score/batch", response_model=BatchResult, tags=["scoring"])
    def score_batch(batch: CallBatch, request: Request) -> dict:
        """Score up to 1,000 call records, in chronological order."""
        results = request.app.state.service.score_calls(batch.events, "batch")
        return {
            "results": results,
            "total_events": len(results),
            "fraud_count": sum(r["decision"] == FRAUD for r in results),
            "suspicious_count": sum(r["decision"] == SUSPICIOUS for r in results),
            "total_processing_time_ms": round(sum(r["processing_time_ms"] for r in results), 3),
        }

    @app.post("/score/transaction", response_model=ScoringResult, tags=["scoring"])
    def score_transaction(event: MoneyEvent, request: Request) -> dict:
        """Score one mobile money transaction."""
        return request.app.state.service.score_transaction(event)

    @app.get("/fraud/network/{user_id}", tags=["investigation"])
    def fraud_network(user_id: str, request: Request) -> dict:
        """Accounts linked to this one during the last week of training data."""
        scorer = request.app.state.service.scorer
        if user_id not in scorer.accounts:
            raise HTTPException(404, "Account absent from the last weekly graph")
        links = scorer.neighbours.get(user_id, {})
        ranked = sorted(links, key=lambda name: -scorer.accounts[name])
        return {
            "user_id": user_id,
            "risk": scorer.accounts[user_id],
            "total_neighbours": len(ranked),
            "neighbours": [
                {"user_id": name, "risk": scorer.accounts[name], "relation": links[name]}
                for name in ranked[:MAX_NODES]
            ],
        }

    @app.get("/monitoring/drift", tags=["operations"])
    def drift(request: Request) -> dict:
        """Population stability index of the latest events."""
        return request.app.state.service.drift.report()

    @app.get("/health", tags=["operations"])
    def health(request: Request) -> dict:
        """Readiness and model version."""
        scorer = request.app.state.service.scorer
        return {
            "status": "healthy",
            "version": scorer.artifact["version"],
            "trained_at": scorer.artifact["trained_at"],
            "active_accounts": scorer.active_accounts,
        }

    @app.get("/metrics", tags=["operations"])
    def metrics(request: Request) -> Response:
        """Prometheus metrics."""
        content = generate_latest(request.app.state.service.registry)
        return Response(content, media_type=CONTENT_TYPE_LATEST)

    @app.get("/dashboard", include_in_schema=False)
    def dashboard() -> FileResponse:
        return FileResponse(STATIC / "dashboard.html")

    @app.get("/", include_in_schema=False)
    def root() -> RedirectResponse:
        return RedirectResponse("/dashboard")

    return app


app = create_app()
