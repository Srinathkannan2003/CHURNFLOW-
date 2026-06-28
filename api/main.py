"""
FastAPI Model Serving Application
Endpoints:
  GET  /health          — liveness + model status
  POST /predict         — single customer churn prediction
  POST /predict/batch   — batch predictions (up to 1000)
  GET  /drift/status    — latest drift report
  GET  /metrics         — Prometheus metrics (scraped by Prometheus server)
"""

import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from prometheus_client import generate_latest, CONTENT_TYPE_LATEST

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from api.schemas import (
    PredictionRequest, PredictionResponse,
    BatchPredictionRequest, BatchPredictionResponse,
    HealthResponse, DriftStatusResponse,
)
from api.model_loader import registry
from src.monitoring.metrics import (
    PREDICTION_PROBABILITY, DRIFT_SCORE_GAUGE, track_prediction,
)
from config.settings import settings

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# Lifespan: load model once at startup
# ──────────────────────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("[STARTUP] Loading champion model...")
    try:
        registry.load()
        logger.info(f"[STARTUP] Model ready: {registry.model_name} v{registry.model_version}")
    except FileNotFoundError as e:
        logger.error(f"[STARTUP] {e}")
    yield
    logger.info("[SHUTDOWN] Shutting down.")


app = FastAPI(
    title="Churn Prediction API",
    description="Production ML API for customer churn prediction (Telco dataset)",
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ──────────────────────────────────────────────────────────────────────────────
# Request logging middleware
# ──────────────────────────────────────────────────────────────────────────────
@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    elapsed = round((time.perf_counter() - start) * 1000, 1)
    logger.info(f"{request.method} {request.url.path} → {response.status_code} ({elapsed}ms)")
    return response


# ──────────────────────────────────────────────────────────────────────────────
# Endpoints
# ──────────────────────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse, tags=["Operations"])
async def health():
    """Liveness probe — returns model status and version."""
    return HealthResponse(
        status="healthy" if registry.is_loaded else "degraded",
        model_loaded=registry.is_loaded,
        model_name=registry.model_name,
        model_version=registry.model_version,
        roc_auc=registry.metrics.get("roc_auc", 0.0),
        uptime_seconds=round(registry.uptime, 1),
    )


@app.get("/ready", tags=["Operations"])
async def readiness():
    """Kubernetes readiness probe."""
    if not registry.is_loaded:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return {"status": "ready"}


@app.post("/predict", response_model=PredictionResponse, tags=["Inference"])
@track_prediction(endpoint="/predict")
async def predict(request: PredictionRequest):
    """Single customer churn prediction with risk tier and probabilities."""
    if not registry.is_loaded:
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        customer_dict = request.customer.model_dump()
        prob, pred, tier = registry.predict(customer_dict)
        PREDICTION_PROBABILITY.observe(prob)

        return PredictionResponse(
            customer_id=request.customer_id,
            churn_prediction=pred,
            churn_probability=round(prob, 4),
            retention_probability=round(1.0 - prob, 4),
            risk_tier=tier,
            model_version=registry.model_version,
            model_name=registry.model_name,
        )
    except Exception as e:
        logger.exception(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Inference"])
@track_prediction(endpoint="/predict/batch")
async def predict_batch(request: BatchPredictionRequest):
    """Batch churn prediction — up to 1000 customers per request."""
    if not registry.is_loaded:
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        customers = [c.model_dump() for c in request.customers]
        results   = registry.predict_batch(customers)

        predictions = []
        for i, (prob, pred, tier) in enumerate(results):
            PREDICTION_PROBABILITY.observe(prob)
            predictions.append(PredictionResponse(
                customer_id=f"{request.request_id or 'batch'}_{i}",
                churn_prediction=pred,
                churn_probability=round(prob, 4),
                retention_probability=round(1.0 - prob, 4),
                risk_tier=tier,
                model_version=registry.model_version,
                model_name=registry.model_name,
            ))

        churn_count = sum(p.churn_prediction for p in predictions)
        return BatchPredictionResponse(
            request_id=request.request_id,
            predictions=predictions,
            total=len(predictions),
            churn_count=churn_count,
            churn_rate=round(churn_count / len(predictions), 4),
        )
    except Exception as e:
        logger.exception(f"Batch prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/drift/status", response_model=DriftStatusResponse, tags=["Monitoring"])
async def drift_status():
    """Return the most recent drift detection report."""
    import json
    report_path = Path(settings.monitoring.logs_dir) / settings.drift.report_filename
    if not report_path.exists():
        raise HTTPException(status_code=404, detail="No drift report found. Run pipeline first.")
    with open(report_path) as f:
        report = json.load(f)
    DRIFT_SCORE_GAUGE.set(report.get("drift_score", 0.0))
    return DriftStatusResponse(
        overall_drift=report["overall_drift"],
        drift_score=report["drift_score"],
        drifted_features=report["drifted_features"],
        target_shift=report["target_shift"],
        retrain_triggered=report["retrain_triggered"],
        last_checked=report["timestamp"],
    )


@app.get("/metrics", tags=["Operations"])
async def metrics():
    """Prometheus metrics endpoint — scraped by Prometheus server."""
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
