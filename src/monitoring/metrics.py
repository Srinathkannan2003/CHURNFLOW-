"""
Prometheus Metrics for Model Serving
Exposes: prediction latency, request counts, prediction distribution,
         drift score, model version info.
Import this module once at app startup; metrics are global singletons.
"""

from prometheus_client import Counter, Histogram, Gauge, Info, REGISTRY
import time
from functools import wraps
from typing import Callable

# ── Counters ──────────────────────────────────────────────────────────────────
PREDICTION_COUNTER = Counter(
    "churn_model_predictions_total",
    "Total number of prediction requests",
    ["endpoint", "status"],          # status: success | error
)

DRIFT_RETRAIN_COUNTER = Counter(
    "churn_model_retrain_total",
    "Total number of auto-retraining runs triggered by drift",
    ["reason"],
)

# ── Histograms ────────────────────────────────────────────────────────────────
PREDICTION_LATENCY = Histogram(
    "churn_model_prediction_latency_seconds",
    "Prediction latency in seconds",
    ["endpoint"],
    buckets=[0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5],
)

PREDICTION_PROBABILITY = Histogram(
    "churn_model_prediction_probability",
    "Distribution of predicted churn probabilities",
    buckets=[i / 10 for i in range(11)],
)

# ── Gauges ────────────────────────────────────────────────────────────────────
DRIFT_SCORE_GAUGE = Gauge(
    "churn_model_drift_score",
    "Latest data drift score (0–1, fraction of features drifted)",
)

MODEL_AUC_GAUGE = Gauge(
    "churn_model_roc_auc",
    "ROC-AUC of the currently loaded champion model",
)

MODEL_F1_GAUGE = Gauge(
    "churn_model_f1_score",
    "F1-score of the currently loaded champion model",
)

ACTIVE_REQUESTS = Gauge(
    "churn_model_active_requests",
    "Number of in-flight prediction requests",
)

# ── Info ──────────────────────────────────────────────────────────────────────
MODEL_INFO = Info(
    "churn_model",
    "Metadata about the currently loaded model",
)


def set_model_metadata(model_name: str, version: str, auc: float, f1: float):
    """Call this after loading a new champion model."""
    MODEL_INFO.info({
        "model_name": model_name,
        "version":    version,
    })
    MODEL_AUC_GAUGE.set(auc)
    MODEL_F1_GAUGE.set(f1)


def track_prediction(endpoint: str = "/predict"):
    """Decorator — tracks latency, counter, active requests."""
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        async def wrapper(*args, **kwargs):
            ACTIVE_REQUESTS.inc()
            start = time.perf_counter()
            try:
                result = await func(*args, **kwargs)
                PREDICTION_COUNTER.labels(endpoint=endpoint, status="success").inc()
                return result
            except Exception:
                PREDICTION_COUNTER.labels(endpoint=endpoint, status="error").inc()
                raise
            finally:
                elapsed = time.perf_counter() - start
                PREDICTION_LATENCY.labels(endpoint=endpoint).observe(elapsed)
                ACTIVE_REQUESTS.dec()
        return wrapper
    return decorator
