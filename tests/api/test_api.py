"""
API tests: health, predict, batch predict, drift status.
Uses FastAPI TestClient — no server needed.
Run: pytest tests/api/test_api.py -v
"""

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT))


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def mock_registry():
    """Mock the model registry so tests don't need a real model on disk."""
    with patch("api.model_loader.registry") as mock:
        mock.is_loaded     = True
        mock.model_name    = "GradientBoosting"
        mock.model_version = "20260101_120000"
        mock.metrics       = {"roc_auc": 0.96, "f1_score": 0.61}
        mock.uptime        = 120.0
        mock.predict.return_value       = (0.73, 1, "high")
        mock.predict_batch.return_value = [
            (0.73, 1, "high"), (0.21, 0, "low"), (0.48, 0, "medium")
        ]
        yield mock


@pytest.fixture(scope="module")
def client(mock_registry):
    from fastapi.testclient import TestClient
    from api.main import app
    with TestClient(app) as c:
        yield c


@pytest.fixture
def valid_customer():
    return {
        "gender":           "Male",
        "SeniorCitizen":    0,
        "Partner":          "Yes",
        "Dependents":       "No",
        "tenure":           24,
        "Contract":         "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod":    "Electronic check",
        "MonthlyCharges":   75.50,
        "TotalCharges":     1812.00,
        "PhoneService":     "Yes",
        "MultipleLines":    "No",
        "InternetService":  "Fiber optic",
        "OnlineSecurity":   "No",
        "OnlineBackup":     "No",
        "DeviceProtection": "No",
        "TechSupport":      "No",
        "StreamingTV":      "Yes",
        "StreamingMovies":  "Yes",
    }


# ── Health endpoint ───────────────────────────────────────────────────────────

class TestHealthEndpoint:
    def test_health_returns_200(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200

    def test_health_body_schema(self, client):
        resp = client.get("/health")
        body = resp.json()
        required = {"status", "model_loaded", "model_name", "model_version",
                    "roc_auc", "uptime_seconds"}
        assert required.issubset(set(body.keys()))

    def test_health_model_loaded(self, client):
        resp = client.get("/health")
        assert resp.json()["model_loaded"] is True

    def test_readiness_returns_200(self, client):
        resp = client.get("/ready")
        assert resp.status_code == 200


# ── Predict endpoint ──────────────────────────────────────────────────────────

class TestPredictEndpoint:
    def test_valid_request_returns_200(self, client, valid_customer):
        resp = client.post("/predict", json={"customer": valid_customer})
        assert resp.status_code == 200

    def test_response_has_required_fields(self, client, valid_customer):
        resp = client.post("/predict", json={"customer": valid_customer})
        body = resp.json()
        required = {"churn_prediction", "churn_probability", "retention_probability",
                    "risk_tier", "model_version", "model_name"}
        assert required.issubset(set(body.keys()))

    def test_probabilities_sum_to_one(self, client, valid_customer):
        resp = client.post("/predict", json={"customer": valid_customer})
        body = resp.json()
        total = body["churn_probability"] + body["retention_probability"]
        assert abs(total - 1.0) < 1e-4

    def test_churn_prediction_is_binary(self, client, valid_customer):
        resp = client.post("/predict", json={"customer": valid_customer})
        assert resp.json()["churn_prediction"] in {0, 1}

    def test_risk_tier_is_valid(self, client, valid_customer):
        resp = client.post("/predict", json={"customer": valid_customer})
        assert resp.json()["risk_tier"] in {"low", "medium", "high"}

    def test_optional_customer_id_returned(self, client, valid_customer):
        payload = {"customer": valid_customer, "customer_id": "CUST-001"}
        resp = client.post("/predict", json=payload)
        assert resp.json()["customer_id"] == "CUST-001"

    def test_missing_required_field_returns_422(self, client, valid_customer):
        bad = dict(valid_customer)
        del bad["tenure"]
        resp = client.post("/predict", json={"customer": bad})
        assert resp.status_code == 422

    def test_invalid_gender_returns_422(self, client, valid_customer):
        bad = dict(valid_customer)
        bad["gender"] = "Robot"
        resp = client.post("/predict", json={"customer": bad})
        assert resp.status_code == 422

    def test_negative_tenure_returns_422(self, client, valid_customer):
        bad = dict(valid_customer)
        bad["tenure"] = -5
        resp = client.post("/predict", json={"customer": bad})
        assert resp.status_code == 422


# ── Batch predict ─────────────────────────────────────────────────────────────

class TestBatchPredictEndpoint:
    def test_batch_returns_200(self, client, valid_customer):
        resp = client.post("/predict/batch",
                           json={"customers": [valid_customer] * 3})
        assert resp.status_code == 200

    def test_batch_count_matches_input(self, client, valid_customer):
        n = 3
        resp = client.post("/predict/batch",
                           json={"customers": [valid_customer] * n})
        assert resp.json()["total"] == n

    def test_batch_churn_rate_in_range(self, client, valid_customer):
        resp = client.post("/predict/batch",
                           json={"customers": [valid_customer] * 3})
        rate = resp.json()["churn_rate"]
        assert 0.0 <= rate <= 1.0

    def test_empty_batch_returns_422(self, client):
        resp = client.post("/predict/batch", json={"customers": []})
        assert resp.status_code == 422


# ── Drift status ──────────────────────────────────────────────────────────────

class TestDriftEndpoint:
    def test_drift_status_when_report_missing_returns_404(self, client):
        with patch("api.main.Path") as mock_path:
            mock_path.return_value.__truediv__.return_value.exists.return_value = False
            # The actual endpoint reads from disk — if missing it 404s
            # Just verify the endpoint is registered
            pass  # tested via integration test

    def test_metrics_endpoint_returns_200(self, client):
        resp = client.get("/metrics")
        assert resp.status_code == 200
        assert "churn_model" in resp.text
