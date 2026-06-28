# Churn MLOps Platform by Srinath Kannan 

![Python](https://img.shields.io/badge/Python-3.11-blue)
![MLflow](https://img.shields.io/badge/MLflow-2.11-orange)
![FastAPI](https://img.shields.io/badge/FastAPI-0.110-green)
![Tests](https://img.shields.io/badge/tests-67%20passed-brightgreen)
![Coverage](https://img.shields.io/badge/coverage-72%25-yellow)
![Docker](https://img.shields.io/badge/Docker-ready-blue)
![Kubernetes](https://img.shields.io/badge/Kubernetes-GKE-326CE5)

Production-grade ML platform for customer churn prediction on the **IBM Telco dataset** (7,043 real customers). Built to demonstrate Google SWE III AI/ML-level ML infrastructure engineering.

---

## What this demonstrates

| Competency | Implementation |
|---|---|
| ML Infrastructure | KFP-compatible pipeline components, Vertex AI-ready |
| Model Deployment | FastAPI + Docker + Kubernetes with HPA |
| Experiment Tracking | MLflow with SQLite/PostgreSQL backend |
| Data Processing | sklearn ColumnTransformer, feature engineering |
| Drift Detection | KS-test + PSI, automated retraining trigger |
| CI/CD | GitHub Actions: lint → test → build → deploy |
| Monitoring | Prometheus metrics + Grafana dashboards |
| Testing | 67 tests, 72% coverage: unit + API + integration |
| Cloud Engineering | Vertex AI Pipelines, GKE, GCR |

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                     MLOps Pipeline                              │
│                                                                 │
│  Raw CSV  →  Ingest  →  Preprocess  →  Train  →  Evaluate      │
│                ↓                          ↓          ↓          │
│           Reference                   MLflow    Quality Gate   │
│              Data                    Tracking       ↓          │
│                ↑                                 Register       │
│           Drift Check  ─── drift? ───→ Auto-Retrain            │
└─────────────────────────────────────────────────────────────────┘
                                │
                         Champion Model
                                │
┌─────────────────────────────────────────────────────────────────┐
│                     Serving Layer                               │
│                                                                 │
│  FastAPI  ──  /predict  ──  ModelRegistry  ──  Champion.pkl    │
│    │          /batch                                            │
│    │          /health                                           │
│    └──────  /metrics  ──  Prometheus  ──  Grafana              │
└─────────────────────────────────────────────────────────────────┘
```

---

## Quick Start

### 1. Install

```bash
git clone https://github.com/YOUR_USERNAME/churn-mlops-platform
cd churn-mlops-platform
pip install -r requirements.txt
```

### 2. Get the dataset

```bash
# Downloads the real IBM Telco dataset from GitHub (7,043 rows)
python scripts/download_dataset.py

# Or generate a synthetic replica offline
python scripts/download_dataset.py --synthetic
```

### 3. Run the pipeline

```bash
# Full pipeline: ingest → preprocess → train → evaluate → register → drift check
python pipelines/run_pipeline.py

# Simulate data drift → triggers auto-retraining
python pipelines/run_pipeline.py --drift
```

### 4. View MLflow experiments

```bash
mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db
# → http://localhost:5000
```

### 5. Start the prediction API

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8080 --reload
# → http://localhost:8080/docs
```

### 6. Test a prediction

```bash
curl -X POST http://localhost:8080/predict \
  -H "Content-Type: application/json" \
  -d '{
    "customer_id": "CUST-001",
    "customer": {
      "gender": "Male", "SeniorCitizen": 0,
      "Partner": "Yes", "Dependents": "No",
      "tenure": 6, "Contract": "Month-to-month",
      "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check",
      "MonthlyCharges": 79.85, "TotalCharges": 479.10,
      "PhoneService": "Yes", "MultipleLines": "No",
      "InternetService": "Fiber optic",
      "OnlineSecurity": "No", "OnlineBackup": "No",
      "DeviceProtection": "No", "TechSupport": "No",
      "StreamingTV": "Yes", "StreamingMovies": "Yes"
    }
  }'
```

---

## Full Stack (Docker)

```bash
docker-compose up
```

Starts:
- **API** → `localhost:8080` (FastAPI docs at `/docs`)
- **MLflow** → `localhost:5001`
- **Prometheus** → `localhost:9090`
- **Grafana** → `localhost:3000` (admin/admin)

---

## Running Tests

```bash
# All tests with coverage report
pytest tests/ --cov=src --cov=api --cov=pipelines --cov-report=term-missing

# Specific suites
pytest tests/unit/           # fast, no I/O
pytest tests/api/            # FastAPI with TestClient
pytest tests/integration/    # full end-to-end (~40s)
```

---

## Project Structure

```
churn-mlops-platform/
│
├── config/
│   └── settings.py              # Single source of truth for all config
│
├── src/
│   ├── data/
│   │   ├── ingestion.py         # Load, clean, feature engineer, split
│   │   └── preprocessing.py     # ColumnTransformer: scale + encode
│   ├── training/
│   │   └── trainer.py           # Multi-model train, MLflow tracking, quality gate
│   └── monitoring/
│       ├── drift_detector.py    # KS-test + PSI drift detection
│       └── metrics.py           # Prometheus counters, histograms, gauges
│
├── api/
│   ├── main.py                  # FastAPI app: /predict /batch /health /metrics
│   ├── model_loader.py          # Singleton model registry
│   └── schemas.py               # Pydantic request/response validation
│
├── pipelines/
│   ├── run_pipeline.py          # Local orchestrator + KFP-compatible components
│   └── vertex/
│       └── vertex_pipeline.py   # Vertex AI KFP pipeline + compiler
│
├── tests/
│   ├── unit/                    # Data, drift, training unit tests
│   ├── api/                     # FastAPI endpoint tests
│   └── integration/             # Full pipeline end-to-end tests
│
├── k8s/
│   ├── deployment.yaml          # Deployment with probes + resource limits
│   ├── service.yaml             # ClusterIP Service + Ingress + HPA
│   └── configmap.yaml           # Environment config
│
├── monitoring/
│   ├── prometheus/prometheus.yml
│   └── grafana/provisioning/
│
├── .github/workflows/ci.yml     # Lint → Test → Security → Docker → Deploy
├── Dockerfile                   # Multi-stage build
├── docker-compose.yml           # Full local stack
└── scripts/
    └── download_dataset.py      # Real dataset download + synthetic fallback
```

---

## Deployment (GKE)

```bash
# 1. Build and push image
docker build -t gcr.io/YOUR_PROJECT/churn-mlops:latest .
docker push gcr.io/YOUR_PROJECT/churn-mlops:latest

# 2. Create namespace
kubectl create namespace mlops

# 3. Apply manifests
kubectl apply -f k8s/configmap.yaml
kubectl apply -f k8s/deployment.yaml
kubectl apply -f k8s/service.yaml   # includes Ingress + HPA

# 4. Verify
kubectl get pods -n mlops
kubectl get hpa -n mlops
```

---

## Vertex AI Pipelines (Cloud)

```bash
# Compile pipeline to JSON
python pipelines/vertex/vertex_pipeline.py --compile-only --output pipeline.json

# Submit to Vertex AI
python pipelines/vertex/vertex_pipeline.py --run \
  --project YOUR_GCP_PROJECT \
  --region us-central1
```

---
