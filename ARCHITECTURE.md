# Architecture

## System Components

```
┌──────────────────────────────────────────────────────────────────────────────┐
│                         DATA LAYER                                           │
│                                                                              │
│  IBM Telco CSV ──► download_dataset.py ──► data/raw/telco_churn.csv         │
│                                                                              │
│  src/data/ingestion.py                                                       │
│    load_raw_data()       Validates 21 required columns                       │
│    clean_data()          Coerces TotalCharges, binarises target              │
│    engineer_features()   tenure_group, num_services, has_internet,           │
│                          charges_per_month_ratio, is_high_value              │
│    split_dataset()       Stratified 70/10/20 train/val/test                  │
│                                                                              │
│  src/data/preprocessing.py                                                   │
│    build_preprocessor()  ColumnTransformer:                                  │
│                            numeric  → StandardScaler                         │
│                            binary   → OrdinalEncoder                         │
│                            ohe_cols → OneHotEncoder                          │
│                          Output: 49 features                                 │
└──────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│                       TRAINING LAYER                                         │
│                                                                              │
│  src/training/trainer.py                                                     │
│                                                                              │
│  Candidate models (all trained per run):                                     │
│    LogisticRegression   — C=1.0, class_weight=balanced                       │
│    RandomForest         — 200 trees, max_depth=10                            │
│    GradientBoosting     — 200 estimators, lr=0.05, subsample=0.8             │
│                                                                              │
│  Per-run MLflow logging:                                                     │
│    params:   model_type, train_size, n_features, hyperparams                 │
│    metrics:  accuracy, precision, recall, f1, roc_auc, avg_precision,        │
│              specificity, TP, FP, TN, FN                                     │
│    artifacts: serialised sklearn model                                       │
│                                                                              │
│  Quality gate (configurable thresholds):                                     │
│    roc_auc   ≥ 0.75                                                          │
│    f1_score  ≥ 0.55                                                          │
│    precision ≥ 0.55                                                          │
│    recall    ≥ 0.55                                                          │
│                                                                              │
│  Champion selection: highest AUC among gate-passing models                  │
│  Output: models/champion_model.pkl + models/training_summary.json           │
└──────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│                      MONITORING LAYER                                        │
│                                                                              │
│  src/monitoring/drift_detector.py                                            │
│                                                                              │
│  Method 1 — Kolmogorov-Smirnov test (per feature):                          │
│    H0: reference and current come from same distribution                     │
│    Reject if p-value < 0.05                                                  │
│                                                                              │
│  Method 2 — Population Stability Index (per feature):                       │
│    PSI = Σ (cur% - ref%) × ln(cur%/ref%)                                    │
│    PSI > 0.20 → significant shift                                            │
│                                                                              │
│  Method 3 — Target drift:                                                   │
│    |current_churn_rate - reference_churn_rate| > 0.08                       │
│                                                                              │
│  Trigger: drift_score > 0.30 OR target_drift=True                           │
│    drift_score = drifted_features / total_monitored_features                 │
│                                                                              │
│  src/monitoring/metrics.py  (Prometheus)                                     │
│    churn_model_predictions_total          Counter [endpoint, status]         │
│    churn_model_prediction_latency_seconds Histogram [endpoint]               │
│    churn_model_prediction_probability     Histogram                          │
│    churn_model_drift_score                Gauge                              │
│    churn_model_roc_auc                    Gauge                              │
│    churn_model_active_requests            Gauge                              │
└──────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│                       SERVING LAYER                                          │
│                                                                              │
│  api/main.py  (FastAPI)                                                      │
│    GET  /health          Liveness — model_name, version, AUC, uptime        │
│    GET  /ready           Readiness probe (Kubernetes)                        │
│    POST /predict         Single inference with risk tier                     │
│    POST /predict/batch   Up to 1000 customers per request                   │
│    GET  /drift/status    Latest drift report                                 │
│    GET  /metrics         Prometheus scrape endpoint                          │
│                                                                              │
│  api/schemas.py  (Pydantic v2)                                               │
│    CustomerFeatures  — 19 validated fields, enum constraints                 │
│    PredictionResponse — churn_probability, risk_tier (low/med/high)         │
│    BatchPredictionResponse — churn_rate across batch                         │
│                                                                              │
│  api/model_loader.py  (Singleton)                                            │
│    ModelRegistry.load()         joblib.load at startup                       │
│    ModelRegistry.predict()      feature engineer → preprocess → infer       │
│    ModelRegistry.predict_batch()  vectorised batch inference                 │
└──────────────────────────────────────────────────────────────────────────────┘
```

---

## Pipeline Sequence Diagram

```
User/Scheduler          Orchestrator          MLflow           Disk
     │                       │                   │               │
     │──── run_pipeline() ───►│                   │               │
     │                       │                   │               │
     │               [INGEST]│                   │               │
     │                       │──────────────────────────── load CSV ──►│
     │                       │◄──────────────────────── 7,043 rows ────│
     │                       │──────────────── save processed splits ──►│
     │                       │                   │               │
     │              [PREPROCESS]                 │               │
     │                       │──── fit ColumnTransformer ────────►│
     │                       │◄────── preprocessor.pkl saved ─────│
     │                       │                   │               │
     │               [TRAIN] │                   │               │
     │                       │── start_run() ───►│               │
     │                       │   (×3 models)     │               │
     │                       │── log_params() ──►│               │
     │                       │── log_metrics() ──►               │
     │                       │── log_model() ───►│               │
     │                       │◄── run_id ─────────               │
     │                       │──────────────── save champion.pkl ─►│
     │                       │                   │               │
     │              [EVALUATE]                   │               │
     │                       │── quality gate check              │
     │                       │── (AUC/F1/P/R thresholds)         │
     │                       │                   │               │
     │             [REGISTER]│                   │               │
     │                       │──────── update training_summary.json ──►│
     │                       │                   │               │
     │          [DRIFT CHECK]│                   │               │
     │                       │──────── load reference_data.csv ───►│
     │                       │◄──── reference dataframe ──────────│
     │                       │── KS test + PSI per feature        │
     │                       │── target drift check               │
     │                       │──────────── save drift_report.json ─►│
     │                       │                   │               │
     │    [AUTO-RETRAIN if   │                   │               │
     │      drift detected]  │                   │               │
     │                       │── run_pipeline(reason=drift_retrain)  │
     │                       │                   │               │
     │◄── run_report ─────────                   │               │
```

---

## Inference Sequence

```
Client                  FastAPI               ModelRegistry        sklearn
  │                        │                       │                  │
  │── POST /predict ───────►│                       │                  │
  │   {customer: {...}}     │                       │                  │
  │                        │── validate schema     │                  │
  │                        │   (Pydantic)          │                  │
  │                        │                       │                  │
  │                        │── registry.predict() ─►│                  │
  │                        │                       │── engineer_features()
  │                        │                       │── preprocessor.transform()
  │                        │                       │── model.predict_proba() ──►│
  │                        │                       │◄── [prob_class_0, prob_class_1]
  │                        │                       │── risk_tier(prob)  │
  │                        │◄── (prob, pred, tier) ─│                  │
  │                        │                       │                  │
  │                        │── observe(prob) [Prometheus Histogram]   │
  │                        │── increment counter                      │
  │                        │── record latency                         │
  │                        │                                          │
  │◄── 200 {               │                                          │
  │  churn_prediction: 1,  │                                          │
  │  churn_probability: 0.73,                                         │
  │  retention_probability: 0.27,                                     │
  │  risk_tier: "high",    │                                          │
  │  model_version: "...", │                                          │
  │  model_name: "..."     │                                          │
  │}                       │                                          │
```

---

## Kubernetes Deployment Architecture

```
Internet
    │
    ▼
[Ingress Controller]  (nginx, TLS terminated)
churn-api.example.com
    │
    ▼
[Service: ClusterIP]  port 80 → 8080
    │
    ├──► [Pod 1: churn-api]   ──► /app/models (PVC, ReadOnly)
    ├──► [Pod 2: churn-api]   ──► /app/models (PVC, ReadOnly)
    └──► [Pod N: churn-api]   (HPA: 2–10 pods, CPU 70% / Mem 80%)

Each Pod:
  - readinessProbe: GET /ready   (blocks traffic until model loaded)
  - livenessProbe:  GET /health  (restarts crashed pods)
  - resources:      250m–1000m CPU | 512Mi–1Gi RAM
  - securityContext: runAsNonRoot=true
```

---

## Vertex AI Pipeline DAG

```
ingest_data_component
        │
        ├──────────────────────────┐
        ▼                          ▼
preprocess_component       drift_check_component
        │                          │
        ▼                    retrain_triggered?
train_component                    │
        │                          └──► (re-queue pipeline)
        ▼
evaluate_component
  quality_gate_passed?
        │
        └── True ──► (deploy to Vertex AI Endpoint)
        └── False ──► (alert, no deployment)
```

---

## Key Design Decisions

**1. KFP-compatible component functions**
Each pipeline stage is a standalone function with typed inputs/outputs. This means the same Python code runs locally (via `run_pipeline.py`) and in Vertex AI (wrapped with `@component` decorator). No code duplication.

**2. Champion/challenger model selection**
All three models train every run. The one with the highest AUC that also passes all quality gate thresholds becomes champion. This makes model selection reproducible and auditable via MLflow.

**3. Dual drift signals (KS + PSI)**
KS-test catches distributional shape changes; PSI catches magnitude of shift. Using both reduces false negatives — a feature can pass KS but still show meaningful PSI shift (e.g. gradual mean drift within the same distribution shape).

**4. Stateless serving**
The API loads the model once at startup and holds it in memory. No database calls on the hot path. Preprocessing is embedded in the model registry's `predict()` method so the API container is self-contained.

**5. Pydantic v2 validation at the boundary**
All 19 customer fields are validated with type constraints, regex patterns, and cross-field validators before reaching the model. Invalid inputs return 422 with a clear error — they never reach the model.

**6. Multi-stage Docker build**
The `builder` stage installs all packages; the `runtime` stage copies only the compiled artifacts. This halves the final image size and avoids shipping gcc/build tools to production.
