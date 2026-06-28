"""
Training Pipeline
- Trains LogisticRegression, RandomForest, GradientBoosting, XGBoost-style GBM
- Full MLflow experiment tracking: params, metrics, artifacts, model registry
- Quality gate enforcement
- Champion model serialisation
"""

import logging
import json
import joblib
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple, Any

import numpy as np
import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, average_precision_score,
    confusion_matrix, classification_report,
)

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from config.settings import settings

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────────────────
# Model registry — add / swap models here without touching pipeline logic
# ──────────────────────────────────────────────────────────────────────────────
def _candidate_models() -> Dict[str, Any]:
    rs = settings.training.random_state
    return {
        "LogisticRegression": LogisticRegression(
            C=1.0, max_iter=1000, solver="lbfgs",
            class_weight="balanced", random_state=rs,
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=200, max_depth=10, min_samples_leaf=4,
            class_weight="balanced", n_jobs=-1, random_state=rs,
        ),
        "GradientBoosting": GradientBoostingClassifier(
            n_estimators=200, learning_rate=0.05, max_depth=5,
            subsample=0.8, random_state=rs,
        ),
    }


# ──────────────────────────────────────────────────────────────────────────────
# Metrics
# ──────────────────────────────────────────────────────────────────────────────
def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
) -> Dict[str, float]:
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    return {
        "accuracy":          round(float(accuracy_score(y_true, y_pred)), 4),
        "precision":         round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall":            round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score":          round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc":           round(float(roc_auc_score(y_true, y_prob)), 4),
        "avg_precision":     round(float(average_precision_score(y_true, y_prob)), 4),
        "true_positives":    int(tp),
        "false_positives":   int(fp),
        "true_negatives":    int(tn),
        "false_negatives":   int(fn),
        "specificity":       round(float(tn / (tn + fp + 1e-9)), 4),
    }


def passes_quality_gate(metrics: Dict[str, float]) -> Tuple[bool, List[str]]:
    cfg = settings.training
    failures = []
    if metrics["roc_auc"]   < cfg.min_roc_auc:
        failures.append(f"roc_auc {metrics['roc_auc']} < {cfg.min_roc_auc}")
    if metrics["f1_score"]  < cfg.min_f1_score:
        failures.append(f"f1_score {metrics['f1_score']} < {cfg.min_f1_score}")
    if metrics["precision"] < cfg.min_precision:
        failures.append(f"precision {metrics['precision']} < {cfg.min_precision}")
    if metrics["recall"]    < cfg.min_recall:
        failures.append(f"recall {metrics['recall']} < {cfg.min_recall}")
    return len(failures) == 0, failures


# ──────────────────────────────────────────────────────────────────────────────
# Core training loop
# ──────────────────────────────────────────────────────────────────────────────
def train_and_evaluate(
    X_train: np.ndarray,
    X_val: np.ndarray,
    y_train: np.ndarray,
    y_val: np.ndarray,
    feature_names: List[str],
    run_reason: str = "scheduled",
    dataset_stats: dict = None,
) -> dict:
    """
    Train all candidate models, track every run in MLflow,
    enforce quality gate, save champion model.
    """
    mlflow.set_tracking_uri(settings.training.mlflow_tracking_uri)
    mlflow.set_experiment(settings.training.experiment_name)

    results = []
    logger.info(f"[TRAIN] Starting run — reason={run_reason} | "
                f"train={len(X_train):,} | val={len(X_val):,}")

    for model_name, model in _candidate_models().items():
        with mlflow.start_run(run_name=f"{model_name}_{run_reason}") as run:
            run_id = run.info.run_id

            # — Train —
            model.fit(X_train, y_train)
            y_pred = model.predict(X_val)
            y_prob = model.predict_proba(X_val)[:, 1]
            metrics = compute_metrics(y_val, y_pred, y_prob)
            gate_pass, gate_failures = passes_quality_gate(metrics)

            # — MLflow logging —
            mlflow.log_params({
                "model_type":    model_name,
                "run_reason":    run_reason,
                "train_size":    len(X_train),
                "val_size":      len(X_val),
                "n_features":    len(feature_names),
                "random_state":  settings.training.random_state,
            })
            mlflow.log_params(model.get_params())
            mlflow.log_metrics(metrics)
            mlflow.log_metric("quality_gate_passed", int(gate_pass))

            if dataset_stats:
                mlflow.log_params({
                    "dataset_churn_rate": dataset_stats.get("churn_rate", "?"),
                    "dataset_rows":       dataset_stats.get("processed_rows", "?"),
                })

            # Log feature importances when available
            if hasattr(model, "feature_importances_"):
                fi = dict(zip(feature_names, model.feature_importances_.tolist()))
                top5 = sorted(fi.items(), key=lambda x: x[1], reverse=True)[:5]
                mlflow.log_params({f"top_feat_{i+1}": f"{n}={v:.4f}" for i,(n,v) in enumerate(top5)})

            mlflow.sklearn.log_model(model, artifact_path="model")

            logger.info(
                f"  [{model_name}] AUC={metrics['roc_auc']} F1={metrics['f1_score']} "
                f"Gate={'✓' if gate_pass else '✗'} RunID={run_id[:8]}"
            )

            results.append({
                "model_name":  model_name,
                "run_id":      run_id,
                "metrics":     metrics,
                "gate_passed": gate_pass,
                "gate_failures": gate_failures,
                "model_obj":   model,
            })

    # ── Champion selection ────────────────────────────────────────────────────
    # Prefer models that passed the gate; among those, pick highest AUC
    gate_passing = [r for r in results if r["gate_passed"]]
    candidate_pool = gate_passing if gate_passing else results
    best = max(candidate_pool, key=lambda r: r["metrics"]["roc_auc"])

    logger.info(f"[TRAIN] Champion: {best['model_name']} AUC={best['metrics']['roc_auc']}")

    # ── Persist ───────────────────────────────────────────────────────────────
    models_dir = settings.training.models_dir
    joblib.dump(best["model_obj"], models_dir / settings.training.champion_filename)

    summary = {
        "timestamp":    datetime.now().isoformat(),
        "run_reason":   run_reason,
        "best_model":   best["model_name"],
        "best_run_id":  best["run_id"],
        "metrics":      best["metrics"],
        "gate_passed":  best["gate_passed"],
        "gate_failures":best["gate_failures"],
        "model_version": datetime.now().strftime("%Y%m%d_%H%M%S"),
        "all_results": [
            {"model": r["model_name"], "metrics": r["metrics"],
             "gate_passed": r["gate_passed"]} for r in results
        ],
    }
    with open(models_dir / settings.training.training_summary_file, "w") as f:
        json.dump(summary, f, indent=2)

    return summary
