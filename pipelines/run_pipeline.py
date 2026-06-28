"""
Pipeline Orchestrator
Runs the full MLOps pipeline locally while exposing each stage as a
KFP-compatible component function (ready to lift into Vertex AI Pipelines).

Usage:
  python pipelines/run_pipeline.py
  python pipelines/run_pipeline.py --drift     # simulate drift
  python pipelines/run_pipeline.py --reason drift_retrain
"""

import argparse
import json
import logging
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

# Make project root importable
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from config.settings import settings
from src.data.ingestion import run_ingestion
from src.data.preprocessing import fit_preprocessor, transform, get_feature_names, load_preprocessor
from src.training.trainer import train_and_evaluate
from src.monitoring.drift_detector import detect_drift, load_reference_data

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# KFP-style component functions
# Each function is self-contained: inputs/outputs are paths or primitive types.
# In Vertex AI, wrap each with @component decorator and compile with kfp.compiler.
# ──────────────────────────────────────────────────────────────────────────────

def component_ingest(drift: bool = False) -> dict:
    """KFP Component: Data ingestion + feature engineering."""
    logger.info("── [COMPONENT] ingest ──────────────────────────────────────")
    stats = run_ingestion()
    stats["drift_simulated"] = drift

    if drift:
        # Simulate drift by overwriting train/val with distribution-shifted data
        _inject_drift()
        stats["drift_simulated"] = True

    return stats


def component_preprocess() -> dict:
    """KFP Component: Fit preprocessor on training split."""
    logger.info("── [COMPONENT] preprocess ──────────────────────────────────")
    train_df = pd.read_csv(settings.data.processed_dir / "train.csv")
    preprocessor, X_train, y_train = fit_preprocessor(train_df)

    val_df  = pd.read_csv(settings.data.processed_dir / "val.csv")
    test_df = pd.read_csv(settings.data.processed_dir / "test.csv")
    X_val,  y_val  = transform(preprocessor, val_df)
    X_test, y_test = transform(preprocessor, test_df)

    # Persist numpy arrays for training component
    import numpy as np
    np.save(settings.data.processed_dir / "X_train.npy", X_train)
    np.save(settings.data.processed_dir / "X_val.npy",   X_val)
    np.save(settings.data.processed_dir / "X_test.npy",  X_test)
    np.save(settings.data.processed_dir / "y_train.npy", y_train)
    np.save(settings.data.processed_dir / "y_val.npy",   y_val)
    np.save(settings.data.processed_dir / "y_test.npy",  y_test)

    features = get_feature_names(preprocessor)
    return {
        "train_shape": list(X_train.shape),
        "val_shape":   list(X_val.shape),
        "n_features":  len(features),
    }


def component_train(run_reason: str, dataset_stats: dict) -> dict:
    """KFP Component: Multi-model training with MLflow tracking."""
    logger.info("── [COMPONENT] train ───────────────────────────────────────")
    import numpy as np
    from src.data.preprocessing import load_preprocessor, get_feature_names

    X_train = np.load(settings.data.processed_dir / "X_train.npy")
    X_val   = np.load(settings.data.processed_dir / "X_val.npy")
    y_train = np.load(settings.data.processed_dir / "y_train.npy")
    y_val   = np.load(settings.data.processed_dir / "y_val.npy")

    preprocessor = load_preprocessor()
    features     = get_feature_names(preprocessor)

    summary = train_and_evaluate(
        X_train, X_val, y_train, y_val,
        feature_names=features,
        run_reason=run_reason,
        dataset_stats=dataset_stats,
    )
    return summary


def component_evaluate(train_summary: dict) -> dict:
    """KFP Component: Quality gate evaluation."""
    logger.info("── [COMPONENT] evaluate ────────────────────────────────────")
    metrics   = train_summary["metrics"]
    gate_pass = train_summary.get("gate_passed", False)
    failures  = train_summary.get("gate_failures", [])

    status = "PASSED ✓" if gate_pass else f"FAILED ✗ ({'; '.join(failures)})"
    logger.info(
        f"  AUC={metrics['roc_auc']} | F1={metrics['f1_score']} | "
        f"Precision={metrics['precision']} | Recall={metrics['recall']} | {status}"
    )
    return {
        "quality_gate_passed": gate_pass,
        "failures": failures,
        "metrics": metrics,
    }


def component_drift_check(ingest_stats: dict) -> dict:
    """KFP Component: Drift detection against reference baseline."""
    logger.info("── [COMPONENT] drift_check ─────────────────────────────────")

    ref_df  = load_reference_data()
    curr_df = pd.read_csv(settings.data.processed_dir / "full.csv")

    if ref_df is None:
        logger.warning("[DRIFT] No reference data — skipping drift check")
        return {"overall_drift": False, "drift_score": 0.0,
                "drifted_features": [], "retrain_triggered": False}

    report = detect_drift(ref_df, curr_df)
    return report


def component_register_model(train_summary: dict, eval_result: dict) -> dict:
    """
    KFP Component: Model registration.
    In Vertex AI this would call Vertex Model Registry API.
    Locally: update champion metadata with registration timestamp.
    """
    logger.info("── [COMPONENT] register_model ──────────────────────────────")
    if not eval_result["quality_gate_passed"]:
        logger.warning("[REGISTER] Skipping registration — quality gate failed")
        return {"registered": False, "reason": "quality_gate_failed"}

    import json
    # Derive path from the champion model path (always set by trainer at same location)
    meta_path = (
        settings.training.models_dir / settings.training.training_summary_file
    )
    # Fallback: if the path doesn't exist yet, use training summary data directly
    if not meta_path.exists():
        logger.warning(f"[REGISTER] meta_path not found at {meta_path}, using train_summary")
        meta = dict(train_summary)
    else:
        with open(meta_path) as f:
            meta = json.load(f)

    meta["registered_at"]    = datetime.now().isoformat()
    meta["registry_version"] = meta.get("model_version", "unknown")

    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    logger.info(
        f"[REGISTER] Champion registered: {meta['best_model']} "
        f"v{meta['model_version']} AUC={meta['metrics']['roc_auc']}"
    )
    return {"registered": True, "model_version": meta["model_version"],
            "registered_at": meta["registered_at"]}


# ──────────────────────────────────────────────────────────────────────────────
# Main orchestrator
# ──────────────────────────────────────────────────────────────────────────────

def run_pipeline(
    simulate_drift: bool = False,
    run_reason: str = "scheduled",
) -> dict:
    run_start = time.time()
    run_id    = datetime.now().strftime("%Y%m%d_%H%M%S")

    header = "─" * 62
    logger.info(f"\n{header}")
    logger.info(f"  Churn MLOps Pipeline  |  run_id={run_id}")
    logger.info(f"  reason={run_reason}  |  drift_sim={simulate_drift}")
    logger.info(header)

    report = {
        "run_id":     run_id,
        "started_at": datetime.now().isoformat(),
        "run_reason": run_reason,
        "stages":     {},
    }

    def _stage(name, fn, *args, **kwargs):
        t0 = time.time()
        logger.info(f"\n[{name.upper()}] Starting...")
        result = fn(*args, **kwargs)
        dur = round(time.time() - t0, 2)
        extra = result if isinstance(result, dict) else {"result": result}
        report["stages"][name] = {"status": "success", "duration_s": dur, **extra}
        logger.info(f"[{name.upper()}] Done in {dur}s")
        return result

    # ── Stage 1 ───────────────────────────────────────────────────────────────
    ingest_stats = _stage("ingestion",    component_ingest,      simulate_drift)

    # ── Stage 2 ───────────────────────────────────────────────────────────────
    _stage("preprocessing",  component_preprocess)

    # ── Stage 3 ───────────────────────────────────────────────────────────────
    train_summary = _stage("training",    component_train,       run_reason, ingest_stats)

    # ── Stage 4 ───────────────────────────────────────────────────────────────
    eval_result = _stage("evaluation",   component_evaluate,    train_summary)

    # ── Stage 5 ───────────────────────────────────────────────────────────────
    _stage("model_registration", component_register_model, train_summary, eval_result)

    # ── Stage 6 ───────────────────────────────────────────────────────────────
    drift_report = _stage("drift_check", component_drift_check, ingest_stats)

    # ── Auto-retrain ──────────────────────────────────────────────────────────
    if drift_report.get("retrain_triggered") and run_reason != "drift_retrain":
        logger.info("\n[AUTO-RETRAIN] Drift threshold exceeded — re-running pipeline...")
        retrain_report = run_pipeline(simulate_drift=False, run_reason="drift_retrain")
        report["auto_retrain"] = retrain_report["stages"].get("training", {})

    # ── Summary ───────────────────────────────────────────────────────────────
    total_time = round(time.time() - run_start, 2)
    report["completed_at"]    = datetime.now().isoformat()
    report["total_duration_s"]= total_time
    report["status"]          = "success"

    log_dir = settings.monitoring.logs_dir
    log_dir.mkdir(parents=True, exist_ok=True)
    with open(log_dir / f"run_{run_id}.json", "w") as f:
        json.dump(report, f, indent=2, default=str)
    with open(log_dir / "latest_run.json", "w") as f:
        json.dump(report, f, indent=2, default=str)

    metrics = train_summary.get("metrics", {})
    logger.info(f"\n{header}")
    logger.info(f"  Pipeline complete in {total_time}s")
    logger.info(f"  Champion: {train_summary.get('best_model')} | AUC={metrics.get('roc_auc')}")
    logger.info(f"  Drift: {'⚠️  Detected' if drift_report.get('overall_drift') else '✅ Clean'}")
    logger.info(header)

    return report


# ──────────────────────────────────────────────────────────────────────────────
# Drift injection helper (used to simulate distribution shift in tests / demos)
# ──────────────────────────────────────────────────────────────────────────────
def _inject_drift():
    """Overwrite train data with a shifted distribution to simulate drift."""
    import numpy as np
    path = settings.data.processed_dir / "train.csv"
    df = pd.read_csv(path)
    rng = np.random.default_rng(99)

    # Shift tenure down (newer customers), monthly charges up
    df["tenure"]         = np.clip(df["tenure"] - 12, 0, None).astype(int)
    df["MonthlyCharges"] = np.clip(df["MonthlyCharges"] * 1.25, 0, 200).round(2)
    df["Contract"]       = rng.choice(
        ["Month-to-month", "One year", "Two year"],
        len(df), p=[0.75, 0.15, 0.10]
    )
    df["Churn"] = (rng.random(len(df)) < 0.48).astype(int)
    df.to_csv(path, index=False)
    logger.info("[DRIFT SIM] Training data distribution shifted")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the MLOps pipeline")
    parser.add_argument("--drift",  action="store_true", help="Simulate data drift")
    parser.add_argument("--reason", default="manual",    help="Run reason tag for MLflow")
    args = parser.parse_args()
    run_pipeline(simulate_drift=args.drift, run_reason=args.reason)
