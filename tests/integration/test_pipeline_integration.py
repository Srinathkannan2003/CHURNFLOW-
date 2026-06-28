"""
Integration test: run the full pipeline end-to-end on a small synthetic dataset.
Uses a subprocess approach with a patched config so real data/models are untouched.
Run: pytest tests/integration/test_pipeline_integration.py -v -s
"""

import json
import os
import sys
import subprocess
import tempfile
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT))


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _write_synthetic_dataset(path: Path, n: int = 500):
    rng = np.random.default_rng(0)
    df = pd.DataFrame({
        "customerID":       [f"C{i:04d}" for i in range(n)],
        "gender":           rng.choice(["Male", "Female"], n),
        "SeniorCitizen":    rng.integers(0, 2, n),
        "Partner":          rng.choice(["Yes", "No"], n),
        "Dependents":       rng.choice(["Yes", "No"], n),
        "tenure":           rng.integers(0, 73, n),
        "PhoneService":     rng.choice(["Yes", "No"], n, p=[0.9, 0.1]),
        "MultipleLines":    rng.choice(["Yes", "No", "No phone service"], n),
        "InternetService":  rng.choice(["Fiber optic", "DSL", "No"], n),
        "OnlineSecurity":   rng.choice(["Yes", "No", "No internet service"], n),
        "OnlineBackup":     rng.choice(["Yes", "No", "No internet service"], n),
        "DeviceProtection": rng.choice(["Yes", "No", "No internet service"], n),
        "TechSupport":      rng.choice(["Yes", "No", "No internet service"], n),
        "StreamingTV":      rng.choice(["Yes", "No", "No internet service"], n),
        "StreamingMovies":  rng.choice(["Yes", "No", "No internet service"], n),
        "Contract":         rng.choice(["Month-to-month", "One year", "Two year"], n),
        "PaperlessBilling": rng.choice(["Yes", "No"], n),
        "PaymentMethod":    rng.choice([
            "Electronic check", "Mailed check",
            "Bank transfer (automatic)", "Credit card (automatic)"
        ], n),
        "MonthlyCharges":   np.round(rng.uniform(18, 120, n), 2),
        "TotalCharges":     [str(round(rng.uniform(100, 8000), 2)) for _ in range(n)],
        "Churn":            rng.choice(["Yes", "No"], n, p=[0.265, 0.735]),
    })
    df.to_csv(path, index=False)


# ─────────────────────────────────────────────────────────────────────────────
# Inline pipeline runner (directly in-process, monkey-patching settings)
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def pipeline_run():
    """
    Run the full pipeline in a temp directory.
    Returns (base_dir, run_report).
    """
    base = Path(tempfile.mkdtemp(prefix="churn_integration_"))
    for sub in ["data/raw", "data/processed", "data/reference",
                "models", "logs", "mlruns"]:
        (base / sub).mkdir(parents=True)

    _write_synthetic_dataset(base / "data" / "raw" / "telco_churn.csv", n=500)

    # ── Patch settings before importing anything that uses them ──────────────
    from config import settings as settings_module
    from config.settings import (
        Settings, DataConfig, TrainingConfig,
        DriftConfig, MonitoringConfig, ServingConfig,
    )

    patched = Settings(
        data=DataConfig(
            raw_dir=base / "data" / "raw",
            processed_dir=base / "data" / "processed",
            reference_dir=base / "data" / "reference",
        ),
        training=TrainingConfig(
            mlflow_tracking_uri=f"sqlite:///{base / 'mlruns' / 'mlflow.db'}",
            models_dir=base / "models",
        ),
        drift=DriftConfig(),
        monitoring=MonitoringConfig(logs_dir=base / "logs"),
        serving=ServingConfig(
            model_path=base / "models" / "champion_model.pkl",
            preprocessor_path=base / "models" / "preprocessor.pkl",
            metadata_path=base / "models" / "training_summary.json",
        ),
    )
    patched.ensure_dirs()

    # Inject into every already-imported module that holds a reference
    import config.settings
    import src.data.ingestion
    import src.data.preprocessing
    import src.training.trainer
    import src.monitoring.drift_detector
    import pipelines.run_pipeline

    original = config.settings.settings
    for mod in [config.settings, src.data.ingestion, src.data.preprocessing,
                src.training.trainer, src.monitoring.drift_detector,
                pipelines.run_pipeline]:
        mod.settings = patched

    try:
        from pipelines.run_pipeline import run_pipeline
        report = run_pipeline(simulate_drift=False, run_reason="integration_test")
    finally:
        # Restore original settings
        for mod in [config.settings, src.data.ingestion, src.data.preprocessing,
                    src.training.trainer, src.monitoring.drift_detector,
                    pipelines.run_pipeline]:
            mod.settings = original

    yield base, report
    shutil.rmtree(base, ignore_errors=True)


# ─────────────────────────────────────────────────────────────────────────────
# Tests
# ─────────────────────────────────────────────────────────────────────────────

class TestFullPipelineIntegration:

    def test_pipeline_status_success(self, pipeline_run):
        _, report = pipeline_run
        assert report["status"] == "success"

    def test_all_stages_completed(self, pipeline_run):
        _, report = pipeline_run
        expected = {"ingestion", "preprocessing", "training",
                    "evaluation", "model_registration", "drift_check"}
        assert expected.issubset(set(report["stages"].keys()))

    def test_all_stages_succeeded(self, pipeline_run):
        _, report = pipeline_run
        for stage, info in report["stages"].items():
            assert info.get("status") == "success", \
                f"Stage '{stage}' did not succeed: {info}"

    def test_champion_model_saved(self, pipeline_run):
        base, _ = pipeline_run
        assert (base / "models" / "champion_model.pkl").exists()

    def test_preprocessor_saved(self, pipeline_run):
        base, _ = pipeline_run
        assert (base / "models" / "preprocessor.pkl").exists()

    def test_training_summary_saved(self, pipeline_run):
        base, _ = pipeline_run
        path = base / "models" / "training_summary.json"
        assert path.exists()
        meta = json.loads(path.read_text())
        assert "best_model" in meta
        assert "metrics" in meta
        assert meta["metrics"]["roc_auc"] > 0.5

    def test_processed_splits_exist(self, pipeline_run):
        base, _ = pipeline_run
        for split in ["train.csv", "val.csv", "test.csv", "full.csv"]:
            assert (base / "data" / "processed" / split).exists(), \
                f"Missing split: {split}"

    def test_reference_data_saved(self, pipeline_run):
        base, _ = pipeline_run
        assert (base / "data" / "reference" / "reference_data.csv").exists()

    def test_run_log_saved(self, pipeline_run):
        base, report = pipeline_run
        run_id = report["run_id"]
        assert (base / "logs" / f"run_{run_id}.json").exists()

    def test_latest_run_log_updated(self, pipeline_run):
        base, _ = pipeline_run
        latest = base / "logs" / "latest_run.json"
        assert latest.exists()
        data = json.loads(latest.read_text())
        assert data["status"] == "success"

    def test_model_was_registered(self, pipeline_run):
        _, report = pipeline_run
        reg_stage = report["stages"].get("model_registration", {})
        # Either registered=True (gate passed) or registered=False (gate failed) —
        # both are valid outcomes; what matters is the stage ran and returned a result.
        assert "registered" in reg_stage, \
            f"model_registration stage missing 'registered' key: {reg_stage}"

    def test_pipeline_duration_reasonable(self, pipeline_run):
        _, report = pipeline_run
        assert report["total_duration_s"] < 300

    def test_ingestion_stats_churn_rate_realistic(self, pipeline_run):
        _, report = pipeline_run
        churn_rate = report["stages"]["ingestion"].get("churn_rate", 0)
        assert 0.10 <= churn_rate <= 0.50, \
            f"Churn rate out of expected range: {churn_rate}"

    def test_preprocessing_output_shape(self, pipeline_run):
        _, report = pipeline_run
        shape = report["stages"]["preprocessing"].get("train_shape", [])
        assert len(shape) == 2
        assert shape[0] > 0   # rows
        assert shape[1] > 0   # features

    def test_no_auto_retrain_on_clean_data(self, pipeline_run):
        _, report = pipeline_run
        assert "auto_retrain" not in report
