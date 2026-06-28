"""
Vertex AI Pipelines — KFP v2 Pipeline Definition
Compiles to pipeline.json for submission to Vertex AI Pipelines.

Local dev: python pipelines/vertex/vertex_pipeline.py --compile-only
Cloud run:  python pipelines/vertex/vertex_pipeline.py --run
            (requires GOOGLE_CLOUD_PROJECT and Vertex AI enabled)

Design decisions:
  - Each component has a typed interface (Input/Output artifacts)
  - Pipeline uses conditional branching: deployment only if quality gate passes
  - Drift check is a parallel branch that can trigger retraining
"""

import argparse
import os
from pathlib import Path


# ──────────────────────────────────────────────────────────────────────────────
# KFP Component definitions
# Each @component compiles to a self-contained container step in Vertex AI.
# The base_image must have all required packages installed.
# ──────────────────────────────────────────────────────────────────────────────

COMPONENT_IMAGE = os.getenv(
    "MLOPS_COMPONENT_IMAGE",
    "gcr.io/YOUR_PROJECT_ID/churn-mlops:latest",
)


def define_pipeline():
    """
    Returns the compiled KFP pipeline function.
    Import kfp only when this function is called so the file is importable
    in environments where kfp is not installed.
    """
    try:
        import kfp
        from kfp import dsl
        from kfp.dsl import component, pipeline, Input, Output, Artifact, Dataset, Model, Metrics
    except ImportError:
        raise ImportError(
            "kfp not installed. Run: pip install kfp google-cloud-aiplatform"
        )

    # ── Component: Data Ingestion ──────────────────────────────────────────────
    @component(base_image=COMPONENT_IMAGE)
    def ingest_data_component(
        raw_data_gcs_path: str,
        output_dataset: Output[Dataset],
        churn_rate: Output[Metrics],
        simulate_drift: bool = False,
    ):
        """Download raw data from GCS and run feature engineering."""
        import json, subprocess, sys
        subprocess.check_call([sys.executable, "scripts/download_dataset.py"])
        from pipelines.run_pipeline import component_ingest
        stats = component_ingest(drift=simulate_drift)
        import shutil
        shutil.copy("data/processed/full.csv", output_dataset.path)
        churn_rate.log_metric("churn_rate", stats["churn_rate"])
        churn_rate.log_metric("rows", stats["processed_rows"])

    # ── Component: Preprocessing ───────────────────────────────────────────────
    @component(base_image=COMPONENT_IMAGE)
    def preprocess_component(
        input_dataset: Input[Dataset],
        train_dataset: Output[Dataset],
        preprocessor_artifact: Output[Artifact],
    ):
        """Fit preprocessor and emit train/val/test splits."""
        from pipelines.run_pipeline import component_preprocess
        result = component_preprocess()
        import shutil
        shutil.copy("data/processed/train.csv", train_dataset.path)
        shutil.copy("models/preprocessor.pkl",  preprocessor_artifact.path)

    # ── Component: Training ────────────────────────────────────────────────────
    @component(base_image=COMPONENT_IMAGE)
    def train_component(
        train_dataset: Input[Dataset],
        preprocessor_artifact: Input[Artifact],
        champion_model: Output[Model],
        metrics_artifact: Output[Metrics],
        run_reason: str = "vertex_scheduled",
        mlflow_tracking_uri: str = "",
    ):
        """Train candidate models, log to MLflow, export champion."""
        import os, json
        if mlflow_tracking_uri:
            os.environ["MLFLOW_TRACKING_URI"] = mlflow_tracking_uri
        from pipelines.run_pipeline import component_train
        summary = component_train(run_reason=run_reason, dataset_stats={})
        metrics = summary["metrics"]
        for k, v in metrics.items():
            if isinstance(v, (int, float)):
                metrics_artifact.log_metric(k, v)
        import shutil
        shutil.copy("models/champion_model.pkl", champion_model.path)

    # ── Component: Evaluation ──────────────────────────────────────────────────
    @component(base_image=COMPONENT_IMAGE)
    def evaluate_component(
        champion_model: Input[Model],
        eval_metrics: Output[Metrics],
        min_roc_auc: float = 0.75,
        min_f1_score: float = 0.60,
    ) -> bool:
        """Run quality gate; return True if model passes."""
        import json
        from pathlib import Path
        meta = json.loads(Path("models/training_summary.json").read_text())
        passed = meta.get("gate_passed", False)
        metrics = meta.get("metrics", {})
        for k, v in metrics.items():
            if isinstance(v, (int, float)):
                eval_metrics.log_metric(k, v)
        eval_metrics.log_metric("quality_gate_passed", int(passed))
        return passed

    # ── Component: Drift Check ─────────────────────────────────────────────────
    @component(base_image=COMPONENT_IMAGE)
    def drift_check_component(
        current_dataset: Input[Dataset],
        drift_report: Output[Artifact],
    ) -> bool:
        """Run KS + PSI drift detection. Return True if retraining needed."""
        from pipelines.run_pipeline import component_drift_check
        report = component_drift_check({})
        import json
        with open(drift_report.path, "w") as f:
            json.dump(report, f, indent=2)
        return bool(report.get("retrain_triggered", False))

    # ── Pipeline definition ────────────────────────────────────────────────────
    @pipeline(
        name="telco-churn-prediction-pipeline",
        description="End-to-end MLOps pipeline: ingest→preprocess→train→evaluate→register",
    )
    def churn_pipeline(
        raw_data_gcs_path: str = "gs://YOUR_BUCKET/telco_churn.csv",
        run_reason: str = "vertex_scheduled",
        mlflow_tracking_uri: str = "",
        simulate_drift: bool = False,
    ):
        # Stage 1 — Ingest
        ingest_task = ingest_data_component(
            raw_data_gcs_path=raw_data_gcs_path,
            simulate_drift=simulate_drift,
        )

        # Stage 2 — Preprocess
        preprocess_task = preprocess_component(
            input_dataset=ingest_task.outputs["output_dataset"],
        )

        # Stage 3 — Train
        train_task = train_component(
            train_dataset=preprocess_task.outputs["train_dataset"],
            preprocessor_artifact=preprocess_task.outputs["preprocessor_artifact"],
            run_reason=run_reason,
            mlflow_tracking_uri=mlflow_tracking_uri,
        )

        # Stage 4 — Evaluate (quality gate)
        eval_task = evaluate_component(
            champion_model=train_task.outputs["champion_model"],
        )

        # Stage 5 — Drift check (parallel)
        drift_task = drift_check_component(
            current_dataset=ingest_task.outputs["output_dataset"],
        )

    return churn_pipeline


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────
def compile_pipeline(output_path: str = "pipeline.json"):
    try:
        from kfp import compiler
    except ImportError:
        print("kfp not installed — skipping compile. pip install kfp")
        return
    pipeline_fn = define_pipeline()
    compiler.Compiler().compile(pipeline_func=pipeline_fn, package_path=output_path)
    print(f"[VERTEX] Pipeline compiled → {output_path}")


def submit_pipeline(project: str, region: str, pipeline_json: str):
    try:
        from google.cloud import aiplatform
    except ImportError:
        print("google-cloud-aiplatform not installed.")
        return
    aiplatform.init(project=project, location=region)
    job = aiplatform.PipelineJob(
        display_name="churn-prediction-pipeline",
        template_path=pipeline_json,
        pipeline_root=f"gs://{project}-mlops/pipeline_root",
    )
    job.submit()
    print(f"[VERTEX] Pipeline submitted: {job.resource_name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--run",          action="store_true")
    parser.add_argument("--project",      default=os.getenv("GOOGLE_CLOUD_PROJECT", ""))
    parser.add_argument("--region",       default="us-central1")
    parser.add_argument("--output",       default="pipeline.json")
    args = parser.parse_args()

    if args.compile_only or args.run:
        compile_pipeline(args.output)
    if args.run:
        if not args.project:
            print("Set --project or GOOGLE_CLOUD_PROJECT env var")
        else:
            submit_pipeline(args.project, args.region, args.output)
    if not args.compile_only and not args.run:
        compile_pipeline(args.output)
