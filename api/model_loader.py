"""
Model Loader
Loads the champion model + preprocessor at API startup.
Exposes a singleton ModelRegistry used by prediction endpoints.
Reloads automatically when a new champion is written to disk.
"""

import logging
import json
import time
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config.settings import settings
from src.data.preprocessing import OHE_COLS, BINARY_COLS, NUMERIC_COLS
from src.monitoring.metrics import set_model_metadata

logger = logging.getLogger(__name__)


class ModelRegistry:
    """Singleton that holds the live model + preprocessor + metadata."""

    def __init__(self):
        self._model = None
        self._preprocessor = None
        self._metadata: dict = {}
        self._loaded_at: float = 0.0

    def load(self):
        """Load or reload champion model from disk."""
        model_path = settings.serving.model_path
        prep_path  = settings.serving.preprocessor_path
        meta_path  = settings.serving.metadata_path

        if not model_path.exists():
            raise FileNotFoundError(
                f"Champion model not found at {model_path}. "
                "Run the pipeline first: python pipelines/run_pipeline.py"
            )

        self._model        = joblib.load(model_path)
        self._preprocessor = joblib.load(prep_path)
        self._loaded_at    = time.time()

        if meta_path.exists():
            with open(meta_path) as f:
                self._metadata = json.load(f)
        else:
            self._metadata = {
                "best_model": "unknown", "model_version": "unknown",
                "metrics": {"roc_auc": 0.0, "f1_score": 0.0},
            }

        auc = self._metadata.get("metrics", {}).get("roc_auc", 0.0)
        f1  = self._metadata.get("metrics", {}).get("f1_score", 0.0)
        set_model_metadata(
            model_name=self._metadata.get("best_model", "unknown"),
            version=self._metadata.get("model_version", "unknown"),
            auc=auc,
            f1=f1,
        )
        logger.info(
            f"[MODEL] Loaded {self._metadata.get('best_model')} "
            f"v{self._metadata.get('model_version')} | AUC={auc}"
        )

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def model_name(self) -> str:
        return self._metadata.get("best_model", "unknown")

    @property
    def model_version(self) -> str:
        return self._metadata.get("model_version", "unknown")

    @property
    def metrics(self) -> dict:
        return self._metadata.get("metrics", {})

    @property
    def uptime(self) -> float:
        return time.time() - self._loaded_at if self._loaded_at else 0.0

    def predict(self, customer_dict: dict) -> tuple[float, int, str]:
        """
        Run inference on a single customer dict.
        Returns (churn_probability, churn_prediction, risk_tier).
        """
        if not self.is_loaded:
            raise RuntimeError("Model not loaded. Call registry.load() first.")

        df = _dict_to_dataframe(customer_dict)
        X  = self._preprocessor.transform(df)
        prob = float(self._model.predict_proba(X)[0, 1])
        pred = int(prob >= 0.5)
        tier = _risk_tier(prob)
        return prob, pred, tier

    def predict_batch(self, customers: list[dict]) -> list[tuple]:
        """Batch inference. Returns list of (prob, pred, tier)."""
        if not self.is_loaded:
            raise RuntimeError("Model not loaded.")
        df = pd.DataFrame(customers)
        df = _add_engineered_features(df)
        X  = self._preprocessor.transform(df)
        probs = self._model.predict_proba(X)[:, 1]
        return [(float(p), int(p >= 0.5), _risk_tier(float(p))) for p in probs]


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def _add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Mirror the feature engineering from src/data/ingestion.py."""
    df = df.copy()

    df["tenure_group"] = pd.cut(
        df["tenure"],
        bins=[-1, 6, 12, 24, 48, 72],
        labels=["0-6mo", "6-12mo", "1-2yr", "2-4yr", "4+yr"],
    ).astype(str)

    df["charges_per_month_ratio"] = np.where(
        df["TotalCharges"] > 0,
        df["MonthlyCharges"] / (df["TotalCharges"] + 1e-9),
        0.0,
    )

    addon_cols = ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
                  "TechSupport", "StreamingTV", "StreamingMovies"]
    df["num_services"] = sum(
        (df[c] == "Yes").astype(int) for c in addon_cols
    )
    df["has_internet"]  = (df["InternetService"] != "No").astype(int)
    # is_high_value: approximate (no population context at serving time)
    df["is_high_value"] = (df["MonthlyCharges"] >= 79.0).astype(int)
    return df


def _dict_to_dataframe(customer: dict) -> pd.DataFrame:
    df = pd.DataFrame([customer])
    df = _add_engineered_features(df)
    return df


def _risk_tier(prob: float) -> str:
    if prob >= 0.70:
        return "high"
    if prob >= 0.40:
        return "medium"
    return "low"


# Singleton
registry = ModelRegistry()
