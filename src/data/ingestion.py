"""
Data Ingestion & Feature Engineering for IBM Telco Churn Dataset.

Responsibilities:
  - Load and validate the raw CSV
  - Clean and coerce types
  - Engineer domain-relevant features
  - Produce a reproducible processed dataset
"""

import logging
import json
from pathlib import Path
from datetime import datetime
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from config.settings import settings

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# 1. Loading & Validation
# ──────────────────────────────────────────────────────────────────────────────

REQUIRED_COLUMNS = [
    "customerID", "gender", "SeniorCitizen", "Partner", "Dependents",
    "tenure", "PhoneService", "MultipleLines", "InternetService",
    "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
    "StreamingTV", "StreamingMovies", "Contract", "PaperlessBilling",
    "PaymentMethod", "MonthlyCharges", "TotalCharges", "Churn",
]


def load_raw_data(path: Path = None) -> pd.DataFrame:
    """Load raw CSV and perform schema validation."""
    path = path or settings.data.raw_dir / settings.data.raw_filename
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Run: python scripts/download_dataset.py"
        )
    df = pd.read_csv(path)
    missing = set(REQUIRED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Dataset missing columns: {missing}")
    logger.info(f"Loaded {len(df):,} rows from {path}")
    return df


# ──────────────────────────────────────────────────────────────────────────────
# 2. Cleaning
# ──────────────────────────────────────────────────────────────────────────────

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Fix types, handle missing values, standardize target."""
    df = df.copy()

    # TotalCharges is sometimes " " for new customers (tenure=0)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(0.0)

    # Binary target: Yes → 1, No → 0
    df["Churn"] = (df["Churn"] == "Yes").astype(int)

    # Drop customer ID — not a feature
    df = df.drop(columns=["customerID"], errors="ignore")

    # Drop exact duplicates
    before = len(df)
    df = df.drop_duplicates()
    if len(df) < before:
        logger.warning(f"Dropped {before - len(df)} duplicate rows")

    return df


# ──────────────────────────────────────────────────────────────────────────────
# 3. Feature Engineering
# ──────────────────────────────────────────────────────────────────────────────

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add domain-relevant engineered features."""
    df = df.copy()

    # Tenure bucketing — captures non-linear loyalty effects
    df["tenure_group"] = pd.cut(
        df["tenure"],
        bins=[-1, 6, 12, 24, 48, 72],
        labels=["0-6mo", "6-12mo", "1-2yr", "2-4yr", "4+yr"],
    ).astype(str)

    # Ratio of monthly to total charges — proxy for price sensitivity
    df["charges_per_month_ratio"] = np.where(
        df["TotalCharges"] > 0,
        df["MonthlyCharges"] / (df["TotalCharges"] + 1e-9),
        0.0,
    )

    # Count of premium add-on services — engagement signal
    addon_cols = ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
                  "TechSupport", "StreamingTV", "StreamingMovies"]
    df["num_services"] = sum(
        (df[c] == "Yes").astype(int) for c in addon_cols
    )

    # Internet subscriber flag
    df["has_internet"] = (df["InternetService"] != "No").astype(int)

    # High value customer (top quartile monthly charges)
    threshold = df["MonthlyCharges"].quantile(0.75)
    df["is_high_value"] = (df["MonthlyCharges"] >= threshold).astype(int)

    return df


# ──────────────────────────────────────────────────────────────────────────────
# 4. Dataset Splitting
# ──────────────────────────────────────────────────────────────────────────────

def split_dataset(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Stratified split: train / validation / test."""
    cfg = settings.data
    target = cfg.target_column

    X = df.drop(columns=[target])
    y = df[target]

    # First cut: hold out test
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y,
        test_size=cfg.test_size,
        random_state=cfg.random_state,
        stratify=y,
    )

    # Second cut: carve validation from train
    val_ratio = cfg.val_size / (1 - cfg.test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val,
        test_size=val_ratio,
        random_state=cfg.random_state,
        stratify=y_train_val,
    )

    train_df = X_train.copy(); train_df[target] = y_train.values
    val_df   = X_val.copy();   val_df[target]   = y_val.values
    test_df  = X_test.copy();  test_df[target]  = y_test.values

    logger.info(
        f"Split sizes — train: {len(train_df):,} | val: {len(val_df):,} | test: {len(test_df):,}"
    )
    return train_df, val_df, test_df


# ──────────────────────────────────────────────────────────────────────────────
# 5. Full Ingestion Pipeline
# ──────────────────────────────────────────────────────────────────────────────

def run_ingestion(raw_path: Path = None) -> dict:
    """
    Full ingestion pipeline: load → clean → engineer → split → save.
    Returns stats dict consumed by the orchestrator.
    """
    logger.info("[INGEST] Starting data ingestion pipeline")

    df_raw  = load_raw_data(raw_path)
    df_clean = clean_data(df_raw)
    df_feat  = engineer_features(df_clean)

    train_df, val_df, test_df = split_dataset(df_feat)

    # Persist processed splits
    out = settings.data.processed_dir
    train_df.to_csv(out / "train.csv", index=False)
    val_df.to_csv(out / "val.csv", index=False)
    test_df.to_csv(out / "test.csv", index=False)
    df_feat.to_csv(out / "full.csv", index=False)

    # Save a copy as drift reference baseline
    ref_out = settings.data.reference_dir / settings.drift.reference_filename
    df_feat.to_csv(ref_out, index=False)

    stats = {
        "timestamp":       datetime.now().isoformat(),
        "raw_rows":        int(len(df_raw)),
        "processed_rows":  int(len(df_feat)),
        "train_rows":      int(len(train_df)),
        "val_rows":        int(len(val_df)),
        "test_rows":       int(len(test_df)),
        "churn_rate":      round(float(df_feat["Churn"].mean()), 4),
        "train_churn_rate":round(float(train_df["Churn"].mean()), 4),
        "num_features":    int(df_feat.shape[1] - 1),
        "feature_names":   [c for c in df_feat.columns if c != "Churn"],
    }

    stats_path = out / "ingestion_stats.json"
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)

    logger.info(
        f"[INGEST] Done. {stats['processed_rows']:,} rows | "
        f"Churn: {stats['churn_rate']:.1%} | "
        f"Features: {stats['num_features']}"
    )
    return stats
