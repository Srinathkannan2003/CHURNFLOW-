"""
Data Drift Detection
Three complementary methods:
  1. Kolmogorov-Smirnov test  — detects distributional shift in numeric features
  2. Population Stability Index (PSI) — measures magnitude of shift
  3. Target drift  — monitors churn rate change in production batches

When overall_drift=True the orchestrator auto-triggers retraining.
"""

import logging
import json
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from config.settings import settings

logger = logging.getLogger(__name__)

NUMERIC_MONITOR_COLS = [
    "tenure", "MonthlyCharges", "TotalCharges",
    "charges_per_month_ratio", "num_services",
]


# ──────────────────────────────────────────────────────────────────────────────
# PSI helper
# ──────────────────────────────────────────────────────────────────────────────
def _compute_psi(
    reference: np.ndarray,
    current: np.ndarray,
    n_bins: int = 10,
) -> float:
    """
    Population Stability Index.
    PSI < 0.10  → no shift
    PSI 0.10–0.20 → moderate shift
    PSI > 0.20  → significant shift
    """
    ref_min, ref_max = reference.min(), reference.max()
    if ref_max == ref_min:
        return 0.0

    bins = np.linspace(ref_min, ref_max, n_bins + 1)
    bins[0] -= 1e-9; bins[-1] += 1e-9

    ref_counts, _ = np.histogram(reference, bins=bins)
    cur_counts, _ = np.histogram(current,   bins=bins)

    ref_pct = ref_counts / (ref_counts.sum() + 1e-9)
    cur_pct = cur_counts / (cur_counts.sum() + 1e-9)

    # Avoid log(0)
    ref_pct = np.where(ref_pct == 0, 1e-4, ref_pct)
    cur_pct = np.where(cur_pct == 0, 1e-4, cur_pct)

    psi = np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct))
    return round(float(psi), 4)


# ──────────────────────────────────────────────────────────────────────────────
# Per-feature analysis
# ──────────────────────────────────────────────────────────────────────────────
def _analyse_feature(
    ref_vals: np.ndarray,
    cur_vals: np.ndarray,
    threshold: float,
) -> dict:
    ks_stat, p_value = stats.ks_2samp(ref_vals, cur_vals)
    psi = _compute_psi(ref_vals, cur_vals)
    ref_mean = float(np.mean(ref_vals))
    cur_mean = float(np.mean(cur_vals))
    mean_shift_pct = abs(cur_mean - ref_mean) / (abs(ref_mean) + 1e-9) * 100

    return {
        "ks_statistic":   round(float(ks_stat), 4),
        "p_value":        round(float(p_value), 4),
        "psi":            psi,
        "ref_mean":       round(ref_mean, 4),
        "current_mean":   round(cur_mean, 4),
        "mean_shift_pct": round(mean_shift_pct, 2),
        "ks_drifted":     bool(p_value < threshold),
        "psi_drifted":    bool(psi > settings.drift.psi_threshold),
        "drifted":        bool(p_value < threshold or psi > settings.drift.psi_threshold),
    }


# ──────────────────────────────────────────────────────────────────────────────
# Main entry point
# ──────────────────────────────────────────────────────────────────────────────
def detect_drift(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    numeric_cols: Optional[List[str]] = None,
) -> dict:
    """
    Run full drift analysis.
    Returns a report dict; saves JSON to monitoring dir.
    Sets retrain_triggered=True when drift exceeds configured thresholds.
    """
    numeric_cols = numeric_cols or NUMERIC_MONITOR_COLS
    threshold    = settings.drift.ks_threshold

    feature_results: Dict[str, dict] = {}
    drifted_features: List[str] = []

    for col in numeric_cols:
        if col not in reference_df.columns or col not in current_df.columns:
            continue
        ref_vals = reference_df[col].dropna().values
        cur_vals = current_df[col].dropna().values
        if len(ref_vals) == 0 or len(cur_vals) == 0:
            continue

        result = _analyse_feature(ref_vals, cur_vals, threshold)
        feature_results[col] = result
        if result["drifted"]:
            drifted_features.append(col)

    # Target drift
    target_col = settings.data.target_column
    target_drift = False
    target_shift = 0.0
    if target_col in reference_df.columns and target_col in current_df.columns:
        ref_rate = float(reference_df[target_col].mean())
        cur_rate = float(current_df[target_col].mean())
        target_shift = round(abs(cur_rate - ref_rate), 4)
        target_drift = target_shift > settings.drift.target_drift_threshold

    drift_score = len(drifted_features) / max(len(numeric_cols), 1)
    overall_drift = (
        drift_score > settings.drift.feature_drift_ratio
        or target_drift
    )

    report = {
        "timestamp":         datetime.now().isoformat(),
        "overall_drift":     bool(overall_drift),
        "drift_score":       round(drift_score, 3),
        "drifted_features":  drifted_features,
        "target_drift":      bool(target_drift),
        "target_shift":      float(target_shift),
        "retrain_triggered": bool(overall_drift),
        "feature_details":   feature_results,
        "ks_threshold":      threshold,
        "psi_threshold":     settings.drift.psi_threshold,
        "reference_rows":    int(len(reference_df)),
        "current_rows":      int(len(current_df)),
    }

    # Persist
    report_path = Path(settings.monitoring.logs_dir) / settings.drift.report_filename
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    status = "⚠️  DRIFT DETECTED" if overall_drift else "✅ No drift"
    logger.info(
        f"[DRIFT] {status} | score={drift_score:.2f} | "
        f"drifted_features={drifted_features} | target_shift={target_shift:.3f}"
    )
    return report


def load_reference_data(path: Path = None) -> Optional[pd.DataFrame]:
    path = path or (
        settings.data.reference_dir / settings.drift.reference_filename
    )
    if not path.exists():
        logger.warning(f"[DRIFT] Reference data not found at {path}")
        return None
    return pd.read_csv(path)
