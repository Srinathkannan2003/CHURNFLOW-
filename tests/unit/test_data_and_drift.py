"""
Unit tests: data ingestion, feature engineering, drift detection.
Run: pytest tests/unit/test_data_and_drift.py -v
"""

import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT))

from src.data.ingestion import clean_data, engineer_features, split_dataset
from src.monitoring.drift_detector import detect_drift, _compute_psi


# ──────────────────────────────────────────────────────────────────────────────
# Fixtures
# ──────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def raw_telco_sample() -> pd.DataFrame:
    """Minimal raw Telco-schema dataframe for testing."""
    n = 200
    rng = np.random.default_rng(0)
    return pd.DataFrame({
        "customerID":         [f"C{i:04d}" for i in range(n)],
        "gender":             rng.choice(["Male", "Female"], n),
        "SeniorCitizen":      rng.integers(0, 2, n),
        "Partner":            rng.choice(["Yes", "No"], n),
        "Dependents":         rng.choice(["Yes", "No"], n),
        "tenure":             rng.integers(0, 73, n),
        "PhoneService":       rng.choice(["Yes", "No"], n, p=[0.9, 0.1]),
        "MultipleLines":      rng.choice(["Yes", "No", "No phone service"], n),
        "InternetService":    rng.choice(["Fiber optic", "DSL", "No"], n),
        "OnlineSecurity":     rng.choice(["Yes", "No", "No internet service"], n),
        "OnlineBackup":       rng.choice(["Yes", "No", "No internet service"], n),
        "DeviceProtection":   rng.choice(["Yes", "No", "No internet service"], n),
        "TechSupport":        rng.choice(["Yes", "No", "No internet service"], n),
        "StreamingTV":        rng.choice(["Yes", "No", "No internet service"], n),
        "StreamingMovies":    rng.choice(["Yes", "No", "No internet service"], n),
        "Contract":           rng.choice(["Month-to-month", "One year", "Two year"], n),
        "PaperlessBilling":   rng.choice(["Yes", "No"], n),
        "PaymentMethod":      rng.choice([
            "Electronic check", "Mailed check",
            "Bank transfer (automatic)", "Credit card (automatic)"
        ], n),
        "MonthlyCharges":     np.round(rng.uniform(18, 120, n), 2),
        "TotalCharges":       [str(round(rng.uniform(0, 8000), 2)) for _ in range(n)],
        "Churn":              rng.choice(["Yes", "No"], n, p=[0.265, 0.735]),
    })


@pytest.fixture
def clean_df(raw_telco_sample) -> pd.DataFrame:
    return clean_data(raw_telco_sample)


@pytest.fixture
def engineered_df(clean_df) -> pd.DataFrame:
    return engineer_features(clean_df)


# ──────────────────────────────────────────────────────────────────────────────
# Data cleaning tests
# ──────────────────────────────────────────────────────────────────────────────

class TestCleanData:
    def test_removes_customer_id(self, clean_df):
        assert "customerID" not in clean_df.columns

    def test_churn_is_binary_int(self, clean_df):
        assert clean_df["Churn"].dtype in [int, "int64", "int32"]
        assert set(clean_df["Churn"].unique()).issubset({0, 1})

    def test_total_charges_is_numeric(self, clean_df):
        assert pd.api.types.is_numeric_dtype(clean_df["TotalCharges"])

    def test_no_negative_total_charges(self, clean_df):
        assert (clean_df["TotalCharges"] >= 0).all()

    def test_no_nulls_in_numeric_cols(self, clean_df):
        for col in ["tenure", "MonthlyCharges", "TotalCharges"]:
            assert clean_df[col].isna().sum() == 0, f"{col} has nulls"

    def test_row_count_preserved(self, raw_telco_sample, clean_df):
        assert len(clean_df) <= len(raw_telco_sample)
        assert len(clean_df) > 0


# ──────────────────────────────────────────────────────────────────────────────
# Feature engineering tests
# ──────────────────────────────────────────────────────────────────────────────

class TestFeatureEngineering:
    def test_tenure_group_created(self, engineered_df):
        assert "tenure_group" in engineered_df.columns

    def test_tenure_group_valid_labels(self, engineered_df):
        valid = {"0-6mo", "6-12mo", "1-2yr", "2-4yr", "4+yr"}
        actual = set(engineered_df["tenure_group"].unique())
        assert actual.issubset(valid), f"Unexpected labels: {actual - valid}"

    def test_num_services_non_negative(self, engineered_df):
        assert (engineered_df["num_services"] >= 0).all()
        assert (engineered_df["num_services"] <= 6).all()

    def test_has_internet_is_binary(self, engineered_df):
        assert set(engineered_df["has_internet"].unique()).issubset({0, 1})

    def test_charges_ratio_finite(self, engineered_df):
        assert np.isfinite(engineered_df["charges_per_month_ratio"]).all()

    def test_is_high_value_is_binary(self, engineered_df):
        assert set(engineered_df["is_high_value"].unique()).issubset({0, 1})

    def test_no_new_nulls_introduced(self, clean_df, engineered_df):
        new_cols = ["tenure_group", "charges_per_month_ratio",
                    "num_services", "has_internet", "is_high_value"]
        for col in new_cols:
            assert engineered_df[col].isna().sum() == 0, f"{col} has NaN"


# ──────────────────────────────────────────────────────────────────────────────
# Dataset splitting tests
# ──────────────────────────────────────────────────────────────────────────────

class TestDatasetSplit:
    def test_splits_sum_to_total(self, engineered_df):
        train, val, test = split_dataset(engineered_df)
        assert len(train) + len(val) + len(test) == len(engineered_df)

    def test_no_overlap_between_splits(self, engineered_df):
        # Verify by index
        train, val, test = split_dataset(engineered_df)
        t_idx = set(train.index)
        v_idx = set(val.index)
        s_idx = set(test.index)
        assert len(t_idx & v_idx) == 0
        assert len(t_idx & s_idx) == 0
        assert len(v_idx & s_idx) == 0

    def test_target_column_in_all_splits(self, engineered_df):
        train, val, test = split_dataset(engineered_df)
        for split in [train, val, test]:
            assert "Churn" in split.columns


# ──────────────────────────────────────────────────────────────────────────────
# Drift detection tests
# ──────────────────────────────────────────────────────────────────────────────

class TestDriftDetection:
    @pytest.fixture
    def reference_df(self, engineered_df):
        return engineered_df.copy()

    @pytest.fixture
    def clean_current_df(self, engineered_df):
        """Same distribution as reference — should not trigger drift."""
        return engineered_df.sample(frac=0.5, random_state=1).reset_index(drop=True)

    @pytest.fixture
    def drifted_current_df(self, engineered_df):
        """Heavily shifted distribution — should trigger drift."""
        df = engineered_df.copy()
        df["tenure"]          = np.clip(df["tenure"] - 30, 0, None)
        df["MonthlyCharges"]  = df["MonthlyCharges"] * 2.5
        df["Churn"]           = (np.random.default_rng(99).random(len(df)) < 0.65).astype(int)
        return df

    def test_no_drift_on_same_distribution(self, reference_df, clean_current_df):
        report = detect_drift(reference_df, clean_current_df)
        assert report["overall_drift"] is False
        assert report["retrain_triggered"] is False

    def test_drift_detected_on_shifted_data(self, reference_df, drifted_current_df):
        report = detect_drift(reference_df, drifted_current_df)
        assert report["overall_drift"] is True
        assert report["retrain_triggered"] is True
        assert len(report["drifted_features"]) > 0

    def test_report_has_required_keys(self, reference_df, clean_current_df):
        report = detect_drift(reference_df, clean_current_df)
        required = {"overall_drift", "drift_score", "drifted_features",
                    "target_drift", "target_shift", "retrain_triggered", "feature_details"}
        assert required.issubset(set(report.keys()))

    def test_drift_score_between_0_and_1(self, reference_df, clean_current_df):
        report = detect_drift(reference_df, clean_current_df)
        assert 0.0 <= report["drift_score"] <= 1.0

    def test_feature_details_populated(self, reference_df, clean_current_df):
        report = detect_drift(reference_df, clean_current_df)
        assert len(report["feature_details"]) > 0
        for feat, detail in report["feature_details"].items():
            assert "ks_statistic" in detail
            assert "p_value" in detail
            assert "psi" in detail

    def test_psi_zero_for_identical_distributions(self):
        arr = np.random.default_rng(0).normal(0, 1, 1000)
        psi = _compute_psi(arr, arr)
        assert psi == pytest.approx(0.0, abs=0.01)

    def test_psi_high_for_shifted_distributions(self):
        ref = np.random.default_rng(0).normal(0, 1, 1000)
        cur = np.random.default_rng(0).normal(5, 1, 1000)   # huge shift
        psi = _compute_psi(ref, cur)
        assert psi > 0.20
