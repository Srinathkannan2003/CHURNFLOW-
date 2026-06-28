"""
Unit tests: training pipeline — metrics, quality gate, model selection.
Run: pytest tests/unit/test_training.py -v
"""

import sys
from pathlib import Path
import numpy as np
import pytest

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT))

from src.training.trainer import compute_metrics, passes_quality_gate


class TestComputeMetrics:
    @pytest.fixture
    def perfect_prediction(self):
        y = np.array([0, 1, 0, 1, 1, 0])
        return y, y, y.astype(float)    # pred == true, prob is binary

    @pytest.fixture
    def random_prediction(self):
        rng = np.random.default_rng(42)
        y_true = rng.integers(0, 2, 200)
        y_prob = rng.random(200)
        y_pred = (y_prob >= 0.5).astype(int)
        return y_true, y_pred, y_prob

    def test_perfect_predictions_give_auc_one(self, perfect_prediction):
        y, pred, prob = perfect_prediction
        metrics = compute_metrics(y, pred, prob)
        assert metrics["roc_auc"] == pytest.approx(1.0, abs=0.01)

    def test_all_metric_keys_present(self, random_prediction):
        y, pred, prob = random_prediction
        metrics = compute_metrics(y, pred, prob)
        required = {"accuracy", "precision", "recall", "f1_score",
                    "roc_auc", "avg_precision", "specificity",
                    "true_positives", "false_positives",
                    "true_negatives", "false_negatives"}
        assert required.issubset(set(metrics.keys()))

    def test_metrics_are_bounded(self, random_prediction):
        y, pred, prob = random_prediction
        metrics = compute_metrics(y, pred, prob)
        for k in ["accuracy", "precision", "recall", "f1_score",
                  "roc_auc", "specificity"]:
            assert 0.0 <= metrics[k] <= 1.0, f"{k} out of bounds: {metrics[k]}"

    def test_confusion_matrix_counts_non_negative(self, random_prediction):
        y, pred, prob = random_prediction
        metrics = compute_metrics(y, pred, prob)
        for k in ["true_positives", "false_positives", "true_negatives", "false_negatives"]:
            assert metrics[k] >= 0

    def test_tp_fp_tn_fn_sum_to_n(self, random_prediction):
        y, pred, prob = random_prediction
        metrics = compute_metrics(y, pred, prob)
        total = (metrics["true_positives"] + metrics["false_positives"]
                 + metrics["true_negatives"] + metrics["false_negatives"])
        assert total == len(y)


class TestQualityGate:
    def _good_metrics(self):
        return {
            "roc_auc": 0.82, "f1_score": 0.68,
            "precision": 0.72, "recall": 0.64,
        }

    def test_passes_when_all_thresholds_met(self):
        passed, failures = passes_quality_gate(self._good_metrics())
        assert passed is True
        assert failures == []

    def test_fails_when_auc_below_threshold(self):
        m = self._good_metrics()
        m["roc_auc"] = 0.60
        passed, failures = passes_quality_gate(m)
        assert passed is False
        assert any("roc_auc" in f for f in failures)

    def test_fails_when_f1_below_threshold(self):
        m = self._good_metrics()
        m["f1_score"] = 0.40
        passed, failures = passes_quality_gate(m)
        assert passed is False
        assert any("f1_score" in f for f in failures)

    def test_fails_when_multiple_thresholds_missed(self):
        m = {"roc_auc": 0.50, "f1_score": 0.30, "precision": 0.40, "recall": 0.30}
        passed, failures = passes_quality_gate(m)
        assert passed is False
        assert len(failures) >= 2

    def test_returns_failure_descriptions(self):
        m = self._good_metrics()
        m["roc_auc"] = 0.50
        _, failures = passes_quality_gate(m)
        assert len(failures) > 0
        assert all(isinstance(f, str) for f in failures)
