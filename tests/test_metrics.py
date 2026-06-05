"""
tests/test_metrics.py
Sanity check: assert our metrics implementations match sklearn.metrics
within 1e-9 on fixed seeds.

This file is explicitly marked as a SANITY-CHECK file.
sklearn.metrics is allowed here per the assignment rules (Part 3.2).

Run with:
    pytest tests/test_metrics.py -v
"""

import numpy as np
import pytest
from sklearn import metrics as skm

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.metrics import (
    accuracy,
    precision,
    recall,
    f1_score,
    roc_auc,
    roc_curve_from_scratch,
)


# ── Shared fixtures ────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def binary_predictions():
    """Fixed-seed binary classification results."""
    np.random.seed(42)
    n = 200
    y_true  = np.random.randint(0, 2, n)
    # Simulate KNN-style discrete probabilities (k=5)
    y_score = np.random.choice([0.0, 0.2, 0.4, 0.6, 0.8, 1.0], size=n)
    y_pred  = (y_score >= 0.5).astype(int)
    return y_true, y_pred, y_score


@pytest.fixture(scope="module")
def edge_cases():
    """Edge-case scenarios: all-positive, all-negative, perfect predictions."""
    y_true_all_pos = np.ones(20, dtype=int)
    y_pred_all_pos = np.ones(20, dtype=int)
    y_score_all_pos = np.ones(20, dtype=float)

    y_true_perfect = np.array([0, 1, 0, 1, 1, 0])
    y_pred_perfect = np.array([0, 1, 0, 1, 1, 0])
    y_score_perfect = y_pred_perfect.astype(float)

    y_true_random = np.array([1, 0, 1, 1, 0, 0, 1, 0])
    y_pred_zero   = np.zeros(8, dtype=int)   # predicts all negative

    return {
        "all_pos": (y_true_all_pos, y_pred_all_pos, y_score_all_pos),
        "perfect": (y_true_perfect, y_pred_perfect, y_score_perfect),
        "all_neg_pred": (y_true_random, y_pred_zero,
                         np.zeros(8, dtype=float)),
    }


# ======================================================================
# Part 3.2 — Sanity checks against sklearn
# ======================================================================

class TestAccuracy:
    def test_matches_sklearn(self, binary_predictions):
        y_true, y_pred, _ = binary_predictions
        ours = accuracy(y_true, y_pred)
        sk   = skm.accuracy_score(y_true, y_pred)
        assert abs(ours - sk) < 1e-9, f"accuracy: ours={ours:.6f}, sklearn={sk:.6f}"

    def test_perfect_prediction(self):
        y = np.array([0, 1, 0, 1])
        assert accuracy(y, y) == 1.0

    def test_all_wrong(self):
        y_true = np.array([0, 0, 1, 1])
        y_pred = np.array([1, 1, 0, 0])
        assert accuracy(y_true, y_pred) == 0.0


class TestPrecision:
    def test_matches_sklearn(self, binary_predictions):
        y_true, y_pred, _ = binary_predictions
        ours = precision(y_true, y_pred, positive_label=1)
        sk   = skm.precision_score(y_true, y_pred, zero_division=0)
        assert abs(ours - sk) < 1e-9, f"precision: ours={ours:.6f}, sklearn={sk:.6f}"

    def test_zero_denominator_returns_zero(self):
        # No positive predictions → precision = 0
        y_true = np.array([0, 0, 1, 1])
        y_pred = np.array([0, 0, 0, 0])
        assert precision(y_true, y_pred) == 0.0


class TestRecall:
    def test_matches_sklearn(self, binary_predictions):
        y_true, y_pred, _ = binary_predictions
        ours = recall(y_true, y_pred, positive_label=1)
        sk   = skm.recall_score(y_true, y_pred, zero_division=0)
        assert abs(ours - sk) < 1e-9, f"recall: ours={ours:.6f}, sklearn={sk:.6f}"

    def test_zero_denominator_returns_zero(self):
        # No actual positives → recall = 0
        y_true = np.array([0, 0, 0, 0])
        y_pred = np.array([1, 1, 0, 0])
        assert recall(y_true, y_pred) == 0.0


class TestF1:
    def test_matches_sklearn(self, binary_predictions):
        y_true, y_pred, _ = binary_predictions
        ours = f1_score(y_true, y_pred, positive_label=1)
        sk   = skm.f1_score(y_true, y_pred, zero_division=0)
        assert abs(ours - sk) < 1e-9, f"f1: ours={ours:.6f}, sklearn={sk:.6f}"

    def test_harmonic_mean_property(self):
        y_true = np.array([1, 1, 0, 1, 0, 1])
        y_pred = np.array([1, 0, 0, 1, 1, 1])
        p = precision(y_true, y_pred)
        r = recall(y_true, y_pred)
        expected = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
        assert abs(f1_score(y_true, y_pred) - expected) < 1e-12


class TestRocAuc:
    def test_matches_sklearn(self, binary_predictions):
        y_true, _, y_score = binary_predictions
        ours = roc_auc(y_true, y_score)
        sk   = skm.roc_auc_score(y_true, y_score)
        assert abs(ours - sk) < 1e-9, f"roc_auc: ours={ours:.6f}, sklearn={sk:.6f}"

    def test_perfect_auc_is_one(self):
        # Perfectly ranked scores → AUC = 1
        y_true  = np.array([0, 0, 1, 1])
        y_score = np.array([0.1, 0.2, 0.8, 0.9])
        assert abs(roc_auc(y_true, y_score) - 1.0) < 1e-9

    def test_random_auc_near_half(self):
        # Score = label → deterministic, not truly random; use reversed labels
        y_true  = np.array([0, 0, 1, 1])
        y_score = np.array([0.8, 0.9, 0.1, 0.2])   # inverted → AUC = 0
        # sklearn also returns 0 for fully inverted
        ours = roc_auc(y_true, y_score)
        sk   = skm.roc_auc_score(y_true, y_score)
        assert abs(ours - sk) < 1e-9

    def test_tie_handling_knn_style(self):
        """Discrete KNN-style scores (k=5): our AUC must match sklearn exactly."""
        np.random.seed(7)
        n = 100
        y_true  = np.random.randint(0, 2, n)
        # Only 6 distinct values as k=5 KNN would produce
        y_score = np.random.choice([0.0, 0.2, 0.4, 0.6, 0.8, 1.0], size=n)
        ours = roc_auc(y_true, y_score)
        sk   = skm.roc_auc_score(y_true, y_score)
        assert abs(ours - sk) < 1e-9, (
            f"KNN-style ties: ours={ours:.6f}, sklearn={sk:.6f}"
        )

    @pytest.mark.parametrize("seed", [0, 1, 2, 13, 42, 99])
    def test_auc_against_sklearn_multiple_seeds(self, seed):
        np.random.seed(seed)
        n = 150
        y_true  = np.random.randint(0, 2, n)
        y_score = np.random.rand(n)
        if y_true.sum() == 0 or y_true.sum() == n:
            return  # skip degenerate cases
        ours = roc_auc(y_true, y_score)
        sk   = skm.roc_auc_score(y_true, y_score)
        assert abs(ours - sk) < 1e-9, (
            f"seed={seed}: ours={ours:.8f}, sklearn={sk:.8f}"
        )


# ======================================================================
# ROC curve shape tests
# ======================================================================

class TestRocCurve:
    def test_starts_at_origin_ends_at_one(self, binary_predictions):
        y_true, _, y_score = binary_predictions
        fprs, tprs, _ = roc_curve_from_scratch(y_true, y_score)
        assert fprs[0] == 0.0 and tprs[0] == 0.0, "Curve must start at (0, 0)"
        assert fprs[-1] == 1.0 and tprs[-1] == 1.0, "Curve must end at (1, 1)"

    def test_fpr_monotone(self, binary_predictions):
        y_true, _, y_score = binary_predictions
        fprs, tprs, _ = roc_curve_from_scratch(y_true, y_score)
        assert np.all(np.diff(fprs) >= -1e-12), "FPR must be non-decreasing"

    def test_all_values_in_unit_interval(self, binary_predictions):
        y_true, _, y_score = binary_predictions
        fprs, tprs, _ = roc_curve_from_scratch(y_true, y_score)
        assert np.all((fprs >= 0) & (fprs <= 1))
        assert np.all((tprs >= 0) & (tprs <= 1))
