"""
tests/test_knn.py
Sanity check: assert our KNN matches sklearn's KNeighborsClassifier
on predictions and predict_proba within 1e-9.

This file is explicitly marked as a SANITY-CHECK file.
sklearn is allowed here per the assignment rules (Part 2.3).

Run with:
    pytest tests/test_knn.py -v
"""

import numpy as np
import pytest
from sklearn.neighbors import KNeighborsClassifier

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.knn import KNN


# ── Shared fixtures ────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def iris_data():
    """Small binary-class dataset derived from Iris (classes 0 vs 1)."""
    np.random.seed(42)
    from sklearn.datasets import load_iris
    X, y = load_iris(return_X_y=True)
    # Keep only classes 0 and 1 for binary classification
    mask = y < 2
    return X[mask].astype(float), y[mask].astype(int)


@pytest.fixture(scope="module")
def titanic_like_data():
    """Synthetic dataset resembling Titanic feature structure."""
    np.random.seed(42)
    N = 300
    p = 9
    X = np.random.randn(N, p)
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    # Split 80/20
    split = int(0.8 * N)
    return X[:split], y[:split], X[split:], y[split:]


# ======================================================================
# Part 2.3 — Sanity check: predictions vs sklearn
# ======================================================================

class TestKNNvsSKLearn:
    """Assert our KNN and sklearn KNeighborsClassifier agree."""

    @pytest.mark.parametrize("k", [1, 3, 5, 7])
    def test_predict_matches_sklearn(self, iris_data, k):
        """predict() must agree with sklearn on every test point."""
        X, y = iris_data
        np.random.seed(42)
        idx = np.random.permutation(len(y))
        X_train, y_train = X[idx[:80]], y[idx[:80]]
        X_test             = X[idx[80:]]

        our_knn = KNN(k=k, metric="euclidean").fit(X_train, y_train)
        sk_knn  = KNeighborsClassifier(n_neighbors=k, algorithm="brute",
                                        metric="euclidean").fit(X_train, y_train)

        our_pred = our_knn.predict(X_test)
        sk_pred  = sk_knn.predict(X_test)

        n_disagree = int(np.sum(our_pred != sk_pred))
        assert n_disagree == 0, (
            f"k={k}: {n_disagree} predictions disagree with sklearn"
        )

    @pytest.mark.parametrize("k", [1, 3, 5, 7])
    def test_predict_proba_matches_sklearn(self, iris_data, k):
        """predict_proba() must agree with sklearn within 1e-9."""
        X, y = iris_data
        np.random.seed(42)
        idx = np.random.permutation(len(y))
        X_train, y_train = X[idx[:80]], y[idx[:80]]
        X_test             = X[idx[80:]]

        our_knn = KNN(k=k, metric="euclidean").fit(X_train, y_train)
        sk_knn  = KNeighborsClassifier(n_neighbors=k, algorithm="brute",
                                        metric="euclidean").fit(X_train, y_train)

        our_proba = our_knn.predict_proba(X_test)
        sk_proba  = sk_knn.predict_proba(X_test)

        max_diff = float(np.max(np.abs(our_proba - sk_proba)))
        assert max_diff < 1e-9, (
            f"k={k}: max predict_proba deviation = {max_diff:.2e} (tolerance 1e-9)"
        )

    def test_fixed_seed_full_agreement(self, titanic_like_data):
        """On the synthetic titanic-like data, predictions must match sklearn."""
        X_train, y_train, X_test, _ = titanic_like_data
        k = 5

        our_knn = KNN(k=k, metric="euclidean").fit(X_train, y_train)
        sk_knn  = KNeighborsClassifier(n_neighbors=k, algorithm="brute",
                                        metric="euclidean").fit(X_train, y_train)

        our_pred  = our_knn.predict(X_test)
        sk_pred   = sk_knn.predict(X_test)
        our_proba = our_knn.predict_proba(X_test)
        sk_proba  = sk_knn.predict_proba(X_test)

        assert np.all(our_pred == sk_pred), "Predictions disagree on synthetic data"
        assert np.max(np.abs(our_proba - sk_proba)) < 1e-9, (
            "predict_proba disagrees beyond 1e-9 on synthetic data"
        )


# ======================================================================
# Additional unit tests
# ======================================================================

class TestKNNBasic:
    """Basic correctness tests independent of sklearn."""

    def test_fit_returns_self(self):
        X = np.random.randn(20, 3)
        y = np.random.randint(0, 2, 20)
        knn = KNN(k=3)
        assert knn.fit(X, y) is knn

    def test_predict_shape(self):
        X_train = np.random.randn(50, 4)
        y_train = np.random.randint(0, 2, 50)
        X_test  = np.random.randn(15, 4)
        knn = KNN(k=5).fit(X_train, y_train)
        assert knn.predict(X_test).shape == (15,)

    def test_predict_proba_shape_and_sums_to_one(self):
        X_train = np.random.randn(50, 4)
        y_train = np.random.randint(0, 2, 50)
        X_test  = np.random.randn(15, 4)
        knn = KNN(k=5).fit(X_train, y_train)
        proba = knn.predict_proba(X_test)
        assert proba.shape == (15, 2)
        np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-12)

    def test_predict_proba_discrete_values(self):
        """With k=5 neighbors, probabilities must be multiples of 1/5."""
        np.random.seed(42)
        X_train = np.random.randn(100, 3)
        y_train = (X_train[:, 0] > 0).astype(int)
        X_test  = np.random.randn(30, 3)
        knn = KNN(k=5).fit(X_train, y_train)
        proba = knn.predict_proba(X_test)
        # Probabilities must be in {0, 0.2, 0.4, 0.6, 0.8, 1.0}
        residuals = (proba * 5) % 1
        assert np.all(np.minimum(residuals, 1 - residuals) < 1e-10)

    @pytest.mark.parametrize("metric", ["euclidean", "manhattan", "minkowski"])
    def test_metrics_produce_valid_output(self, metric):
        np.random.seed(0)
        X_train = np.random.randn(40, 3)
        y_train = np.random.randint(0, 2, 40)
        X_test  = np.random.randn(10, 3)
        knn = KNN(k=3, metric=metric).fit(X_train, y_train)
        preds = knn.predict(X_test)
        assert set(preds).issubset({0, 1})

    def test_distance_weights_bonus(self):
        """Weighted KNN must reduce to uniform when all k neighbors are equidistant."""
        # Place test point at origin; k training points equally far away
        np.random.seed(0)
        k = 4
        X_train = np.array([
            [1, 0], [-1, 0], [0, 1], [0, -1],   # all at distance 1
            [10, 10],                              # far away (not selected)
        ], dtype=float)
        y_train = np.array([1, 1, 0, 0, 1])
        X_test  = np.array([[0.0, 0.0]])

        uniform  = KNN(k=k, weights="uniform").fit(X_train, y_train)
        distance = KNN(k=k, weights="distance").fit(X_train, y_train)

        proba_u = uniform.predict_proba(X_test)
        proba_d = distance.predict_proba(X_test)

        np.testing.assert_allclose(proba_u, proba_d, atol=1e-6,
            err_msg="Equidistant neighbors: distance weights must equal uniform weights")

    def test_regression_task(self):
        """Regression mode returns float means of neighbor values."""
        np.random.seed(1)
        X_train = np.random.randn(30, 2)
        y_train = X_train[:, 0] + np.random.randn(30) * 0.1
        X_test  = np.random.randn(5, 2)
        knn = KNN(k=3, task="regression").fit(X_train, y_train)
        preds = knn.predict(X_test)
        assert preds.shape == (5,)
        assert preds.dtype == float or np.issubdtype(preds.dtype, np.floating)
