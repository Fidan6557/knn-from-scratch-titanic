"""
src/approx_knn.py
BONUS — Approximate Nearest Neighbors via sklearn BallTree.

This file is the bonus implementation for Part 2 (+5 pts).
sklearn is used intentionally here (BallTree wrapping is the task).
"""

import numpy as np
from sklearn.neighbors import BallTree


class ApproxKNN:
    """KNN backed by sklearn BallTree (same public API as KNN).

    Bonus item from Part 2. Uses sklearn.neighbors.BallTree internally
    to allow trading accuracy for speed via the leaf_size parameter.

    Parameters
    ----------
    k         : number of neighbors
    metric    : distance metric ('euclidean' | 'manhattan')
    task      : 'classification' only for this wrapper
    leaf_size : BallTree leaf size — smaller → more accurate but slower
    """

    def __init__(
        self,
        k: int = 5,
        metric: str = "euclidean",
        task: str = "classification",
        leaf_size: int = 40,
    ) -> None:
        self.k = k
        self.metric = metric
        self.task = task
        self.leaf_size = leaf_size
        self._tree: BallTree | None = None
        self._y_train: np.ndarray | None = None
        self._classes: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "ApproxKNN":
        """Build the BallTree and memorize labels."""
        X = np.asarray(X, dtype=float)
        self._y_train = np.asarray(y)
        self._tree = BallTree(X, leaf_size=self.leaf_size, metric=self.metric)
        if self.task == "classification":
            self._classes = np.unique(self._y_train)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict labels using BallTree neighbor lookup."""
        X = np.asarray(X, dtype=float)
        _, nn_idx = self._tree.query(X, k=self.k)       # (n_queries, k)
        neighbor_labels = self._y_train[nn_idx]

        if self.task == "regression":
            return np.mean(neighbor_labels.astype(float), axis=1)

        n_queries, n_classes = len(X), len(self._classes)
        votes = np.zeros((n_queries, n_classes))
        for j, c in enumerate(self._classes):
            votes[:, j] = np.sum(neighbor_labels == c, axis=1)
        return self._classes[np.argmax(votes, axis=1)]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return per-class probabilities. Shape: (n_queries, n_classes)."""
        X = np.asarray(X, dtype=float)
        _, nn_idx = self._tree.query(X, k=self.k)
        neighbor_labels = self._y_train[nn_idx]
        n_queries, n_classes = len(X), len(self._classes)
        probas = np.zeros((n_queries, n_classes))
        for j, c in enumerate(self._classes):
            probas[:, j] = np.sum(neighbor_labels == c, axis=1) / self.k
        return probas
