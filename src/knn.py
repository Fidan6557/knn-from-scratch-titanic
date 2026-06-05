"""
src/knn.py
KNN classifier/regressor implemented in pure vectorized NumPy.
No Python for-loop over training points in the distance computation.
"""

import numpy as np


class KNN:
    """k-Nearest Neighbors classifier and regressor.

    Parameters
    ----------
    k : int
        Number of neighbors.
    metric : str
        Distance metric: 'euclidean' | 'manhattan' | 'minkowski'.
    q : float
        Minkowski exponent (used only when metric='minkowski').
    task : str
        'classification' or 'regression'.
    weights : str
        'uniform' (each neighbor votes equally) or 'distance' (bonus: vote
        weighted by 1/(d + eps)).
    """

    def __init__(
        self,
        k: int = 5,
        metric: str = "euclidean",   # 'euclidean' | 'manhattan' | 'minkowski'
        q: float = 2.0,              # used only when metric == 'minkowski'
        task: str = "classification",# 'classification' | 'regression'
        weights: str = "uniform",    # 'uniform' | 'distance' (bonus)
    ) -> None:
        if k < 1:
            raise ValueError(f"k must be >= 1, got {k}")
        if metric not in ("euclidean", "manhattan", "minkowski"):
            raise ValueError(f"Unknown metric '{metric}'")
        if task not in ("classification", "regression"):
            raise ValueError(f"Unknown task '{task}'")
        if weights not in ("uniform", "distance"):
            raise ValueError(f"weights must be 'uniform' or 'distance', got '{weights}'")

        self.k = k
        self.metric = metric
        self.q = q
        self.task = task
        self.weights = weights

        self._X_train: np.ndarray | None = None
        self._y_train: np.ndarray | None = None
        self._classes: np.ndarray | None = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit(self, X: np.ndarray, y: np.ndarray) -> "KNN":
        """Memorize the training data. Returns self."""
        self._X_train = np.asarray(X, dtype=float)
        self._y_train = np.asarray(y)
        if self.task == "classification":
            self._classes = np.unique(self._y_train)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict labels (classification) or values (regression)."""
        self._check_fitted()
        X = np.asarray(X, dtype=float)
        distances = self._compute_distances(X)        # (n_queries, N)
        nn_idx = self._knn_indices(distances)         # (n_queries, k)
        neighbor_labels = self._y_train[nn_idx]       # (n_queries, k)

        if self.task == "regression":
            return self._predict_regression(distances, nn_idx, neighbor_labels)
        return self._predict_classification(distances, nn_idx, neighbor_labels)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return per-class probabilities (classification only).
        Output shape: (n_queries, n_classes).

        With k neighbors, probabilities take values in {0, 1/k, 2/k, ..., 1},
        giving at most k+1 distinct values per class.
        """
        if self.task != "classification":
            raise ValueError("predict_proba is only available for classification.")
        self._check_fitted()

        X = np.asarray(X, dtype=float)
        distances = self._compute_distances(X)        # (n_queries, N)
        nn_idx = self._knn_indices(distances)         # (n_queries, k)
        neighbor_labels = self._y_train[nn_idx]       # (n_queries, k)

        n_queries = len(X)
        n_classes = len(self._classes)
        probas = np.zeros((n_queries, n_classes))

        if self.weights == "uniform":
            for j, c in enumerate(self._classes):
                # Vectorized count: no loop over training points
                probas[:, j] = np.sum(neighbor_labels == c, axis=1) / self.k
        else:  # distance weights (bonus)
            eps = 1e-8
            nn_dists = distances[np.arange(n_queries)[:, None], nn_idx]  # (n_q, k)
            w = 1.0 / (nn_dists + eps)                                    # (n_q, k)
            w_sum = np.sum(w, axis=1, keepdims=True)                      # (n_q, 1)
            for j, c in enumerate(self._classes):
                mask = (neighbor_labels == c).astype(float)
                probas[:, j] = np.sum(w * mask, axis=1) / w_sum[:, 0]

        return probas

    # ------------------------------------------------------------------
    # Distance computation — vectorized, no Python loop over train pts
    # ------------------------------------------------------------------

    def _compute_distances(self, X: np.ndarray) -> np.ndarray:
        """Compute pairwise distances between query set X (n_queries, p)
        and the memorized training set (N, p).

        Returns an array of shape (n_queries, N).

        Complexity
        ----------
        Time  : O(n_queries * N * p)  — one broadcasting operation.
        Memory: O(n_queries * N * p)  for the diff tensor, then collapsed
                to O(n_queries * N)   for the distance matrix.

        No Python for-loop iterates over training points; broadcasting
        handles the full pairwise computation in a single NumPy call.
        """
        # diff shape: (n_queries, N, p)  — pure broadcasting, no Python loop
        diff = X[:, np.newaxis, :] - self._X_train[np.newaxis, :, :]

        if self.metric == "euclidean":
            return np.sqrt(np.sum(diff ** 2, axis=2))

        if self.metric == "manhattan":
            return np.sum(np.abs(diff), axis=2)

        # minkowski (q=1 == manhattan, q=2 == euclidean as special cases)
        return np.sum(np.abs(diff) ** self.q, axis=2) ** (1.0 / self.q)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _knn_indices(self, distances: np.ndarray) -> np.ndarray:
        """Return indices of k nearest neighbors for every query.
        Shape: (n_queries, k). Ties in distance are broken by array order
        (consistent with np.argpartition's stability guarantee absent).
        """
        k = min(self.k, distances.shape[1])
        # argpartition places the k smallest at positions 0..k-1 (unsorted)
        return np.argpartition(distances, k - 1, axis=1)[:, :k]

    def _predict_classification(
        self,
        distances: np.ndarray,
        nn_idx: np.ndarray,
        neighbor_labels: np.ndarray,
    ) -> np.ndarray:
        n_queries = len(nn_idx)
        n_classes = len(self._classes)

        if self.weights == "uniform":
            votes = np.zeros((n_queries, n_classes))
            for j, c in enumerate(self._classes):
                votes[:, j] = np.sum(neighbor_labels == c, axis=1)
        else:  # distance
            eps = 1e-8
            nn_dists = distances[np.arange(n_queries)[:, None], nn_idx]
            w = 1.0 / (nn_dists + eps)
            votes = np.zeros((n_queries, n_classes))
            for j, c in enumerate(self._classes):
                votes[:, j] = np.sum(w * (neighbor_labels == c), axis=1)

        return self._classes[np.argmax(votes, axis=1)]

    def _predict_regression(
        self,
        distances: np.ndarray,
        nn_idx: np.ndarray,
        neighbor_labels: np.ndarray,
    ) -> np.ndarray:
        if self.weights == "uniform":
            return np.mean(neighbor_labels.astype(float), axis=1)

        eps = 1e-8
        n_queries = len(nn_idx)
        nn_dists = distances[np.arange(n_queries)[:, None], nn_idx]
        w = 1.0 / (nn_dists + eps)
        return (
            np.sum(w * neighbor_labels.astype(float), axis=1)
            / np.sum(w, axis=1)
        )

    def _check_fitted(self) -> None:
        if self._X_train is None:
            raise RuntimeError("Call fit() before predict().")

