"""
src/splits.py
Stratified train/validation/test split and stratified K-fold cross-validation.
Implemented from scratch in NumPy — no sklearn in the logic.
"""

import numpy as np
from typing import Iterator, NamedTuple


# ----------------------------------------------------------------------
# Named tuple for a single fold
# ----------------------------------------------------------------------

class Fold(NamedTuple):
    X_train: np.ndarray
    X_val: np.ndarray
    y_train: np.ndarray
    y_val: np.ndarray


# ----------------------------------------------------------------------
# Stratified train / validation / test split  (Part 3.1)
# ----------------------------------------------------------------------

def stratified_split(
    X: np.ndarray,
    y: np.ndarray,
    train_frac: float = 0.6,
    val_frac: float = 0.2,
    test_frac: float = 0.2,
    seed: int = 42,
) -> tuple[np.ndarray, ...]:
    """Stratified three-way split preserving class proportions.

    Parameters
    ----------
    X          : feature matrix (N, p)
    y          : integer labels (N,)
    train_frac : fraction of data for training
    val_frac   : fraction of data for validation
    test_frac  : fraction of data for test
    seed       : random seed for reproducibility

    Returns
    -------
    X_train, X_val, X_test, y_train, y_val, y_test
        Six arrays; class proportions in each split deviate by at most
        ~0.5 percentage points from the overall proportion.

    Implementation
    --------------
    For each class we independently shuffle its indices, then split at
    floor(n_class * train_frac) and floor(n_class * (train_frac + val_frac)).
    Remainder (due to floor rounding) falls into the test set.
    """
    assert abs(train_frac + val_frac + test_frac - 1.0) < 1e-9, (
        "Fractions must sum to 1.0"
    )

    X = np.asarray(X)
    y = np.asarray(y)
    rng = np.random.RandomState(seed)
    classes = np.unique(y)

    train_idx: list[int] = []
    val_idx: list[int] = []
    test_idx: list[int] = []

    for c in classes:
        c_idx = np.where(y == c)[0]
        n_c = len(c_idx)
        shuffled = rng.permutation(c_idx)

        n_train = int(np.floor(n_c * train_frac))
        n_val = int(np.floor(n_c * val_frac))
        # n_test = remainder (avoids rounding losses)

        train_idx.extend(shuffled[:n_train].tolist())
        val_idx.extend(shuffled[n_train: n_train + n_val].tolist())
        test_idx.extend(shuffled[n_train + n_val:].tolist())

    # Shuffle final indices so classes are intermixed
    train_idx = rng.permutation(train_idx)
    val_idx = rng.permutation(val_idx)
    test_idx = rng.permutation(test_idx)

    return (
        X[train_idx], X[val_idx], X[test_idx],
        y[train_idx], y[val_idx], y[test_idx],
    )


# ----------------------------------------------------------------------
# Stratified K-fold cross-validation  (Part 4.1)
# ----------------------------------------------------------------------

def stratified_kfold(
    X: np.ndarray,
    y: np.ndarray,
    K: int = 5,
    seed: int = 42,
) -> Iterator[Fold]:
    """Yield K stratified folds preserving class proportions.

    Parameters
    ----------
    X    : feature matrix (N, p)
    y    : integer labels (N,)
    K    : number of folds
    seed : random seed

    Yields
    ------
    Fold(X_train, X_val, y_train, y_val)

    Implementation
    --------------
    For each class we shuffle its indices and assign them round-robin to
    folds 0, 1, ..., K-1.  This ensures each fold contains approximately
    n_class / K samples from every class.
    """
    X = np.asarray(X)
    y = np.asarray(y)
    rng = np.random.RandomState(seed)
    n = len(y)
    classes = np.unique(y)

    # fold_assignment[i] ∈ {0, ..., K-1}
    fold_assignment = np.empty(n, dtype=int)

    for c in classes:
        c_idx = np.where(y == c)[0]
        shuffled = rng.permutation(c_idx)
        for rank, idx in enumerate(shuffled):
            fold_assignment[idx] = rank % K

    for fold in range(K):
        val_mask = fold_assignment == fold
        train_mask = ~val_mask
        yield Fold(
            X_train=X[train_mask],
            X_val=X[val_mask],
            y_train=y[train_mask],
            y_val=y[val_mask],
        )


# ----------------------------------------------------------------------
# Helper: check class proportions across splits
# ----------------------------------------------------------------------

def class_proportions(y: np.ndarray, positive_label: int = 1) -> float:
    """Return fraction of samples belonging to positive_label."""
    return float(np.mean(y == positive_label))
