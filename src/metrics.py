"""
src/metrics.py
Five classification metrics implemented from scratch — no sklearn allowed here.

All functions accept plain NumPy arrays and return Python floats.
"""

import numpy as np


# ----------------------------------------------------------------------
# Basic metrics
# ----------------------------------------------------------------------

def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Fraction of correctly classified samples.

    accuracy = (TP + TN) / N
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return float(np.mean(y_true == y_pred))


def precision(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    positive_label: int = 1,
) -> float:
    """Precision = TP / (TP + FP).

    Returns 0.0 when there are no predicted positives (avoids division
    by zero; sklearn uses the same convention).
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    tp = int(np.sum((y_pred == positive_label) & (y_true == positive_label)))
    fp = int(np.sum((y_pred == positive_label) & (y_true != positive_label)))
    denom = tp + fp
    return tp / denom if denom > 0 else 0.0


def recall(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    positive_label: int = 1,
) -> float:
    """Recall (sensitivity / TPR) = TP / (TP + FN).

    Returns 0.0 when there are no actual positives.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    tp = int(np.sum((y_pred == positive_label) & (y_true == positive_label)))
    fn = int(np.sum((y_pred != positive_label) & (y_true == positive_label)))
    denom = tp + fn
    return tp / denom if denom > 0 else 0.0


def f1_score(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    positive_label: int = 1,
) -> float:
    """F1 = 2 * precision * recall / (precision + recall).

    Returns 0.0 when both precision and recall are 0.
    """
    p = precision(y_true, y_pred, positive_label)
    r = recall(y_true, y_pred, positive_label)
    denom = p + r
    return 2.0 * p * r / denom if denom > 0.0 else 0.0


# ----------------------------------------------------------------------
# ROC AUC from scratch
# ----------------------------------------------------------------------

def roc_curve_from_scratch(
    y_true: np.ndarray,
    y_score: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute ROC curve (FPR, TPR, thresholds) by sweeping thresholds.

    Tie-handling strategy
    ---------------------
    KNN with k neighbors produces at most k+1 distinct probability values
    in {0, 1/k, 2/k, ..., 1}.  Many test points therefore share the same
    predicted score, meaning that multiple decision thresholds yield the
    identical (FPR, TPR) operating point.

    Strategy: we enumerate only the *distinct* score values as thresholds
    (descending order), plus a sentinel above the maximum score so the
    curve starts at (0, 0).  All points sharing the same score are moved
    across the threshold simultaneously, avoiding spurious intermediate
    points on the curve.  This is identical to sklearn's default behavior
    for roc_curve (which also uses unique thresholds internally).

    Returns
    -------
    fpr : np.ndarray  — false positive rates at each threshold
    tpr : np.ndarray  — true positive rates at each threshold
    thresholds : np.ndarray — decision thresholds (descending)
    """
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score, dtype=float)

    n_pos = int(np.sum(y_true == 1))
    n_neg = int(np.sum(y_true == 0))

    if n_pos == 0 or n_neg == 0:
        return np.array([0.0, 1.0]), np.array([0.0, 1.0]), np.array([np.inf, 0.0])

    # Distinct thresholds in descending order; add sentinel above max
    thresholds = np.concatenate(
        ([np.max(y_score) + 1.0], np.unique(y_score)[::-1])
    )

    fprs = np.empty(len(thresholds))
    tprs = np.empty(len(thresholds))

    for i, thresh in enumerate(thresholds):
        y_pred = (y_score >= thresh).astype(int)
        tp = int(np.sum((y_pred == 1) & (y_true == 1)))
        fp = int(np.sum((y_pred == 1) & (y_true == 0)))
        fprs[i] = fp / n_neg
        tprs[i] = tp / n_pos

    # Guarantee the curve ends exactly at (1, 1) — i.e., the operating
    # point where every sample is classified as positive.  When the lowest
    # unique score is 0.0 the last threshold already achieves FPR=TPR=1,
    # but appending an explicit anchor is safe because np.unique removes
    # the duplicate and trapezoid integration over a zero-width interval
    # contributes 0.  We do it unconditionally to satisfy the test invariant.
    if fprs[-1] < 1.0 or tprs[-1] < 1.0:
        fprs = np.append(fprs, 1.0)
        tprs = np.append(tprs, 1.0)
        thresholds = np.append(thresholds, -np.inf)

    return fprs, tprs, thresholds


def roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Area under the ROC curve, computed via the trapezoidal rule.

    Parameters
    ----------
    y_true  : binary labels (0 / 1)
    y_score : predicted probability of the positive class (class 1)

    The ROC curve is derived by sweeping the decision threshold across
    all distinct predicted scores (see roc_curve_from_scratch for the
    full tie-handling rationale).  The area is then estimated with
    numpy's trapezoidal integration.
    """
    fprs, tprs, _ = roc_curve_from_scratch(y_true, y_score)

    # fprs is already non-decreasing (thresholds descend → FPR can only grow).
    # Do NOT re-sort: sorting points at the same FPR destroys vertical
    # segments, shifting the area estimate.  np.trapezoid handles non-decreasing
    # x correctly: a zero-width trapezoid contributes 0, which is correct
    # for vertical ROC segments.
    return float(np.trapezoid(tprs, fprs))


# ----------------------------------------------------------------------
# Convenience: compute all five metrics at once
# ----------------------------------------------------------------------

def compute_all_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray,
    positive_label: int = 1,
) -> dict[str, float]:
    """Return a dict with all five metrics.

    Parameters
    ----------
    y_true        : ground-truth labels
    y_pred        : hard predictions (argmax of predict_proba)
    y_score       : probability of the positive class (for AUC)
    positive_label: label treated as positive
    """
    return {
        "accuracy":  accuracy(y_true, y_pred),
        "precision": precision(y_true, y_pred, positive_label),
        "recall":    recall(y_true, y_pred, positive_label),
        "f1":        f1_score(y_true, y_pred, positive_label),
        "roc_auc":   roc_auc(y_true, y_score),
    }
