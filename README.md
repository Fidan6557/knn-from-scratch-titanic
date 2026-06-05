# HW1 — k-Nearest Neighbors: From Implementation to Honest Evaluation

**Author:** Fidan Baghirova

---

## Overview

This project is a complete, from-scratch implementation of the **k-Nearest Neighbors (KNN)** algorithm applied to the classic **Titanic survival prediction** problem. The goal is not just to get a prediction working, but to build every component honestly — distance computation, evaluation metrics, data splitting, and cross-validation — without relying on sklearn for any core logic.

The project is structured around four parts:

1. **Exploratory Data Analysis** — understand the dataset before touching a model
2. **KNN Implementation** — vectorized NumPy, no Python loops over training points
3. **Honest Evaluation** — proper train/val/test split, five metrics from scratch
4. **Cross-Validation & Analysis** — k-fold CV, bias-variance tradeoff, feature scaling

A **bonus** ApproxKNN implementation using sklearn's BallTree explores the speed-accuracy tradeoff of approximate neighbor search.

---

## Project Structure

```
hw_1/
├── src/
│   ├── knn.py               ← KNN classifier & regressor (pure NumPy, no sklearn)
│   ├── metrics.py           ← 5 evaluation metrics from scratch
│   ├── splits.py            ← Stratified split + K-fold CV
│   ├── approx_knn.py        ← BONUS: Approximate KNN via BallTree
│   └── experiments.py       ← Runs all experiments, saves all figures
│
├── notebooks/
│   ├── 01_eda.ipynb         ← Part 1: Exploratory Data Analysis
│   ├── 02_evaluation.ipynb  ← Part 3: Honest Evaluation
│   └── 03_cross_validation.ipynb  ← Part 4: CV, Bias-Variance, Scaling
│
├── tests/
│   ├── test_knn.py          ← KNN sanity check vs sklearn's KNeighborsClassifier
│   └── test_metrics.py      ← Metrics sanity check vs sklearn
│
├── figures/                 ← All experiment figures (auto-generated)
│   ├── fig1_target_distribution.pdf
│   ├── fig2_feature_vs_target.pdf
│   ├── fig3_benchmark.pdf
│   ├── fig4_hyperparameter_sweep.pdf
│   ├── fig5_cv_f1.pdf
│   ├── fig6_cv_f1_scaled.pdf
│   └── fig7_approxknn_speed_accuracy.pdf
│
├── data/
│   └── titanic3.csv         ← Dataset (not included — download separately)
│
├── requirements.txt
├── pledge.txt
└── README.md
```

---

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/hw1-knn-titanic.git
cd hw1-knn-titanic
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

All required packages and their minimum versions:

```
numpy>=2.0
pandas>=2.1
matplotlib>=3.8
seaborn>=0.13
scikit-learn>=1.4
pytest>=7.4
```

> Python **3.11** is recommended for bit-for-bit reproducibility.

### 3. Download the dataset

The Titanic dataset is not included in this repository. Download `titanic3.csv` from the Vanderbilt Biostatistics archive:

```
https://hbiostat.org/data/repo/titanic3.csv
```

Place the file at:

```
data/titanic3.csv
```

---

## Running the Project

### Regenerate all figures

```bash
python src/experiments.py
```

This runs all experiments end-to-end and saves all 7 figures to `figures/`. Requires `data/titanic3.csv` to exist.

### Run tests

```bash
pytest tests/ -v
```

Tests verify that the custom KNN and metrics implementations match sklearn's output within a small numerical tolerance.

---

## Implementation Details

### `src/knn.py` — KNN Classifier & Regressor

A full KNN implementation supporting both **classification** and **regression** tasks.

**Key design choices:**

- **Vectorized distance computation** — pairwise distances between all query points and all training points are computed in a single NumPy broadcasting operation:
  ```python
  diff = X[:, np.newaxis, :] - X_train[np.newaxis, :, :]  # (n_queries, N, p)
  ```
  There is no Python `for`-loop over training points anywhere in `src/`.

- **Supported distance metrics:** `euclidean`, `manhattan`, `minkowski` (with configurable exponent `q`)

- **Neighbor selection** uses `np.argpartition` for O(N) partial sort instead of full O(N log N) sort — faster when only the top-k neighbors are needed.

- **Voting modes:**
  - `uniform` — each of the k neighbors votes equally
  - `distance` — neighbors are weighted by `1 / (distance + ε)`, so closer neighbors have more influence

- **`predict_proba`** returns per-class probability estimates, required for computing ROC AUC.

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `k` | int | 5 | Number of neighbors |
| `metric` | str | `'euclidean'` | Distance metric |
| `q` | float | 2.0 | Minkowski exponent |
| `task` | str | `'classification'` | `'classification'` or `'regression'` |
| `weights` | str | `'uniform'` | `'uniform'` or `'distance'` |

---

### `src/metrics.py` — Evaluation Metrics from Scratch

Five metrics implemented without sklearn, each operating on plain NumPy arrays:

| Metric | Formula | Notes |
|--------|---------|-------|
| `accuracy` | (TP + TN) / N | Fraction of correctly classified samples |
| `precision` | TP / (TP + FP) | Returns 0.0 when no positive predictions exist |
| `recall` | TP / (TP + FN) | Returns 0.0 when no actual positives exist |
| `f1_score` | 2 · P · R / (P + R) | Harmonic mean of precision and recall |
| `roc_auc` | Trapezoidal area under ROC curve | Built on a custom `roc_curve_from_scratch` |

**ROC curve implementation** handles a subtle KNN-specific problem: with `k` neighbors, predicted probabilities only take values in `{0, 1/k, 2/k, ..., 1}`, so many test points share the same score. The implementation enumerates only *distinct* score values as thresholds (identical to sklearn's behavior) and moves all tied-score points across the threshold simultaneously — avoiding spurious intermediate ROC curve points.

The convenience function `compute_all_metrics(y_true, y_pred, y_score)` returns all five metrics as a dictionary in one call.

---

### `src/splits.py` — Data Splitting

**`stratified_split`** performs a three-way (train / validation / test) split that preserves class proportions in each subset. For each class, indices are independently shuffled and split at `floor(n_class * train_frac)`. The default ratio is **60% / 20% / 20%**.

**`stratified_kfold`** yields K stratified folds for cross-validation. Class indices are assigned round-robin to folds, ensuring each fold contains approximately `n_class / K` samples from every class. Yields `Fold(X_train, X_val, y_train, y_val)` named tuples.

Both functions use `np.random.RandomState(seed=42)` for reproducibility.

---

### `src/approx_knn.py` — Approximate KNN (Bonus)

A BallTree-backed KNN wrapper with the same public API (`fit`, `predict`, `predict_proba`) as the main `KNN` class. BallTree organizes training points in a binary tree structure, reducing average-case query complexity from O(N·p) to O(log N · p).

The `leaf_size` parameter controls the accuracy-speed tradeoff: smaller values yield more accurate results but slower queries. Figure 7 (`fig7_approxknn_speed_accuracy.pdf`) visualizes this tradeoff experimentally.

---

### Data Preprocessing

The following columns are used from `titanic3.csv`:
`pclass`, `sex`, `age`, `sibsp`, `parch`, `fare`, `embarked`, `survived`

**Missing value strategy:**

| Column | Missing % | Strategy | Rationale |
|--------|-----------|----------|-----------|
| `age` | ~20% | Median imputation | Median is robust to the right skew from elderly passengers |
| `fare` | ~0.1% | Median imputation | Same rationale |
| `embarked` | ~0.2% | Mode imputation | Categorical with only 2 missing rows |

**Encoding:**

| Column | Encoding | Rationale |
|--------|----------|-----------|
| `sex` | Binary 0/1 (male=0, female=1) | Ordered binary |
| `pclass` | Ordinal numeric (1, 2, 3) | Already ordered |
| `embarked` | One-hot (C, Q, S → 3 columns) | Unordered nominal |

Final feature matrix shape: **(N, 9)** —
`pclass, sex_male, age, sibsp, parch, fare, embarked_C, embarked_Q, embarked_S`

---

## Reproducibility

All random operations use `np.random.seed(42)`. Run on **Python 3.11** with exact package versions from `requirements.txt` for bit-for-bit reproducibility across machines.

The test set is accessed **exactly once** (in `02_evaluation.ipynb`, cell 3.5) to prevent any form of data leakage. `StandardScaler` in the scaling experiment (Part 4.5) is fit **per training fold individually** — never on validation data.

---

