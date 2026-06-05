"""
src/experiments.py
Runs all experiments for HW1 and regenerates every figure saved in figures/.

Usage
-----
    python src/experiments.py

Requirements
------------
* data/titanic3.csv must exist before running (download instructions in README).
* np.random.seed(42) is set at entry.
* No sklearn calls appear in this file (baselines are handled in the notebooks).
"""

import os
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # headless backend — safe on all platforms
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

np.random.seed(42)

# Local imports (no sklearn)
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.knn import KNN
from src.approx_knn import ApproxKNN
from src.metrics import compute_all_metrics, roc_curve_from_scratch
from src.splits import stratified_split, stratified_kfold, class_proportions

FIGURES_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures")
os.makedirs(FIGURES_DIR, exist_ok=True)

# K values used throughout Parts 3 & 4
K_VALUES = [1, 3, 5, 7, 9, 11, 15, 21, 31, 51]

# Colour palette (colour-blind-friendly)
BLUE   = "#1f77b4"
ORANGE = "#ff7f0e"
GREEN  = "#2ca02c"
RED    = "#d62728"
PURPLE = "#9467bd"
METRIC_COLORS = [BLUE, ORANGE, GREEN, RED, PURPLE]

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "figure.dpi": 150,
})


# ======================================================================
# DATA LOADING AND CLEANING
# ======================================================================

def load_and_clean_data(
    csv_path: str = "data/titanic3.csv",
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Load titanic3, apply missing-data strategy, encode, return (df_clean, X, y).

    Columns used: pclass, sex, age, sibsp, parch, fare, embarked, survived.

    Missing-data strategy
    ---------------------
    age      (~20 % missing) : median imputation — median is robust to
                               the right skew caused by elderly passengers.
    fare     (~0.1% missing) : median imputation — same rationale.
    embarked (~0.2% missing) : mode imputation   — categorical; only 2
                               rows missing so mode is the lowest-bias choice.

    Encoding
    --------
    sex      : binary 0/1 (male=0, female=1) — ordered binary.
    pclass   : ordinal numeric (1, 2, 3) — already ordered.
    embarked : one-hot (C, Q, S → 3 binary columns) — unordered nominal.

    Final feature matrix shape: (N, 9)
      pclass, sex_male, age, sibsp, parch, fare,
      embarked_C, embarked_Q, embarked_S
    """
    df = pd.read_csv(csv_path)

    # Select relevant columns
    cols = ["pclass", "sex", "age", "sibsp", "parch", "fare", "embarked", "survived"]
    df = df[cols].copy()

    # Drop rows where target is missing
    df = df.dropna(subset=["survived"])
    df["survived"] = df["survived"].astype(int)

    # ── Missing data ──────────────────────────────────────────────────
    # age: median imputation
    age_median = df["age"].median()
    df["age"] = df["age"].fillna(age_median)

    # fare: median imputation
    fare_median = df["fare"].median()
    df["fare"] = df["fare"].fillna(fare_median)

    # embarked: mode imputation (most frequent port)
    embarked_mode = df["embarked"].mode()[0]
    df["embarked"] = df["embarked"].fillna(embarked_mode)

    # ── Encoding ──────────────────────────────────────────────────────
    # sex → binary (male=0, female=1)
    df["sex"] = (df["sex"] == "female").astype(int)

    # embarked → one-hot (3 columns, no drop_first for clarity)
    embarked_dummies = pd.get_dummies(df["embarked"], prefix="embarked")
    # Ensure all three columns are present even if one is absent in subset
    for col in ["embarked_C", "embarked_Q", "embarked_S"]:
        if col not in embarked_dummies.columns:
            embarked_dummies[col] = 0
    embarked_dummies = embarked_dummies[["embarked_C", "embarked_Q", "embarked_S"]]

    # Build final feature matrix
    feature_cols = ["pclass", "sex", "age", "sibsp", "parch", "fare"]
    df_feat = pd.concat([df[feature_cols], embarked_dummies], axis=1)

    X = df_feat.values.astype(float)
    y = df["survived"].values.astype(int)

    return df, X, y


def print_summary_statistics(df: pd.DataFrame) -> None:
    """Print summary statistics tables for EDA Part 1.1."""
    numeric_cols = ["age", "sibsp", "parch", "fare"]
    cat_cols = ["pclass", "sex", "embarked", "survived"]

    print("\n=== Numeric Feature Summary ===")
    stats = df[numeric_cols].agg(["mean", "median", "std", "count"]).T
    stats["missing"] = df[numeric_cols].isnull().sum()
    print(stats.round(3).to_string())

    print("\n=== Categorical Feature Value Counts ===")
    for col in cat_cols:
        print(f"\n{col}:")
        print(df[col].value_counts(dropna=False).to_string())


# ======================================================================
# PART 1 — EDA FIGURES
# ======================================================================

def plot_target_distribution(df: pd.DataFrame, save: bool = True) -> None:
    """Figure 1 — target distribution (Part 1.2)."""
    counts = df["survived"].value_counts().sort_index()
    labels = ["Did not survive (0)", "Survived (1)"]
    proportions = counts / counts.sum()

    fig, ax = plt.subplots(figsize=(5, 4))
    bars = ax.bar(labels, counts.values, color=[RED, BLUE], edgecolor="black", linewidth=0.7)
    for bar, prop in zip(bars, proportions):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 5,
            f"{prop:.2f}",
            ha="center", va="bottom", fontsize=9,
        )
    ax.set_title("Figure 1: Distribution of Survival (target variable)")
    ax.set_xlabel("Survived")
    ax.set_ylabel("Count")
    ax.set_ylim(0, counts.max() * 1.15)
    plt.tight_layout()
    if save:
        fig.savefig(os.path.join(FIGURES_DIR, "fig1_target_distribution.pdf"))
    plt.close(fig)
    print(f"Survival proportions: survived={proportions[1]:.2f}, "
          f"not survived={proportions[0]:.2f}")


def plot_feature_vs_target(df: pd.DataFrame, save: bool = True) -> None:
    """Figures 2a–2c — three feature-vs-target investigations (Part 1.3).

    Features chosen: sex (categorical), pclass (ordinal), age (continuous).
    """
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    # ── 2a: sex (categorical) — stacked bar ──────────────────────────
    ax = axes[0]
    sex_survival = df.groupby(["sex", "survived"]).size().unstack(fill_value=0)
    sex_labels = {0: "Male", 1: "Female"} if 0 in df["sex"].unique() else {}
    # sex is already encoded as 0/1 after cleaning
    bottom = np.zeros(len(sex_survival))
    for s_val, color, label in [(0, RED, "Not survived"), (1, BLUE, "Survived")]:
        if s_val in sex_survival.columns:
            ax.bar(
                sex_survival.index.map({0: "Male", 1: "Female"}),
                sex_survival[s_val],
                bottom=bottom,
                color=color,
                label=label,
                edgecolor="black", linewidth=0.5,
            )
            bottom += sex_survival[s_val].values
    ax.set_title("Figure 2a: Survival by Sex")
    ax.set_xlabel("Sex")
    ax.set_ylabel("Count")
    ax.legend()

    # ── 2b: pclass (ordinal) — grouped bar ───────────────────────────
    ax = axes[1]
    pclass_survival = df.groupby(["pclass", "survived"]).size().unstack(fill_value=0)
    x = np.arange(len(pclass_survival))
    width = 0.35
    ax.bar(x - width/2, pclass_survival.get(0, 0), width, color=RED,
           label="Not survived", edgecolor="black", linewidth=0.5)
    ax.bar(x + width/2, pclass_survival.get(1, 0), width, color=BLUE,
           label="Survived", edgecolor="black", linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels([f"Class {i}" for i in pclass_survival.index])
    ax.set_title("Figure 2b: Survival by Passenger Class")
    ax.set_xlabel("Passenger Class")
    ax.set_ylabel("Count")
    ax.legend()

    # ── 2c: age (continuous) — KDE grouped by survival ───────────────
    ax = axes[2]
    for s_val, color, label in [(0, RED, "Not survived"), (1, BLUE, "Survived")]:
        ages = df[df["survived"] == s_val]["age"].dropna().values
        # Manual KDE with Gaussian kernel
        x_range = np.linspace(ages.min() - 5, ages.max() + 5, 300)
        bw = 1.06 * np.std(ages) * len(ages) ** (-0.2)   # Silverman's rule
        kde = np.mean(
            np.exp(-0.5 * ((x_range[:, None] - ages[None, :]) / bw) ** 2),
            axis=1,
        ) / (bw * np.sqrt(2 * np.pi))
        ax.plot(x_range, kde, color=color, label=label, linewidth=1.8)
        ax.fill_between(x_range, kde, alpha=0.25, color=color)
    ax.set_title("Figure 2c: Age Distribution by Survival")
    ax.set_xlabel("Age (years)")
    ax.set_ylabel("Density")
    ax.legend()

    plt.tight_layout()
    if save:
        fig.savefig(os.path.join(FIGURES_DIR, "fig2_feature_vs_target.pdf"))
    plt.close(fig)


# ======================================================================
# PART 2 — COMPUTATIONAL BENCHMARK
# ======================================================================

def run_benchmark(X: np.ndarray, y: np.ndarray, save: bool = True) -> None:
    """Figure 3 — prediction time vs training-set size (Part 2.5).

    Uses Euclidean KNN with k=5 on a fixed test set of 100 random points.
    Training-set sizes: N ∈ {100, 500, 1000, 5000, 10000}.
    Synthetic data is used so results are independent of the Titanic size.
    """
    np.random.seed(42)
    p = 10
    N_values = [100, 500, 1000, 5000, 10_000]
    test_size = 100
    n_repeats = 3

    X_test_bench = np.random.randn(test_size, p)
    times = []

    for N in N_values:
        X_train_bench = np.random.randn(N, p)
        y_train_bench = np.random.randint(0, 2, N)
        knn = KNN(k=5, metric="euclidean").fit(X_train_bench, y_train_bench)

        elapsed = []
        for _ in range(n_repeats):
            t0 = time.perf_counter()
            knn.predict(X_test_bench)
            elapsed.append(time.perf_counter() - t0)
        times.append(np.median(elapsed))
        print(f"N={N:>6}: {np.median(elapsed)*1e3:.2f} ms (median of {n_repeats})")

    # Log-log fit to estimate scaling exponent
    log_N = np.log(N_values)
    log_t = np.log(times)
    slope, intercept = np.polyfit(log_N, log_t, 1)
    print(f"Empirical scaling exponent: {slope:.3f}  (theoretical O(N*p) -> exponent 1.0)")

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.loglog(N_values, times, "o-", color=BLUE, linewidth=1.8, markersize=6,
              label=f"Measured (exponent ≈ {slope:.2f})")
    # Reference O(N) line
    ref = np.exp(intercept) * np.array(N_values) ** 1.0
    ax.loglog(N_values, ref, "--", color=RED, linewidth=1.2, label="O(N) reference")
    ax.set_xlabel("Training-set size N")
    ax.set_ylabel("Prediction time (s)")
    ax.set_title("Figure 3: Prediction Time vs. Training-Set Size (log–log)")
    ax.legend()
    plt.tight_layout()
    if save:
        fig.savefig(os.path.join(FIGURES_DIR, "fig3_benchmark.pdf"))
    plt.close(fig)


# ======================================================================
# PART 3 — HYPERPARAMETER SWEEP
# ======================================================================

def run_hyperparameter_sweep(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    save: bool = True,
) -> int:
    """Figure 4 — 5-panel metric vs k sweep (Part 3.3).

    Returns the best k by validation F1.
    """
    metric_names = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    metric_labels = ["Accuracy", "Precision", "Recall", "F₁", "AUC-ROC"]
    results = {m: [] for m in metric_names}

    for k in K_VALUES:
        knn = KNN(k=k, metric="euclidean").fit(X_train, y_train)
        y_pred = knn.predict(X_val)
        y_score = knn.predict_proba(X_val)[:, 1]   # prob of class 1
        metrics = compute_all_metrics(y_val, y_pred, y_score, positive_label=1)
        for m in metric_names:
            results[m].append(metrics[m])

    best_k = K_VALUES[int(np.argmax(results["f1"]))]
    print(f"\nHyperparameter sweep (validation set):")
    print(f"  Best k by F1: k={best_k}  (F1={max(results['f1']):.4f})")

    fig, axes = plt.subplots(1, 5, figsize=(18, 4), sharey=False)
    for ax, name, label, color in zip(axes, metric_names, metric_labels, METRIC_COLORS):
        ax.plot(K_VALUES, results[name], "o-", color=color, linewidth=1.8, markersize=5)
        ax.axvline(best_k, color="black", linestyle="--", linewidth=1.0, alpha=0.6,
                   label=f"Best k={best_k}")
        ax.set_xlabel("k (number of neighbors)")
        ax.set_ylabel(label)
        ax.set_title(f"Figure 4: {label} vs. k")
        ax.set_xticks(K_VALUES)
        ax.tick_params(axis="x", rotation=45)
        ax.legend(fontsize=8)
    plt.suptitle("Figure 4: Validation Metrics vs. k (Hyperparameter Sweep)", y=1.01)
    plt.tight_layout()
    if save:
        fig.savefig(os.path.join(FIGURES_DIR, "fig4_hyperparameter_sweep.pdf"),
                    bbox_inches="tight")
    plt.close(fig)

    return best_k, results


# ======================================================================
# PART 4 — CV F1 VS k  (with and without scaling)
# ======================================================================

def run_cv_experiment(
    X_trainval: np.ndarray,
    y_trainval: np.ndarray,
    scale: bool = False,
    save: bool = True,
    suffix: str = "",
) -> dict[int, tuple[float, float]]:
    """Figure 5 (unscaled) / Figure 6 (scaled) — CV F1 vs k (Part 4.2 & 4.5).

    Parameters
    ----------
    X_trainval : training + validation data (test excluded)
    y_trainval : corresponding labels
    scale      : whether to apply per-fold StandardScaler (Part 4.5)
    suffix     : filename suffix to distinguish figures

    Returns
    -------
    dict mapping k → (mean_f1, std_f1)
    """
    cv_results: dict[int, tuple[float, float]] = {}

    for k in K_VALUES:
        fold_f1s = []
        for fold in stratified_kfold(X_trainval, y_trainval, K=5, seed=42):
            Xtr, Xv = fold.X_train, fold.X_val
            ytr, yv = fold.y_train, fold.y_val

            if scale:
                # Fit scaler on training fold ONLY (no leakage)
                mu = np.mean(Xtr, axis=0)
                sigma = np.std(Xtr, axis=0)
                sigma[sigma == 0] = 1.0   # prevent divide-by-zero
                Xtr = (Xtr - mu) / sigma
                Xv  = (Xv  - mu) / sigma

            knn = KNN(k=k, metric="euclidean").fit(Xtr, ytr)
            y_pred  = knn.predict(Xv)
            y_score = knn.predict_proba(Xv)[:, 1]
            m = compute_all_metrics(yv, y_pred, y_score, positive_label=1)
            fold_f1s.append(m["f1"])

        mean_f1 = float(np.mean(fold_f1s))
        std_f1  = float(np.std(fold_f1s))
        cv_results[k] = (mean_f1, std_f1)

    best_k_cv = max(cv_results, key=lambda k: cv_results[k][0])
    tag = "with scaling" if scale else "without scaling"
    print(f"\nCV experiment ({tag}):")
    for k in K_VALUES:
        mu, sd = cv_results[k]
        marker = " <- best" if k == best_k_cv else ""
        print(f"  k={k:>2}: mean F1={mu:.4f} +/- {sd:.4f}{marker}")

    # Figure
    means = [cv_results[k][0] for k in K_VALUES]
    stds  = [cv_results[k][1] for k in K_VALUES]
    means_arr = np.array(means)
    stds_arr  = np.array(stds)

    fig_idx = "5" if not scale else "6"
    fig_title = (
        f"Figure {fig_idx}: CV F₁ vs. k {'(with feature scaling)' if scale else '(no scaling)'}"
    )
    fname = f"fig{fig_idx}_cv_f1{'_scaled' if scale else ''}{suffix}.pdf"

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(K_VALUES, means_arr, "o-", color=BLUE, linewidth=1.8,
            markersize=5, label="Mean F₁")
    ax.fill_between(K_VALUES, means_arr - stds_arr, means_arr + stds_arr,
                    alpha=0.25, color=BLUE, label="±1 std")
    ax.axvline(best_k_cv, color="black", linestyle="--", linewidth=1.0, alpha=0.7,
               label=f"Best k={best_k_cv}")
    ax.set_xlabel("k (number of neighbors)")
    ax.set_ylabel("F₁ score")
    ax.set_title(fig_title)
    ax.set_xticks(K_VALUES)
    ax.tick_params(axis="x", rotation=45)
    ax.legend()
    plt.tight_layout()
    if save:
        fig.savefig(os.path.join(FIGURES_DIR, fname))
    plt.close(fig)

    return cv_results


# ======================================================================
# FINAL TEST-SET EVALUATION
# ======================================================================

def evaluate_on_test(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    best_k: int,
) -> dict[str, float]:
    """Run the final test-set evaluation exactly once (Part 3.5)."""
    knn = KNN(k=best_k, metric="euclidean").fit(X_train, y_train)
    y_pred  = knn.predict(X_test)
    y_score = knn.predict_proba(X_test)[:, 1]
    metrics = compute_all_metrics(y_test, y_pred, y_score, positive_label=1)
    print(f"\nFinal test-set evaluation (k={best_k}, Euclidean):")
    for name, val in metrics.items():
        print(f"  {name:>10}: {val:.4f}")
    return metrics


# ======================================================================
# MAJORITY-CLASS BASELINE
# ======================================================================

def majority_class_baseline(
    y_train: np.ndarray,
    y_val: np.ndarray,
) -> dict[str, float]:
    """Predict the majority class for every sample (Part 3.4)."""
    from src.metrics import compute_all_metrics
    maj = int(np.bincount(y_train).argmax())
    y_pred  = np.full(len(y_val), maj, dtype=int)
    y_score = np.full(len(y_val), float(maj), dtype=float)
    metrics = compute_all_metrics(y_val, y_pred, y_score, positive_label=1)
    return metrics


# ======================================================================
# BONUS 2 — ApproxKNN SPEED-ACCURACY BENCHMARK
# ======================================================================

def run_approxknn_benchmark(save: bool = True) -> None:
    """Figure 7 — BallTree speed-accuracy trade-off vs. leaf_size (Bonus 2).

    Synthetic dataset: N=100,000 training points, p=20 features, k=5.
    Sweeps leaf_size ∈ {1, 5, 10, 20, 40, 80, 150, 300, 600, 1200}.
    """
    np.random.seed(42)
    N_train, p, N_test = 100_000, 20, 500

    X_train = np.random.randn(N_train, p)
    y_train = (X_train[:, 0] + X_train[:, 1] > 0).astype(int)
    X_test  = np.random.randn(N_test, p)
    y_test  = (X_test[:, 0] + X_test[:, 1] > 0).astype(int)

    leaf_sizes = [1, 5, 10, 20, 40, 80, 150, 300, 600, 1200]
    times, accs = [], []

    for ls in leaf_sizes:
        approx = ApproxKNN(k=5, leaf_size=ls).fit(X_train, y_train)
        t0 = time.perf_counter()
        y_pred = approx.predict(X_test)
        times.append(time.perf_counter() - t0)
        accs.append(float(np.mean(y_pred == y_test)))
        print(f"  leaf_size={ls:>5}: {times[-1]*1000:.1f} ms, acc={accs[-1]:.4f}")

    fig, ax1 = plt.subplots(figsize=(7, 4))
    ax2 = ax1.twinx()
    l1, = ax1.plot(leaf_sizes, times, "o-", color=BLUE, linewidth=1.8,
                   markersize=5, label="Pred. time (s)")
    l2, = ax2.plot(leaf_sizes, accs, "s--", color=RED, linewidth=1.8,
                   markersize=5, label="Accuracy")
    ax1.set_xlabel("BallTree leaf_size")
    ax1.set_ylabel("Prediction time (s)", color=BLUE)
    ax2.set_ylabel("Accuracy", color=RED)
    ax1.tick_params(axis="y", labelcolor=BLUE)
    ax2.tick_params(axis="y", labelcolor=RED)
    ax1.set_title(
        "Figure 7: ApproxKNN Speed-Accuracy Trade-off vs. leaf_size\n"
        "(N=100,000, p=20, k=5)"
    )
    ax1.legend([l1, l2], [l1.get_label(), l2.get_label()], loc="center right")
    plt.tight_layout()
    if save:
        fig.savefig(os.path.join(FIGURES_DIR, "fig7_approxknn_speed_accuracy.pdf"))
    plt.close(fig)
    print("Bonus 2 benchmark complete.")


# ======================================================================
# ENTRY POINT
# ======================================================================

def main() -> None:
    np.random.seed(42)

    # ── Load data ────────────────────────────────────────────────────
    data_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "titanic3.csv"
    )
    print(f"Loading data from: {data_path}")
    df, X, y = load_and_clean_data(data_path)
    print(f"Dataset shape: N={X.shape[0]}, p={X.shape[1]}")
    print(f"Class balance: {np.mean(y):.3f} positive (survived)")

    # ── Part 1: EDA ───────────────────────────────────────────────────
    print_summary_statistics(df)
    plot_target_distribution(df)
    plot_feature_vs_target(df)

    # ── Split ─────────────────────────────────────────────────────────
    X_train, X_val, X_test, y_train, y_val, y_test = stratified_split(
        X, y, train_frac=0.6, val_frac=0.2, test_frac=0.2, seed=42
    )
    print(f"\nSplit sizes: train={len(y_train)}, val={len(y_val)}, test={len(y_test)}")
    print(f"Class proportions - train: {np.mean(y_train):.3f}, "
          f"val: {np.mean(y_val):.3f}, test: {np.mean(y_test):.3f}")

    # ── Part 2: Benchmark ─────────────────────────────────────────────
    run_benchmark(X, y)

    # ── Part 3: Hyperparameter sweep ──────────────────────────────────
    best_k, sweep_results = run_hyperparameter_sweep(X_train, y_train, X_val, y_val)

    # Majority baseline
    maj_metrics = majority_class_baseline(y_train, y_val)
    print(f"\nMajority-class baseline (val):")
    for n, v in maj_metrics.items():
        print(f"  {n:>10}: {v:.4f}")

    # Final test-set evaluation (done exactly once)
    test_metrics = evaluate_on_test(X_train, y_train, X_test, y_test, best_k)

    # ── Part 4: CV experiments ────────────────────────────────────────
    X_trainval = np.vstack([X_train, X_val])
    y_trainval = np.concatenate([y_train, y_val])

    cv_no_scale = run_cv_experiment(X_trainval, y_trainval, scale=False)
    cv_scaled   = run_cv_experiment(X_trainval, y_trainval, scale=True)

    best_k_cv_noscale = max(cv_no_scale, key=lambda k: cv_no_scale[k][0])
    best_k_cv_scaled  = max(cv_scaled,   key=lambda k: cv_scaled[k][0])

    print(f"\nComparison of k selection:")
    print(f"  Single-split val best k : {best_k}")
    print(f"  CV best k (no scaling)  : {best_k_cv_noscale}  "
          f"(mean F1={cv_no_scale[best_k_cv_noscale][0]:.4f})")
    print(f"  CV best k (scaled)      : {best_k_cv_scaled}  "
          f"(mean F1={cv_scaled[best_k_cv_scaled][0]:.4f})")

    mu_noscale = cv_no_scale[best_k_cv_noscale][0]
    mu_scaled  = cv_scaled[best_k_cv_scaled][0]
    print(f"\nScaling lift: {(mu_scaled - mu_noscale)*100:+.2f} percentage points")

    # ── Bonus 2: ApproxKNN speed-accuracy trade-off ───────────────────
    run_approxknn_benchmark()

    print("\nAll figures saved to figures/")


if __name__ == "__main__":
    main()
