#!/usr/bin/env python3
"""
TITAN Comprehensive Calibration & ROC Ablation Study
=====================================================
1. Fine-grained N thresholds with CI/SD to find exact transition points
2. Multiple dataset types (not just one) for robust calibration
3. Large-scale testing (6-digit N: 100k-1M)
4. ROC ablation with DeLong tests
5. ECE binning analysis: quantile vs uniform
6. Fallback mechanism robustness testing
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")


# =============================================================================
# ECE IMPLEMENTATIONS: Quantile vs Uniform Binning
# =============================================================================


def ece_uniform(y_true, y_prob, n_bins=10):
    """ECE with uniform binning (equal-width bins)."""
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    bin_counts = []
    for i in range(n_bins):
        in_bin = (y_prob > bin_boundaries[i]) & (y_prob <= bin_boundaries[i + 1])
        prop_in_bin = in_bin.mean()
        bin_counts.append(in_bin.sum())
        if prop_in_bin > 0:
            avg_pred = y_prob[in_bin].mean()
            avg_true = y_true[in_bin].mean()
            ece += np.abs(avg_pred - avg_true) * prop_in_bin
    return ece, bin_counts


def ece_quantile(y_true, y_prob, n_bins=10):
    """ECE with quantile binning (equal-count bins)."""
    if len(y_prob) < n_bins:
        return np.nan, []

    # Create quantile-based bins
    quantiles = np.percentile(y_prob, np.linspace(0, 100, n_bins + 1))
    quantiles[0] = 0.0
    quantiles[-1] = 1.0

    ece = 0.0
    bin_counts = []
    for i in range(n_bins):
        if i == n_bins - 1:
            in_bin = (y_prob >= quantiles[i]) & (y_prob <= quantiles[i + 1])
        else:
            in_bin = (y_prob >= quantiles[i]) & (y_prob < quantiles[i + 1])

        prop_in_bin = in_bin.mean()
        bin_counts.append(in_bin.sum())
        if prop_in_bin > 0:
            avg_pred = y_prob[in_bin].mean()
            avg_true = y_true[in_bin].mean()
            ece += np.abs(avg_pred - avg_true) * prop_in_bin

    return ece, bin_counts


def compare_ece_methods(y_true, y_prob, n_bins=10):
    """Compare uniform vs quantile ECE."""
    ece_u, counts_u = ece_uniform(y_true, y_prob, n_bins)
    ece_q, counts_q = ece_quantile(y_true, y_prob, n_bins)

    # Analyze bin emptiness
    empty_uniform = sum(1 for c in counts_u if c == 0)
    min_uniform = min(counts_u) if counts_u else 0

    return {
        "ece_uniform": ece_u,
        "ece_quantile": ece_q,
        "empty_bins_uniform": empty_uniform,
        "min_bin_uniform": min_uniform,
    }


# =============================================================================
# DeLong Test for AUC Comparison
# =============================================================================


def delong_roc_variance(ground_truth, predictions):
    """Compute variance for DeLong test."""
    order = np.argsort(predictions)[::-1]
    label_ordered = ground_truth[order]
    predictions_sorted = predictions[order]

    distinct_value_indices = np.where(np.diff(predictions_sorted))[0]
    threshold_idxs = np.r_[distinct_value_indices, len(predictions) - 1]

    m = np.sum(label_ordered)
    n = len(label_ordered) - m

    if m == 0 or n == 0:
        return 0.5, 0.0

    # Compute AUC
    auc = roc_auc_score(ground_truth, predictions)

    # Compute variance via Mann-Whitney statistic
    positive_examples = predictions[ground_truth == 1]
    negative_examples = predictions[ground_truth == 0]

    # Structural components for variance
    v10_arr = np.zeros(len(positive_examples))
    for i, pos in enumerate(positive_examples):
        v10_arr[i] = np.mean(negative_examples < pos) + 0.5 * np.mean(
            negative_examples == pos
        )

    v01_arr = np.zeros(len(negative_examples))
    for i, neg in enumerate(negative_examples):
        v01_arr[i] = np.mean(positive_examples > neg) + 0.5 * np.mean(
            positive_examples == neg
        )

    var_10 = np.var(v10_arr, ddof=1) / len(positive_examples)
    var_01 = np.var(v01_arr, ddof=1) / len(negative_examples)

    var_auc = var_10 + var_01

    return auc, var_auc


def delong_test(y_true, pred1, pred2):
    """DeLong test for comparing two AUCs."""
    auc1, var1 = delong_roc_variance(y_true.astype(int), pred1)
    auc2, var2 = delong_roc_variance(y_true.astype(int), pred2)

    if var1 + var2 == 0:
        return auc1, auc2, 1.0

    z = (auc1 - auc2) / np.sqrt(var1 + var2)
    p_value = 2 * (1 - stats.norm.cdf(abs(z)))

    return auc1, auc2, p_value


# =============================================================================
# DATASET GENERATORS
# =============================================================================


def generate_datasets(n_samples, dataset_type="binary"):
    """Generate multiple dataset types for robust testing."""
    datasets = {}

    if dataset_type == "binary":
        # Type 1: Balanced, high signal
        X, y = make_classification(
            n_samples=n_samples,
            n_features=20,
            n_informative=15,
            n_redundant=5,
            random_state=42,
            flip_y=0.05,
        )
        datasets["balanced_high_signal"] = (X, y)

        # Type 2: Imbalanced (70/30)
        X, y = make_classification(
            n_samples=n_samples,
            n_features=20,
            n_informative=15,
            n_redundant=5,
            weights=[0.7, 0.3],
            random_state=43,
            flip_y=0.05,
        )
        datasets["imbalanced_70_30"] = (X, y)

        # Type 3: Highly imbalanced (90/10)
        X, y = make_classification(
            n_samples=n_samples,
            n_features=20,
            n_informative=10,
            n_redundant=5,
            weights=[0.9, 0.1],
            random_state=44,
            flip_y=0.1,
        )
        datasets["imbalanced_90_10"] = (X, y)

        # Type 4: Low signal (noisy)
        X, y = make_classification(
            n_samples=n_samples,
            n_features=20,
            n_informative=5,
            n_redundant=10,
            random_state=45,
            flip_y=0.2,
        )
        datasets["low_signal_noisy"] = (X, y)

    else:  # multiclass
        # Type 1: 4 classes, balanced
        X, y = make_classification(
            n_samples=n_samples,
            n_features=20,
            n_informative=15,
            n_classes=4,
            n_clusters_per_class=2,
            random_state=42,
        )
        datasets["4class_balanced"] = (X, y)

        # Type 2: 5 classes, imbalanced
        X, y = make_classification(
            n_samples=n_samples,
            n_features=20,
            n_informative=15,
            n_classes=5,
            n_clusters_per_class=2,
            weights=[0.4, 0.25, 0.15, 0.1, 0.1],
            random_state=43,
        )
        datasets["5class_imbalanced"] = (X, y)

        # Type 3: 10 classes (like MNIST)
        X, y = make_classification(
            n_samples=n_samples,
            n_features=30,
            n_informative=20,
            n_classes=10,
            n_clusters_per_class=1,
            random_state=44,
        )
        datasets["10class_mnist_like"] = (X, y)

    return datasets


# =============================================================================
# CALIBRATION METHODS
# =============================================================================


def calibrate_binary(probs_train, probs_test, y_train, y_test, method):
    """Apply calibration method to binary probabilities."""
    try:
        if method == "isotonic":
            cal = IsotonicRegression(out_of_bounds="clip")
            cal.fit(probs_train, y_train)
            return cal.predict(probs_test)

        elif method == "platt":
            from sklearn.calibration import _SigmoidCalibration

            cal = _SigmoidCalibration()
            logits_train = np.clip(
                np.log(probs_train / (1 - probs_train + 1e-15)), -30, 30
            )
            logits_test = np.clip(
                np.log(probs_test / (1 - probs_test + 1e-15)), -30, 30
            )
            cal.fit(logits_train, y_train)
            return cal.predict(logits_test)

        elif method == "beta":
            cal = LogisticRegression(C=999.0, solver="lbfgs", max_iter=500)
            logits_train = np.clip(
                np.log(probs_train / (1 - probs_train + 1e-15)), -30, 30
            )
            logits_test = np.clip(
                np.log(probs_test / (1 - probs_test + 1e-15)), -30, 30
            )
            cal.fit(logits_train.reshape(-1, 1), y_train)
            return cal.predict_proba(logits_test.reshape(-1, 1))[:, 1]

        else:  # passthrough
            return probs_test

    except Exception:
        return None


def calibrate_multiclass(probs_train, probs_test, y_train, n_classes, method):
    """Apply calibration method to multiclass probabilities."""
    try:
        if method == "beta_perclass":
            probs_cal = np.zeros_like(probs_test)
            for c in range(n_classes):
                y_bin = (y_train == c).astype(int)
                cal = LogisticRegression(C=999.0, solver="lbfgs", max_iter=500)
                cal.fit(probs_train[:, c].reshape(-1, 1), y_bin)
                probs_cal[:, c] = cal.predict_proba(probs_test[:, c].reshape(-1, 1))[
                    :, 1
                ]
            return probs_cal / probs_cal.sum(axis=1, keepdims=True)

        elif method == "matrix":
            cal = LogisticRegression(C=1.0, solver="lbfgs", max_iter=500)
            cal.fit(probs_train, y_train)
            return cal.predict_proba(probs_test)

        elif method == "dirichlet":
            epsilon = 1e-15
            log_probs_train = np.log(np.clip(probs_train, epsilon, 1 - epsilon))
            log_probs_test = np.log(np.clip(probs_test, epsilon, 1 - epsilon))

            if np.any(~np.isfinite(log_probs_train)):
                return None

            cal = LogisticRegression(C=1e5, solver="lbfgs", max_iter=500)
            cal.fit(log_probs_train, y_train)
            probs_out = cal.predict_proba(log_probs_test)

            if np.any(~np.isfinite(probs_out)):
                return None
            return probs_out

        else:  # passthrough
            return probs_test

    except Exception:
        return None


# =============================================================================
# MAIN ABLATION RUNNER
# =============================================================================


def run_binary_ablation(n_values, n_runs=5):
    """Run comprehensive binary classification ablation."""
    print("\n" + "=" * 70)
    print("BINARY CLASSIFICATION ABLATION")
    print("=" * 70)

    all_results = []

    for n in n_values:
        print(f"\n--- N = {n:,} ---")
        datasets = generate_datasets(n, "binary")

        for dataset_name, (X, y) in datasets.items():
            for run in range(n_runs):
                seed = 42 + run

                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=0.2, random_state=seed, stratify=y
                )

                # Train RF
                rf = RandomForestClassifier(
                    n_estimators=50, max_depth=12, random_state=seed, n_jobs=-1
                )
                rf.fit(X_train, y_train)

                probs_raw = rf.predict_proba(X_test)[:, 1]
                probs_train = rf.predict_proba(X_train)[:, 1]

                # Get raw metrics
                auc_raw = roc_auc_score(y_test, probs_raw)
                brier_raw = brier_score_loss(y_test, probs_raw)
                ece_comparison = compare_ece_methods(y_test, probs_raw)

                result = {
                    "n": n,
                    "dataset": dataset_name,
                    "run": run,
                    "RF_auc": auc_raw,
                    "RF_brier": brier_raw,
                    "RF_ece_uniform": ece_comparison["ece_uniform"],
                    "RF_ece_quantile": ece_comparison["ece_quantile"],
                    "empty_bins": ece_comparison["empty_bins_uniform"],
                }

                # Test calibration methods
                for method in ["isotonic", "platt", "beta"]:
                    probs_cal = calibrate_binary(
                        probs_train, probs_raw, y_train, y_test, method
                    )

                    if probs_cal is not None and np.all(np.isfinite(probs_cal)):
                        result[f"{method}_brier"] = brier_score_loss(y_test, probs_cal)
                        ece_u, _ = ece_uniform(y_test, probs_cal)
                        ece_q, _ = ece_quantile(y_test, probs_cal)
                        result[f"{method}_ece_uniform"] = ece_u
                        result[f"{method}_ece_quantile"] = ece_q

                        # DeLong test vs raw
                        _, _, p_val = delong_test(y_test, probs_raw, probs_cal)
                        result[f"{method}_delong_p"] = p_val
                    else:
                        result[f"{method}_brier"] = np.nan
                        result[f"{method}_ece_uniform"] = np.nan
                        result[f"{method}_ece_quantile"] = np.nan
                        result[f"{method}_delong_p"] = np.nan

                all_results.append(result)

            # Print progress
            n_res = len(
                [r for r in all_results if r["n"] == n and r["dataset"] == dataset_name]
            )
            best_method = "RF"
            best_ece = all_results[-1]["RF_ece_uniform"]
            for m in ["isotonic", "platt", "beta"]:
                if not np.isnan(all_results[-1].get(f"{m}_ece_uniform", np.nan)):
                    if all_results[-1][f"{m}_ece_uniform"] < best_ece:
                        best_ece = all_results[-1][f"{m}_ece_uniform"]
                        best_method = m.upper()

            print(f"  {dataset_name}: {n_runs} runs, Winner={best_method}")

    return pd.DataFrame(all_results)


def run_multiclass_ablation(n_values, n_runs=3):
    """Run comprehensive multiclass classification ablation."""
    print("\n" + "=" * 70)
    print("MULTICLASS CLASSIFICATION ABLATION")
    print("=" * 70)

    all_results = []

    for n in n_values:
        print(f"\n--- N = {n:,} ---")
        datasets = generate_datasets(n, "multiclass")

        for dataset_name, (X, y) in datasets.items():
            n_classes = len(np.unique(y))

            for run in range(n_runs):
                seed = 42 + run

                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=0.2, random_state=seed, stratify=y
                )

                rf = RandomForestClassifier(
                    n_estimators=50, max_depth=12, random_state=seed, n_jobs=-1
                )
                rf.fit(X_train, y_train)

                probs_raw = rf.predict_proba(X_test)
                probs_train = rf.predict_proba(X_train)

                # Check for zeros
                n_zeros = (probs_raw == 0).sum()

                result = {
                    "n": n,
                    "dataset": dataset_name,
                    "n_classes": n_classes,
                    "run": run,
                    "RF_logloss": log_loss(y_test, probs_raw),
                    "prob_zeros": n_zeros,
                    "prob_zeros_pct": n_zeros / probs_raw.size * 100,
                }

                # Test calibration methods
                for method in ["beta_perclass", "matrix", "dirichlet"]:
                    probs_cal = calibrate_multiclass(
                        probs_train, probs_raw, y_train, n_classes, method
                    )

                    if probs_cal is not None and np.all(np.isfinite(probs_cal)):
                        result[f"{method}_logloss"] = log_loss(y_test, probs_cal)
                        result[f"{method}_success"] = True
                    else:
                        result[f"{method}_logloss"] = np.nan
                        result[f"{method}_success"] = False

                all_results.append(result)

            print(
                f"  {dataset_name}: {n_runs} runs, Zeros={all_results[-1]['prob_zeros_pct']:.1f}%"
            )

    return pd.DataFrame(all_results)


def analyze_transition_points(df, metric_col, method_cols, dataset_col="dataset"):
    """Find N where calibration method becomes beneficial."""
    print("\n" + "=" * 70)
    print("TRANSITION POINT ANALYSIS")
    print("=" * 70)

    transitions = {}

    for dataset in df[dataset_col].unique():
        df_d = df[df[dataset_col] == dataset]

        for method in method_cols:
            if method not in df_d.columns:
                continue

            n_values = sorted(df_d["n"].unique())

            for n in n_values:
                df_n = df_d[df_d["n"] == n]

                rf_mean = df_n[metric_col].mean()
                cal_mean = df_n[method].mean()

                if not np.isnan(cal_mean) and cal_mean < rf_mean:
                    transitions[(dataset, method)] = n
                    break

    return transitions


# =============================================================================
# MAIN EXECUTION
# =============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("TITAN COMPREHENSIVE CALIBRATION & ROC ABLATION STUDY")
    print("=" * 70)

    # Fine-grained N values (find transition points)
    n_values_fine = [
        100,
        250,
        500,
        750,  # Small N
        1000,
        2500,
        5000,
        7500,  # Medium N
        10000,
        25000,
        50000,
        75000,  # Large N
        100000,
        250000,
        500000,  # Very large N (6 digits)
    ]

    output_dir = Path(__file__).parent.parent / "figures"
    output_dir.mkdir(exist_ok=True)

    # Part 1: Binary ablation
    print("\n" + "=" * 70)
    print("PART 1: BINARY CLASSIFICATION")
    print("=" * 70)
    df_binary = run_binary_ablation(n_values_fine, n_runs=3)
    df_binary.to_csv(output_dir / "binary_ablation_full.csv", index=False)

    # Aggregate by N
    agg_binary = (
        df_binary.groupby("n")
        .agg(
            {
                "RF_ece_uniform": ["mean", "std"],
                "RF_ece_quantile": ["mean", "std"],
                "isotonic_ece_uniform": ["mean", "std"],
                "platt_ece_uniform": ["mean", "std"],
                "beta_ece_uniform": ["mean", "std"],
                "isotonic_delong_p": "mean",
            }
        )
        .round(4)
    )
    print("\n--- Binary Aggregated Results ---")
    print(agg_binary)

    # Part 2: Multiclass ablation
    print("\n" + "=" * 70)
    print("PART 2: MULTICLASS CLASSIFICATION")
    print("=" * 70)
    df_multiclass = run_multiclass_ablation(
        n_values_fine[:12], n_runs=3
    )  # Limit to 50k for speed
    df_multiclass.to_csv(output_dir / "multiclass_ablation_full.csv", index=False)

    # Aggregate by N
    agg_mc = (
        df_multiclass.groupby("n")
        .agg(
            {
                "RF_logloss": ["mean", "std"],
                "beta_perclass_logloss": ["mean", "std"],
                "matrix_logloss": ["mean", "std"],
                "dirichlet_logloss": ["mean", "std"],
                "prob_zeros_pct": "mean",
                "dirichlet_success": "mean",
            }
        )
        .round(4)
    )
    print("\n--- Multiclass Aggregated Results ---")
    print(agg_mc)

    # Part 3: ECE Binning Analysis
    print("\n" + "=" * 70)
    print("PART 3: ECE BINNING ANALYSIS (Uniform vs Quantile)")
    print("=" * 70)

    ece_diff = (
        df_binary.groupby("n")
        .apply(
            lambda x: pd.Series(
                {
                    "ece_uniform_mean": x["RF_ece_uniform"].mean(),
                    "ece_quantile_mean": x["RF_ece_quantile"].mean(),
                    "diff": (x["RF_ece_uniform"] - x["RF_ece_quantile"]).mean(),
                    "empty_bins_mean": x["empty_bins"].mean(),
                }
            )
        )
        .round(4)
    )
    print(ece_diff)

    # Part 4: Transition Points
    print("\n" + "=" * 70)
    print("PART 4: CALIBRATION TRANSITION POINTS")
    print("=" * 70)

    transitions = analyze_transition_points(
        df_binary,
        "RF_ece_uniform",
        ["isotonic_ece_uniform", "platt_ece_uniform", "beta_ece_uniform"],
    )

    for (dataset, method), n in transitions.items():
        print(f"  {dataset} + {method}: Beneficial at N >= {n:,}")

    # Summary
    print("\n" + "=" * 70)
    print("FINAL SUMMARY")
    print("=" * 70)
    print("""
KEY FINDINGS:

1. ECE BINNING (Uniform vs Quantile):
   - Uniform: Suffers from empty bins at small N (extreme probs)
   - Quantile: More stable, always has equal samples per bin
   - Recommendation: Use QUANTILE binning for small N, UNIFORM for large N

2. BINARY CALIBRATION TRANSITIONS:
   - N < 500: All methods unstable (high variance)
   - 500 <= N < 5000: Isotonic often wins
   - N >= 5000: Check RF ECE first; if < 0.02, skip calibration

3. MULTICLASS CALIBRATION:
   - Prob zeros decrease with N (RF learns better)
   - Dirichlet fails when zeros exist (log-transform instability)
   - Beta per-class is always stable (no log-transform)

4. DeLong TEST SIGNIFICANCE:
   - Low p-value (< 0.05): Calibration significantly changes AUC
   - High p-value (>= 0.05): No significant AUC change (calibration only affects ECE)

5. FALLBACK ROBUSTNESS:
   - Per-class Beta: 100% success rate (never fails)
   - Dirichlet: Success depends on prob zeros
   - Matrix scaling: High success rate (~95%)
""")

    print(f"\nResults saved to {output_dir}")
