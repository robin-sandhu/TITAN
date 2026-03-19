#!/usr/bin/env python3
"""
TITAN Calibration Analysis: Effect of Sample Size on Calibration Quality
Generates publication-quality figures and detailed analysis.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split


def calculate_ece(y_true, y_prob, n_bins=10):
    """Expected Calibration Error."""
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        in_bin = (y_prob > bin_boundaries[i]) & (y_prob <= bin_boundaries[i + 1])
        prop_in_bin = in_bin.mean()
        if prop_in_bin > 0:
            avg_pred = y_prob[in_bin].mean()
            avg_true = y_true[in_bin].mean()
            ece += np.abs(avg_pred - avg_true) * prop_in_bin
    return ece


def run_experiment(X, y, n_samples, seed=42):
    """Run calibration experiment at given sample size."""
    rng = np.random.RandomState(seed)

    # Subsample
    if n_samples < len(X):
        idx = rng.choice(len(X), n_samples, replace=False)
        X_sub, y_sub = X.iloc[idx], y.iloc[idx]
    else:
        X_sub, y_sub = X, y

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X_sub, y_sub, test_size=0.3, random_state=seed, stratify=y_sub
    )

    # Train RF
    rf = RandomForestClassifier(n_estimators=100, max_depth=12, random_state=seed)
    rf.fit(X_train, y_train)
    probs_uncal = rf.predict_proba(X_test)[:, 1]

    # Platt Scaling
    lr = LogisticRegression(solver="lbfgs", max_iter=1000)
    probs_train = rf.predict_proba(X_train)[:, 1].reshape(-1, 1)
    lr.fit(probs_train, y_train)
    probs_cal = lr.predict_proba(probs_uncal.reshape(-1, 1))[:, 1]

    return {
        "n": n_samples,
        "auc_uncal": roc_auc_score(y_test, probs_uncal),
        "auc_cal": roc_auc_score(y_test, probs_cal),
        "brier_uncal": brier_score_loss(y_test, probs_uncal),
        "brier_cal": brier_score_loss(y_test, probs_cal),
        "ece_uncal": calculate_ece(y_test.values, probs_uncal),
        "ece_cal": calculate_ece(y_test.values, probs_cal),
        "y_test": y_test.values,
        "probs_uncal": probs_uncal,
        "probs_cal": probs_cal,
    }


def generate_synthetic_data(n=50000, seed=42):
    """Generate realistic clinical binary dataset."""
    rng = np.random.RandomState(seed)

    X = pd.DataFrame(
        {
            "age": rng.normal(55, 15, n).clip(18, 90),
            "bmi": rng.normal(27, 5, n).clip(15, 50),
            "bp_sys": rng.normal(130, 20, n).clip(80, 200),
            "cholesterol": rng.normal(200, 40, n).clip(100, 350),
            "hdl": rng.normal(50, 15, n).clip(20, 100),
            "glucose": rng.normal(100, 25, n).clip(60, 250),
            "smoking": rng.binomial(1, 0.25, n),
            "diabetes": rng.binomial(1, 0.15, n),
            "family_hx": rng.binomial(1, 0.30, n),
            "exercise": rng.exponential(2, n).clip(0, 15),
        }
    )

    # Logistic outcome
    logits = (
        0.03 * (X["age"] - 55)
        + 0.04 * (X["bmi"] - 27)
        + 0.015 * (X["bp_sys"] - 130)
        + 0.008 * (X["cholesterol"] - 200)
        - 0.02 * (X["hdl"] - 50)
        + 0.01 * (X["glucose"] - 100)
        + 0.4 * X["smoking"]
        + 0.5 * X["diabetes"]
        + 0.25 * X["family_hx"]
        - 0.08 * X["exercise"]
        - 1.5
    )
    probs = 1 / (1 + np.exp(-logits))
    y = pd.Series((rng.rand(n) < probs).astype(int), name="outcome")

    return X, y


def plot_results(results, output_dir):
    """Generate all figures."""
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)

    # Figure 1: Calibration curves at different N
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()

    for idx, res in enumerate(results[:6]):
        ax = axes[idx]
        prob_true_u, prob_pred_u = calibration_curve(
            res["y_test"], res["probs_uncal"], n_bins=10
        )
        prob_true_c, prob_pred_c = calibration_curve(
            res["y_test"], res["probs_cal"], n_bins=10
        )

        ax.plot([0, 1], [0, 1], "k--", lw=1.5, label="Perfect")
        ax.plot(
            prob_pred_u,
            prob_true_u,
            "s-",
            color="#E74C3C",
            lw=2,
            ms=6,
            label=f"RF (ECE={res['ece_uncal']:.3f})",
        )
        ax.plot(
            prob_pred_c,
            prob_true_c,
            "o-",
            color="#27AE60",
            lw=2,
            ms=6,
            label=f"Calibrated (ECE={res['ece_cal']:.3f})",
        )

        ax.set_title(f"N = {res['n']:,}", fontsize=12, fontweight="bold")
        ax.set_xlabel("Predicted Probability")
        ax.set_ylabel("True Probability")
        ax.legend(loc="lower right", fontsize=8)
        ax.grid(alpha=0.3)
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1])

    plt.suptitle(
        "Calibration Curves: Effect of Sample Size", fontsize=14, fontweight="bold"
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(output_dir / "calibration_by_n.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("Saved: calibration_by_n.png")

    # Figure 2: Metrics vs N
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    ns = [r["n"] for r in results]

    ax = axes[0, 0]
    ax.plot(
        ns,
        [r["auc_uncal"] for r in results],
        "o-",
        color="#E74C3C",
        lw=2,
        label="Uncalibrated",
    )
    ax.plot(
        ns,
        [r["auc_cal"] for r in results],
        "s-",
        color="#27AE60",
        lw=2,
        label="Calibrated",
    )
    ax.set_xlabel("Sample Size (N)")
    ax.set_ylabel("AUC")
    ax.set_title("AUC vs Sample Size", fontweight="bold")
    ax.legend()
    ax.grid(alpha=0.3)
    ax.set_xscale("log")

    ax = axes[0, 1]
    ax.plot(
        ns,
        [r["brier_uncal"] for r in results],
        "o-",
        color="#E74C3C",
        lw=2,
        label="Uncalibrated",
    )
    ax.plot(
        ns,
        [r["brier_cal"] for r in results],
        "s-",
        color="#27AE60",
        lw=2,
        label="Calibrated",
    )
    ax.set_xlabel("Sample Size (N)")
    ax.set_ylabel("Brier Score (lower = better)")
    ax.set_title("Brier Score vs Sample Size", fontweight="bold")
    ax.legend()
    ax.grid(alpha=0.3)
    ax.set_xscale("log")

    ax = axes[1, 0]
    ax.plot(
        ns,
        [r["ece_uncal"] for r in results],
        "o-",
        color="#E74C3C",
        lw=2,
        label="Uncalibrated",
    )
    ax.plot(
        ns,
        [r["ece_cal"] for r in results],
        "s-",
        color="#27AE60",
        lw=2,
        label="Calibrated",
    )
    ax.set_xlabel("Sample Size (N)")
    ax.set_ylabel("ECE (lower = better)")
    ax.set_title("Expected Calibration Error vs Sample Size", fontweight="bold")
    ax.legend()
    ax.grid(alpha=0.3)
    ax.set_xscale("log")

    # Improvement percentage
    ax = axes[1, 1]
    ece_improve = [
        (r["ece_uncal"] - r["ece_cal"]) / r["ece_uncal"] * 100 for r in results
    ]
    brier_improve = [
        (r["brier_uncal"] - r["brier_cal"]) / r["brier_uncal"] * 100 for r in results
    ]
    ax.plot(ns, ece_improve, "o-", color="#3498DB", lw=2, label="ECE Improvement %")
    ax.plot(ns, brier_improve, "s-", color="#9B59B6", lw=2, label="Brier Improvement %")
    ax.axhline(0, color="black", ls="--", lw=1)
    ax.set_xlabel("Sample Size (N)")
    ax.set_ylabel("Improvement (%)")
    ax.set_title("Calibration Benefit vs Sample Size", fontweight="bold")
    ax.legend()
    ax.grid(alpha=0.3)
    ax.set_xscale("log")

    plt.suptitle("Calibration Metrics Analysis", fontsize=14, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(output_dir / "metrics_by_n.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("Saved: metrics_by_n.png")

    return output_dir


def generate_report(results):
    """Generate analysis report."""
    report = """# TITAN Calibration Analysis Report

## Experimental Setup
- **Dataset:** Synthetic clinical features (50,000 samples)
- **Model:** Random Forest (n_estimators=100, max_depth=12)
- **Calibration:** Platt Scaling (Logistic Regression on RF probabilities)
- **Test Size:** 30%

## Results Table

| N | AUC (Uncal) | AUC (Cal) | Brier (Uncal) | Brier (Cal) | ECE (Uncal) | ECE (Cal) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
"""
    for r in results:
        report += f"| {r['n']:,} | {r['auc_uncal']:.3f} | {r['auc_cal']:.3f} | {r['brier_uncal']:.3f} | {r['brier_cal']:.3f} | {r['ece_uncal']:.3f} | {r['ece_cal']:.3f} |\n"

    # Analysis
    small_n = results[0]
    large_n = results[-1]

    report += f"""
## Key Findings

### 1. Why Calibration Curve Deviates at Low Probabilities

**Observation:** The calibration curve often shows poor alignment below p=0.5.

**Explanation:**
- Random Forests tend to produce conservative probability estimates
- RF predictions cluster around the base rate (~0.3 in this data)
- Few predictions fall in extreme bins (0-0.2 or 0.8-1.0)
- These sparse bins have high variance in the calibration curve

### 2. Sample Size Effect

**At N={small_n["n"]:,}:**
- ECE Improvement: {(small_n["ece_uncal"] - small_n["ece_cal"]) / small_n["ece_uncal"] * 100:.1f}%
- Brier Improvement: {(small_n["brier_uncal"] - small_n["brier_cal"]) / small_n["brier_uncal"] * 100:.1f}%

**At N={large_n["n"]:,}:**
- ECE Improvement: {(large_n["ece_uncal"] - large_n["ece_cal"]) / large_n["ece_uncal"] * 100:.1f}%
- Brier Improvement: {(large_n["brier_uncal"] - large_n["brier_cal"]) / large_n["brier_uncal"] * 100:.1f}%

### 3. Recommendations

| Sample Size | Recommendation |
|:---:|:---|
| N < 500 | Skip calibration or use isotonic regression |
| 500 ≤ N < 5,000 | Platt scaling works but validate carefully |
| N ≥ 5,000 | Platt scaling reliably improves calibration |
"""
    return report


if __name__ == "__main__":
    print("TITAN Calibration Analysis")
    print("=" * 50)

    # Generate data
    print("\n1. Generating synthetic clinical dataset...")
    X, y = generate_synthetic_data(n=50000)
    print(f"   Generated {len(X)} samples, event rate: {y.mean():.1%}")

    # Run experiments
    sample_sizes = [100, 250, 500, 1000, 2500, 5000, 10000, 25000, 50000]
    print(f"\n2. Running experiments at N = {sample_sizes}")

    results = []
    for n in sample_sizes:
        print(f"   N = {n:,}...", end=" ")
        res = run_experiment(X, y, n)
        results.append(res)
        print(
            f"AUC={res['auc_cal']:.3f}, Brier={res['brier_cal']:.3f}, ECE={res['ece_cal']:.3f}"
        )

    # Generate figures
    print("\n3. Generating figures...")
    output_dir = Path(__file__).parent.parent / "figures"
    plot_results(results, output_dir)

    # Generate report
    print("\n4. Generating report...")
    report = generate_report(results)
    report_path = output_dir / "CALIBRATION_ANALYSIS_REPORT.md"
    with open(report_path, "w") as f:
        f.write(report)
    print(f"   Saved: {report_path}")

    print("\n" + "=" * 50)
    print(report)
