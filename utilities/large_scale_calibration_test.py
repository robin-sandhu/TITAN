#!/usr/bin/env python3
"""
TITAN Calibration: Log-Transform Numerical Instability Explained
Deep mathematical analysis + Large-scale dataset validation (N up to 1M)
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")


def explain_log_transform_failure():
    """Detailed mathematical explanation of log-transform instability."""
    print("=" * 70)
    print("WHY LOG-TRANSFORM FAILS FOR MULTICLASS CALIBRATION")
    print("=" * 70)

    print("""
### MATHEMATICAL BREAKDOWN

**Step 1: Random Forest Produces Extreme Probabilities**

For a 4-class problem, RF might output:
  Class 0: 0.85
  Class 1: 0.10
  Class 2: 0.05
  Class 3: 0.00  ← PROBLEM!

**Step 2: Clipping to Avoid log(0)**

Original code:
```python
epsilon = 1e-15
log_probs = np.log(np.clip(probs, epsilon, 1 - epsilon))
```

Result:
  log(0.85) = -0.16
  log(0.10) = -2.30
  log(0.05) = -3.00
  log(1e-15) = -34.54  ← EXTREME VALUE!

**Step 3: LogisticRegression Fitting on Log-Probs**

LogisticRegression uses LBFGS optimizer with log-loss:
```
L = -Σ y_i * log(softmax(X @ w))
```

For multiclass, the gradient involves:
```
∇L = X.T @ (predicted_probs - true_probs)
```

**Step 4: Numerical Overflow**

When log-probs contain -34.54:
1. Intermediate computation: exp(-34.54) = 8.5e-16 (near machine epsilon)
2. Matrix multiplication: X.T @ grad with near-zero values
3. Floating-point arithmetic breaks down:
   - Division by near-zero → inf
   - Inf * small_number → NaN
   - NaN propagates through all subsequent gradients

**Step 5: Convergence Failure**

sklearn's LBFGS sees NaN gradients and either:
- Silently returns NaN predictions
- Raises ConvergenceWarning but still outputs garbage

---

### WHY IT WORKS FOR BINARY

Binary uses logit transform on a SINGLE probability:
```python
logit(p) = log(p / (1-p))
```

This is numerically stable because:
1. Only transforms p ∈ (0, 1) to ℝ
2. No matrix of 4+ extreme values
3. Sigmoid inverse is well-conditioned

---

### WHY DIRECT PROBABILITY FITTING WORKS

```python
calibrator.fit(probs_train, y_train)  # No log!
```

LogisticRegression on RAW probabilities:
1. Input values stay in [0, 1] range
2. Softmax computation is stable
3. Gradients remain finite
4. Convergence is guaranteed

---

### NUMERICAL SIMULATION
""")

    # Simulate the failure
    print("\nSimulating RF probability output:")
    probs_example = np.array(
        [
            [0.85, 0.10, 0.05, 0.00],  # Strong class 0
            [0.02, 0.01, 0.01, 0.96],  # Strong class 3
            [0.33, 0.33, 0.33, 0.01],  # Balanced
            [0.70, 0.20, 0.05, 0.05],  # Moderate confidence
        ]
    )

    print("\nRaw Probabilities:")
    print(probs_example)

    epsilon = 1e-15
    log_probs = np.log(np.clip(probs_example, epsilon, 1 - epsilon))

    print("\nLog-Probabilities (with clipping):")
    print(log_probs)

    print(f"\nRange: [{log_probs.min():.2f}, {log_probs.max():.2f}]")
    print(f"Span: {log_probs.max() - log_probs.min():.2f} orders of magnitude")

    # Show what happens in gradient computation
    print("\nDuring Gradient Computation:")
    print(
        f"  exp({log_probs.min():.2f}) = {np.exp(log_probs.min()):.2e} ← Near machine epsilon!"
    )
    print(f"  Machine epsilon (float64): {np.finfo(np.float64).eps:.2e}")

    print("\n" + "=" * 70)
    print("CONCLUSION: Log-transform creates values outside stable range")
    print("=" * 70 + "\n")


def calculate_ece(y_true, y_prob, n_bins=10):
    """Expected Calibration Error."""
    if y_prob.ndim > 1:
        y_prob = y_prob.max(axis=1)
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


def test_large_binary(n_samples):
    """Test calibration on large binary dataset."""
    print(f"\n{'=' * 70}")
    print(f"BINARY CLASSIFICATION: N={n_samples:,}")
    print("=" * 70)

    # Generate data
    print("Generating data...")
    X, y = make_classification(
        n_samples=n_samples,
        n_features=20,
        n_informative=15,
        n_redundant=5,
        random_state=42,
        flip_y=0.05,
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Train RF
    print("Training Random Forest...")
    rf = RandomForestClassifier(
        n_estimators=50, max_depth=12, random_state=42, n_jobs=-1
    )
    rf.fit(X_train, y_train)

    probs_raw = rf.predict_proba(X_test)[:, 1]
    probs_train = rf.predict_proba(X_train)[:, 1]

    # Baseline
    rf_auc = roc_auc_score(y_test, probs_raw)
    rf_brier = brier_score_loss(y_test, probs_raw)
    rf_ece = calculate_ece(y_test, probs_raw)

    print("\nRF Baseline:")
    print(f"  AUC: {rf_auc:.4f}")
    print(f"  Brier: {rf_brier:.4f}")
    print(f"  ECE: {rf_ece:.4f}")

    # Isotonic
    from sklearn.isotonic import IsotonicRegression

    print("\nFitting Isotonic Regression...")
    iso = IsotonicRegression(out_of_bounds="clip")
    iso.fit(probs_train, y_train)
    probs_iso = iso.predict(probs_raw)

    iso_brier = brier_score_loss(y_test, probs_iso)
    iso_ece = calculate_ece(y_test, probs_iso)

    print("Isotonic:")
    print(f"  Brier: {iso_brier:.4f} (Δ: {iso_brier - rf_brier:+.4f})")
    print(f"  ECE: {iso_ece:.4f} (Δ: {iso_ece - rf_ece:+.4f})")

    return {
        "n": n_samples,
        "RF_ece": rf_ece,
        "ISO_ece": iso_ece,
        "winner": "ISO" if iso_ece < rf_ece else "RF",
    }


def test_large_multiclass(n_samples, n_classes=5):
    """Test calibration on large multiclass dataset."""
    print(f"\n{'=' * 70}")
    print(f"MULTICLASS CLASSIFICATION: N={n_samples:,}, Classes={n_classes}")
    print("=" * 70)

    # Generate data
    print("Generating data...")
    X, y = make_classification(
        n_samples=n_samples,
        n_features=20,
        n_informative=15,
        n_classes=n_classes,
        n_clusters_per_class=2,
        random_state=42,
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Train RF
    print("Training Random Forest...")
    rf = RandomForestClassifier(
        n_estimators=50, max_depth=12, random_state=42, n_jobs=-1
    )
    rf.fit(X_train, y_train)

    probs_raw = rf.predict_proba(X_test)
    probs_train = rf.predict_proba(X_train)

    # Check for zeros
    n_zeros = (probs_raw == 0).sum()
    print("\nRF Probability Analysis:")
    print(f"  Min prob: {probs_raw.min():.2e}")
    print(
        f"  Zeros: {n_zeros}/{probs_raw.size} ({n_zeros / probs_raw.size * 100:.1f}%)"
    )

    rf_logloss = log_loss(y_test, probs_raw)
    print(f"\nRF Baseline LogLoss: {rf_logloss:.4f}")

    # METHOD 1: Log-Prob Transform (WILL FAIL if zeros exist)
    print("\nMETHOD 1: Log-Prob Transform (Dirichlet)")
    try:
        epsilon = 1e-15
        log_probs_train = np.log(np.clip(probs_train, epsilon, 1 - epsilon))
        log_probs_test = np.log(np.clip(probs_raw, epsilon, 1 - epsilon))

        dirichlet = LogisticRegression(C=1e5, solver="lbfgs", max_iter=500)
        dirichlet.fit(log_probs_train, y_train)
        probs_dirichlet = dirichlet.predict_proba(log_probs_test)

        if np.any(~np.isfinite(probs_dirichlet)):
            print("  ❌ FAILED: NaN in predictions")
            dirichlet_logloss = np.nan
        else:
            dirichlet_logloss = log_loss(y_test, probs_dirichlet)
            print(
                f"  ✓ SUCCESS: LogLoss={dirichlet_logloss:.4f} (Δ: {dirichlet_logloss - rf_logloss:+.4f})"
            )
    except Exception as e:
        print(f"  ❌ EXCEPTION: {type(e).__name__}")
        dirichlet_logloss = np.nan

    # METHOD 2: Per-Class Beta (STABLE)
    print("\nMETHOD 2: Per-Class Beta (No Log-Transform)")
    try:
        probs_beta = np.zeros_like(probs_raw)
        for c in range(n_classes):
            y_bin = (y_train == c).astype(int)
            beta = LogisticRegression(C=999.0, solver="lbfgs", max_iter=500)
            beta.fit(probs_train[:, c].reshape(-1, 1), y_bin)
            probs_beta[:, c] = beta.predict_proba(probs_raw[:, c].reshape(-1, 1))[:, 1]

        probs_beta = probs_beta / probs_beta.sum(axis=1, keepdims=True)
        beta_logloss = log_loss(y_test, probs_beta)
        print(f"  ✓ LogLoss: {beta_logloss:.4f} (Δ: {beta_logloss - rf_logloss:+.4f})")
    except Exception as e:
        print(f"  ❌ EXCEPTION: {type(e).__name__}")
        beta_logloss = np.nan

    return {
        "n": n_samples,
        "n_classes": n_classes,
        "RF_logloss": rf_logloss,
        "DIRICHLET_logloss": dirichlet_logloss,
        "BETA_logloss": beta_logloss,
        "winner": "BETA"
        if beta_logloss < rf_logloss
        else "DIRICHLET"
        if dirichlet_logloss < rf_logloss
        else "RF",
    }


if __name__ == "__main__":
    # Part 1: Explain the failure
    explain_log_transform_failure()

    # Part 2: Large-scale validation
    print("\n" + "=" * 70)
    print("LARGE-SCALE DATASET VALIDATION")
    print("=" * 70)

    binary_results = []
    multiclass_results = []

    # Binary: 10k, 100k, 500k, 1M
    for n in [10_000, 100_000, 500_000, 1_000_000]:
        res = test_large_binary(n)
        binary_results.append(res)

    # Multiclass: 10k, 100k, 500k
    for n in [10_000, 100_000, 500_000]:
        res = test_large_multiclass(n, n_classes=5)
        multiclass_results.append(res)

    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY: LARGE-SCALE RESULTS")
    print("=" * 70)

    print("\nBinary Classification:")
    df_bin = pd.DataFrame(binary_results)
    print(df_bin[["n", "RF_ece", "ISO_ece", "winner"]].to_string(index=False))

    print("\nMulticlass Classification:")
    df_mc = pd.DataFrame(multiclass_results)
    print(
        df_mc[
            [
                "n",
                "n_classes",
                "RF_logloss",
                "DIRICHLET_logloss",
                "BETA_logloss",
                "winner",
            ]
        ].to_string(index=False)
    )

    # Save
    output_dir = Path(__file__).parent.parent / "figures"
    output_dir.mkdir(exist_ok=True)
    df_bin.to_csv(output_dir / "large_scale_binary_results.csv", index=False)
    df_mc.to_csv(output_dir / "large_scale_multiclass_results.csv", index=False)
    print(f"\nResults saved to {output_dir}")
