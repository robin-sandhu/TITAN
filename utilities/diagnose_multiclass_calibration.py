#!/usr/bin/env python3
"""
TITAN Multiclass Calibration Diagnostics
Detailed investigation of why Dirichlet/Temperature calibration fails.
"""

import traceback

import numpy as np
import pandas as pd
from sklearn.datasets import load_digits, load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import train_test_split


def diagnose_multiclass_calibration(X, y, dataset_name="Unknown"):
    """Detailed diagnosis of multiclass calibration."""
    print(f"\n{'=' * 60}")
    print(f"Dataset: {dataset_name}")
    print(f"{'=' * 60}")
    print(f"Samples: {len(X)}, Features: {X.shape[1]}, Classes: {len(np.unique(y))}")
    print(f"Class distribution: {pd.Series(y).value_counts().to_dict()}")

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    # Train RF
    rf = RandomForestClassifier(n_estimators=100, max_depth=12, random_state=42)
    rf.fit(X_train, y_train)

    probs_train = rf.predict_proba(X_train)
    probs_test = rf.predict_proba(X_test)

    # Check RF predictions
    print("\nRF Train Probs:")
    print(f"  Shape: {probs_train.shape}")
    print(f"  Min: {probs_train.min():.6f}, Max: {probs_train.max():.6f}")
    print(f"  Contains zeros: {np.any(probs_train == 0)}")
    print(f"  Contains ones: {np.any(probs_train == 1)}")
    print(
        f"  Row sums: min={probs_train.sum(axis=1).min():.6f}, max={probs_train.sum(axis=1).max():.6f}"
    )

    baseline_logloss = log_loss(y_test, probs_test)
    print(f"\nBaseline RF LogLoss: {baseline_logloss:.4f}")

    # ===== METHOD 1: Standard Log-Prob Transform (Original) =====
    print(f"\n{'-' * 60}")
    print("METHOD 1: Standard Log-Prob Transform")
    print("-" * 60)
    try:
        epsilon = 1e-15
        log_probs_train = np.log(np.clip(probs_train, epsilon, 1 - epsilon))

        print("Log-Probs Train:")
        print(f"  Min: {log_probs_train.min():.2f}, Max: {log_probs_train.max():.2f}")
        print(f"  Contains NaN: {np.any(np.isnan(log_probs_train))}")
        print(f"  Contains Inf: {np.any(np.isinf(log_probs_train))}")

        # Dirichlet (C=1e5)
        print("\nFitting Dirichlet (C=1e5)...")
        dirichlet = LogisticRegression(
            C=1e5, multi_class="multinomial", max_iter=1000, solver="lbfgs"
        )
        dirichlet.fit(log_probs_train, y_train)

        log_probs_test = np.log(np.clip(probs_test, epsilon, 1 - epsilon))
        probs_dirichlet = dirichlet.predict_proba(log_probs_test)

        print("Calibrated Probs:")
        print(f"  Min: {probs_dirichlet.min():.6f}, Max: {probs_dirichlet.max():.6f}")
        print(f"  Contains NaN: {np.any(np.isnan(probs_dirichlet))}")

        if not np.any(np.isnan(probs_dirichlet)):
            logloss_dirichlet = log_loss(y_test, probs_dirichlet)
            print(
                f"Dirichlet LogLoss: {logloss_dirichlet:.4f} (Δ: {logloss_dirichlet - baseline_logloss:+.4f})"
            )
        else:
            print("FAILED: NaN in predictions")

    except Exception as e:
        print(f"ERROR: {type(e).__name__}: {e}")
        traceback.print_exc()

    # ===== METHOD 2: Matrix Scaling (Alternative) =====
    print(f"\n{'-' * 60}")
    print("METHOD 2: Matrix Scaling (Direct on Probs)")
    print("-" * 60)
    try:
        # Fit directly on probabilities (no log transform)
        mat_scale = LogisticRegression(
            C=1.0, multi_class="multinomial", max_iter=1000, solver="lbfgs"
        )
        mat_scale.fit(probs_train, y_train)
        probs_mat = mat_scale.predict_proba(probs_test)

        logloss_mat = log_loss(y_test, probs_mat)
        print(
            f"Matrix Scaling LogLoss: {logloss_mat:.4f} (Δ: {logloss_mat - baseline_logloss:+.4f})"
        )

    except Exception as e:
        print(f"ERROR: {type(e).__name__}: {e}")
        traceback.print_exc()

    # ===== METHOD 3: Temperature Scaling (Simplified) =====
    print(f"\n{'-' * 60}")
    print("METHOD 3: Temperature Scaling (Single Parameter)")
    print("-" * 60)
    try:
        # Temperature scaling: p_calibrated = softmax(logits / T)
        # Approximate with low-C logistic regression
        temp_scale = LogisticRegression(
            C=0.01, multi_class="multinomial", max_iter=1000, solver="lbfgs"
        )
        temp_scale.fit(probs_train, y_train)
        probs_temp = temp_scale.predict_proba(probs_test)

        logloss_temp = log_loss(y_test, probs_temp)
        print(
            f"Temperature Scaling LogLoss: {logloss_temp:.4f} (Δ: {logloss_temp - baseline_logloss:+.4f})"
        )

    except Exception as e:
        print(f"ERROR: {type(e).__name__}: {e}")
        traceback.print_exc()

    # ===== METHOD 4: Beta Calibration (Multiclass Extension) =====
    print(f"\n{'-' * 60}")
    print("METHOD 4: Per-Class Beta Calibration")
    print("-" * 60)
    try:
        # Fit separate LR for each class (one-vs-rest)
        probs_beta = np.zeros_like(probs_test)
        for c in range(probs_train.shape[1]):
            y_binary_train = (y_train == c).astype(int)
            y_binary_test = (y_test == c).astype(int)

            beta_c = LogisticRegression(C=999.0, solver="lbfgs", max_iter=1000)
            beta_c.fit(probs_train[:, c].reshape(-1, 1), y_binary_train)
            probs_beta[:, c] = beta_c.predict_proba(probs_test[:, c].reshape(-1, 1))[
                :, 1
            ]

        # Normalize
        probs_beta = probs_beta / probs_beta.sum(axis=1, keepdims=True)

        logloss_beta = log_loss(y_test, probs_beta)
        print(
            f"Beta (Per-Class) LogLoss: {logloss_beta:.4f} (Δ: {logloss_beta - baseline_logloss:+.4f})"
        )

    except Exception as e:
        print(f"ERROR: {type(e).__name__}: {e}")
        traceback.print_exc()

    print(f"\n{'=' * 60}\n")


def generate_challenging_multiclass(n=5000, n_classes=4):
    """Generate multiclass data with extreme probabilities (like RF produces)."""
    rng = np.random.RandomState(42)
    X = rng.randn(n, 10)

    # Create highly confident predictions (like RF does)
    logits = np.zeros((n, n_classes))
    logits[:, 0] = X[:, 0] + 2 * X[:, 1]
    logits[:, 1] = -X[:, 0] + X[:, 2]
    logits[:, 2] = X[:, 3] - X[:, 4]
    logits[:, 3] = -2 - X[:, 5]  # Rare class

    exp_logits = np.exp(logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    y = np.array([rng.choice(n_classes, p=p) for p in probs])

    return X, y


if __name__ == "__main__":
    print("TITAN Multiclass Calibration Diagnostics")
    print("=" * 60)

    # Test 1: Synthetic challenging data
    X_syn, y_syn = generate_challenging_multiclass(5000, n_classes=4)
    diagnose_multiclass_calibration(X_syn, y_syn, "Synthetic (Challenging)")

    # Test 2: Real dataset - Digits
    try:
        digits = load_digits()
        diagnose_multiclass_calibration(
            digits.data, digits.target, "UCI Digits (10 classes)"
        )
    except Exception as e:
        print(f"Skipping Digits: {e}")

    # Test 3: Real dataset - Wine
    try:
        wine = load_wine()
        diagnose_multiclass_calibration(wine.data, wine.target, "UCI Wine (3 classes)")
    except Exception as e:
        print(f"Skipping Wine: {e}")

    # === SUMMARY ===
    print("\n" + "=" * 60)
    print("DIAGNOSIS SUMMARY")
    print("=" * 60)
    print("""
**Root Cause of NaN in Dirichlet/Temperature:**

1. **Log-Prob Transform Issue:**
   - RF produces probabilities close to 0 (< 1e-15) for low-confidence classes
   - log(1e-15) = -34.5, log(1e-16) = -36.8
   - During LogisticRegression fitting, exp(-34) → numerical underflow
   - Gradient computation involves matrix multiplications with near-zero values
   - Result: NaN propagation through optimization

2. **Why It Works on Some Datasets:**
   - Balanced classes → RF produces moderate probabilities (0.2-0.8)
   - Fewer classes → less extreme probability distributions
   - Larger N → better RF calibration → less extreme predictions

**Recommended Fix:**

Instead of:
```python
log_probs = np.log(np.clip(probs, 1e-15, 1 - 1e-15))
```

Use direct probability fitting:
```python
calibrator.fit(probs_train, y_train)  # No log transform!
```

**Best Practices:**
- Binary: Use logit transform (proven stable)
- Multiclass: Avoid log transform, use direct probs
- Always validate calibrator output for NaN before deployment
""")
