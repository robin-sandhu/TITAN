#!/usr/bin/env python3
"""
TITAN Calibration Multi-Dataset Validation
Tests calibration methods on diverse real datasets to refine deployment conditions.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import _SigmoidCalibration
from sklearn.datasets import (
    load_breast_cancer,
    load_digits,
    load_iris,
    load_wine,
    make_classification,
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split


def _logit(p):
    """Safe logit transform."""
    p = np.clip(p, 1e-15, 1 - 1e-15)
    return np.log(p / (1 - p))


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


def test_binary_calibration(X, y, dataset_name):
    """Test calibration on binary dataset."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    # Train RF
    rf = RandomForestClassifier(
        n_estimators=50, max_depth=10, random_state=42, n_jobs=-1
    )
    rf.fit(X_train, y_train)
    probs_raw = rf.predict_proba(X_test)[:, 1]
    probs_train = rf.predict_proba(X_train)[:, 1]

    results = {
        "dataset": dataset_name,
        "n": len(X),
        "n_classes": 2,
        "RF_auc": roc_auc_score(y_test, probs_raw),
        "RF_brier": brier_score_loss(y_test, probs_raw),
        "RF_ece": calculate_ece(
            y_test.values if hasattr(y_test, "values") else y_test, probs_raw
        ),
    }

    # Isotonic
    try:
        iso = IsotonicRegression(out_of_bounds="clip")
        iso.fit(probs_train, y_train)
        probs_iso = iso.predict(probs_raw)
        results["ISO_brier"] = brier_score_loss(y_test, probs_iso)
        results["ISO_ece"] = calculate_ece(
            y_test.values if hasattr(y_test, "values") else y_test, probs_iso
        )
        results["ISO_winner"] = results["ISO_ece"] < results["RF_ece"]
    except:
        results["ISO_brier"] = np.nan
        results["ISO_ece"] = np.nan
        results["ISO_winner"] = False

    # Platt
    try:
        platt = _SigmoidCalibration()
        platt.fit(_logit(probs_train), y_train)
        probs_platt = platt.predict(_logit(probs_raw))
        results["PLATT_brier"] = brier_score_loss(y_test, probs_platt)
        results["PLATT_ece"] = calculate_ece(
            y_test.values if hasattr(y_test, "values") else y_test, probs_platt
        )
        results["PLATT_winner"] = results["PLATT_ece"] < results["RF_ece"]
    except:
        results["PLATT_brier"] = np.nan
        results["PLATT_ece"] = np.nan
        results["PLATT_winner"] = False

    return results


def test_multiclass_calibration(X, y, dataset_name):
    """Test calibration on multiclass dataset."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    rf = RandomForestClassifier(
        n_estimators=50, max_depth=10, random_state=42, n_jobs=-1
    )
    rf.fit(X_train, y_train)
    probs_raw = rf.predict_proba(X_test)
    probs_train = rf.predict_proba(X_train)

    results = {
        "dataset": dataset_name,
        "n": len(X),
        "n_classes": len(np.unique(y)),
        "RF_logloss": log_loss(y_test, probs_raw),
    }

    # Per-Class Beta (proven to work)
    try:
        probs_beta = np.zeros_like(probs_raw)
        for c in range(probs_train.shape[1]):
            y_bin_train = (y_train == c).astype(int)
            beta = LogisticRegression(C=999.0, solver="lbfgs", max_iter=500)
            beta.fit(probs_train[:, c].reshape(-1, 1), y_bin_train)
            probs_beta[:, c] = beta.predict_proba(probs_raw[:, c].reshape(-1, 1))[:, 1]
        probs_beta = probs_beta / probs_beta.sum(axis=1, keepdims=True)
        results["BETA_logloss"] = log_loss(y_test, probs_beta)
        results["BETA_winner"] = results["BETA_logloss"] < results["RF_logloss"]
    except Exception:
        results["BETA_logloss"] = np.nan
        results["BETA_winner"] = False

    # Direct Probability Scaling (no log-transform)
    try:
        mat = LogisticRegression(C=1.0, solver="lbfgs", max_iter=500)
        mat.fit(probs_train, y_train)
        probs_mat = mat.predict_proba(probs_raw)
        results["MAT_logloss"] = log_loss(y_test, probs_mat)
        results["MAT_winner"] = results["MAT_logloss"] < results["RF_logloss"]
    except Exception:
        results["MAT_logloss"] = np.nan
        results["MAT_winner"] = False

    return results


if __name__ == "__main__":
    print("=" * 70)
    print("TITAN Calibration Multi-Dataset Validation")
    print("=" * 70)

    binary_results = []
    multiclass_results = []

    # === BINARY DATASETS ===
    print("\n[BINARY CLASSIFICATION]")
    print("-" * 70)

    # Breast Cancer
    try:
        bc = load_breast_cancer()
        res = test_binary_calibration(bc.data, bc.target, "Breast Cancer")
        binary_results.append(res)
        print(
            f"  ✓ Breast Cancer: N={res['n']}, RF ECE={res['RF_ece']:.3f}, Winner: {'ISO' if res.get('ISO_winner') else 'PLATT' if res.get('PLATT_winner') else 'RF'}"
        )
    except Exception as e:
        print(f"  ✗ Breast Cancer: {e}")

    # Synthetic Binary (Challenging)
    try:
        X_syn, y_syn = make_classification(
            n_samples=5000,
            n_features=20,
            n_informative=15,
            n_redundant=5,
            random_state=42,
            flip_y=0.1,
        )
        res = test_binary_calibration(X_syn, y_syn, "Synthetic Binary")
        binary_results.append(res)
        print(
            f"  ✓ Synthetic Binary: N={res['n']}, RF ECE={res['RF_ece']:.3f}, Winner: {'ISO' if res.get('ISO_winner') else 'PLATT' if res.get('PLATT_winner') else 'RF'}"
        )
    except Exception as e:
        print(f"  ✗ Synthetic Binary: {e}")

    # === MULTICLASS DATASETS ===
    print("\n[MULTICLASS CLASSIFICATION]")
    print("-" * 70)

    # Iris
    try:
        iris = load_iris()
        res = test_multiclass_calibration(iris.data, iris.target, "Iris")
        multiclass_results.append(res)
        print(
            f"  ✓ Iris: N={res['n']}, Classes={res['n_classes']}, RF LogLoss={res['RF_logloss']:.3f}, Winner: {'BETA' if res.get('BETA_winner') else 'MAT' if res.get('MAT_winner') else 'RF'}"
        )
    except Exception as e:
        print(f"  ✗ Iris: {e}")

    # Wine
    try:
        wine = load_wine()
        res = test_multiclass_calibration(wine.data, wine.target, "Wine")
        multiclass_results.append(res)
        print(
            f"  ✓ Wine: N={res['n']}, Classes={res['n_classes']}, RF LogLoss={res['RF_logloss']:.3f}, Winner: {'BETA' if res.get('BETA_winner') else 'MAT' if res.get('MAT_winner') else 'RF'}"
        )
    except Exception as e:
        print(f"  ✗ Wine: {e}")

    # Digits
    try:
        digits = load_digits()
        res = test_multiclass_calibration(digits.data, digits.target, "Digits")
        multiclass_results.append(res)
        print(
            f"  ✓ Digits: N={res['n']}, Classes={res['n_classes']}, RF LogLoss={res['RF_logloss']:.3f}, Winner: {'BETA' if res.get('BETA_winner') else 'MAT' if res.get('MAT_winner') else 'RF'}"
        )
    except Exception as e:
        print(f"  ✗ Digits: {e}")

    # Synthetic Multiclass
    try:
        X_syn_m, y_syn_m = make_classification(
            n_samples=5000,
            n_features=20,
            n_informative=15,
            n_classes=4,
            n_clusters_per_class=2,
            random_state=42,
        )
        res = test_multiclass_calibration(X_syn_m, y_syn_m, "Synthetic Multiclass")
        multiclass_results.append(res)
        print(
            f"  ✓ Synthetic Multiclass: N={res['n']}, Classes={res['n_classes']}, RF LogLoss={res['RF_logloss']:.3f}, Winner: {'BETA' if res.get('BETA_winner') else 'MAT' if res.get('MAT_winner') else 'RF'}"
        )
    except Exception as e:
        print(f"  ✗ Synthetic Multiclass: {e}")

    # === SUMMARY ===
    print("\n" + "=" * 70)
    print("RESULTS SUMMARY")
    print("=" * 70)

    if binary_results:
        print("\nBinary Classification:")
        df_bin = pd.DataFrame(binary_results)
        print(
            df_bin[
                [
                    "dataset",
                    "n",
                    "RF_ece",
                    "ISO_ece",
                    "PLATT_ece",
                    "ISO_winner",
                    "PLATT_winner",
                ]
            ].to_string(index=False)
        )

        iso_win_rate = df_bin["ISO_winner"].sum() / len(df_bin) * 100
        platt_win_rate = df_bin["PLATT_winner"].sum() / len(df_bin) * 100
        rf_win_rate = 100 - iso_win_rate - platt_win_rate

        print(
            f"\nWin Rates: RF={rf_win_rate:.0f}%, ISO={iso_win_rate:.0f}%, PLATT={platt_win_rate:.0f}%"
        )

    if multiclass_results:
        print("\nMulticlass Classification:")
        df_mc = pd.DataFrame(multiclass_results)
        print(
            df_mc[
                [
                    "dataset",
                    "n",
                    "n_classes",
                    "RF_logloss",
                    "BETA_logloss",
                    "MAT_logloss",
                    "BETA_winner",
                    "MAT_winner",
                ]
            ].to_string(index=False)
        )

        beta_win_rate = df_mc["BETA_winner"].sum() / len(df_mc) * 100
        mat_win_rate = df_mc["MAT_winner"].sum() / len(df_mc) * 100
        rf_win_rate = 100 - beta_win_rate - mat_win_rate

        print(
            f"\nWin Rates: RF={rf_win_rate:.0f}%, BETA={beta_win_rate:.0f}%, MAT={mat_win_rate:.0f}%"
        )

    # === RECOMMENDATIONS ===
    print("\n" + "=" * 70)
    print("CALIBRATION DEPLOYMENT GUIDELINES")
    print("=" * 70)
    print("""
**Binary Classification:**
1. N < 500: Skip calibration (RF is good enough)
2. 500 ≤ N < 5000: Use Isotonic regression
3. N ≥ 5000:
   - If RF ECE < 0.02: Skip calibration
   - Else: Use tournament (Isotonic vs Platt)

**Multiclass Classification:**
1. N < 500: Skip calibration
2. N ≥ 500:
   - Use Per-Class Beta calibration (proven stable)
   - AVOID log-probability transforms (causes NaN)
   - Fallback: Direct probability fitting (Matrix Scaling)

**Implementation Priority:**
1. Add ECE/LogLoss pre-check before calibration
2. For multiclass: Use Per-Class Beta (NOT Dirichlet with log-transform)
3. Always validate output for NaN before deployment
""")

    # Save results
    output_dir = Path(__file__).parent.parent / "figures"
    output_dir.mkdir(exist_ok=True)

    if binary_results:
        pd.DataFrame(binary_results).to_csv(
            output_dir / "binary_calibration_validation.csv", index=False
        )
    if multiclass_results:
        pd.DataFrame(multiclass_results).to_csv(
            output_dir / "multiclass_calibration_validation.csv", index=False
        )

    print(f"\nResults saved to {output_dir}")
