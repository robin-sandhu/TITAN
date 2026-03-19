#!/usr/bin/env python3
"""
TITAN Calibration Method Competition Analysis
Compares ALL calibration methods (Isotonic, Platt, Beta, Dirichlet, Temperature)
on both BINARY and MULTICLASS datasets at varying sample sizes (N=100 to 50,000).
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split

# Add core path
sys.path.insert(0, str(Path(__file__).parent.parent / "core"))


def _logit(p):
    """Safe logit transform."""
    p = np.clip(p, 1e-15, 1 - 1e-15)
    return np.log(p / (1 - p))


def calculate_ece(y_true, y_prob, n_bins=10):
    """Expected Calibration Error."""
    if y_prob.ndim > 1:
        # For multiclass, use max prob
        y_prob = y_prob.max(axis=1)
        y_true = (y_true == y_prob.argmax()).astype(int)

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


def generate_binary_data(n=50000, seed=42):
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


def generate_multiclass_data(n=50000, n_classes=4, seed=42):
    """Generate multiclass clinical dataset."""
    rng = np.random.RandomState(seed)
    X = pd.DataFrame(
        {
            "age": rng.normal(55, 15, n).clip(18, 90),
            "bmi": rng.normal(27, 5, n).clip(15, 50),
            "bp_sys": rng.normal(130, 20, n).clip(80, 200),
            "cholesterol": rng.normal(200, 40, n).clip(100, 350),
            "hdl": rng.normal(50, 15, n).clip(20, 100),
            "glucose": rng.normal(100, 25, n).clip(60, 250),
            "creatinine": rng.normal(1.0, 0.3, n).clip(0.5, 3.0),
            "hemoglobin": rng.normal(14, 2, n).clip(8, 18),
        }
    )
    # Create class probabilities
    logits = np.zeros((n, n_classes))
    logits[:, 0] = -0.5 + 0.02 * (X["age"] - 55)  # Class 0: Baseline
    logits[:, 1] = -1.0 + 0.03 * (X["bmi"] - 27) + 0.3 * (X["glucose"] > 120)  # Class 1
    logits[:, 2] = (
        -1.5 + 0.02 * (X["bp_sys"] - 130) + 0.2 * (X["cholesterol"] > 240)
    )  # Class 2
    logits[:, 3] = -2.0 + 0.01 * (X["creatinine"] - 1.0) * 10  # Class 3: Rare

    exp_logits = np.exp(logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    y = pd.Series([rng.choice(n_classes, p=p) for p in probs], name="outcome")
    return X, y


def run_binary_experiment(X, y, n_samples, seed=42):
    """Run calibration competition for binary classification."""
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
    rf = RandomForestClassifier(
        n_estimators=100, max_depth=12, random_state=seed, n_jobs=-1
    )
    rf.fit(X_train, y_train)
    probs_raw = rf.predict_proba(X_test)[:, 1]
    probs_train = rf.predict_proba(X_train)[:, 1]

    results = {"n": n_samples}

    # --- Raw RF ---
    results["RF_auc"] = roc_auc_score(y_test, probs_raw)
    results["RF_brier"] = brier_score_loss(y_test, probs_raw)
    results["RF_ece"] = calculate_ece(y_test.values, probs_raw)

    # --- Isotonic ---
    try:
        iso = IsotonicRegression(out_of_bounds="clip")
        iso.fit(probs_train, y_train)
        probs_iso = iso.predict(probs_raw)
        results["ISO_brier"] = brier_score_loss(y_test, probs_iso)
        results["ISO_ece"] = calculate_ece(y_test.values, probs_iso)
    except Exception:
        results["ISO_brier"] = np.nan
        results["ISO_ece"] = np.nan

    # --- Platt Scaling (on logits) ---
    try:
        from sklearn.calibration import _SigmoidCalibration

        platt = _SigmoidCalibration()
        platt.fit(_logit(probs_train), y_train)
        probs_platt = platt.predict(_logit(probs_raw))
        results["PLATT_brier"] = brier_score_loss(y_test, probs_platt)
        results["PLATT_ece"] = calculate_ece(y_test.values, probs_platt)
    except Exception:
        results["PLATT_brier"] = np.nan
        results["PLATT_ece"] = np.nan

    # --- Beta Proxy (LR on logits) ---
    try:
        beta = LogisticRegression(C=999.0, solver="lbfgs", max_iter=1000)
        beta.fit(_logit(probs_train).reshape(-1, 1), y_train)
        probs_beta = beta.predict_proba(_logit(probs_raw).reshape(-1, 1))[:, 1]
        results["BETA_brier"] = brier_score_loss(y_test, probs_beta)
        results["BETA_ece"] = calculate_ece(y_test.values, probs_beta)
    except Exception:
        results["BETA_brier"] = np.nan
        results["BETA_ece"] = np.nan

    return results


def run_multiclass_experiment(X, y, n_samples, seed=42):
    """Run calibration competition for multiclass classification."""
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
    rf = RandomForestClassifier(
        n_estimators=100, max_depth=12, random_state=seed, n_jobs=-1
    )
    rf.fit(X_train, y_train)
    probs_raw = rf.predict_proba(X_test)
    probs_train = rf.predict_proba(X_train)

    results = {"n": n_samples}

    # --- Raw RF ---
    results["RF_logloss"] = log_loss(y_test, probs_raw)

    # --- Dirichlet (Matrix Scaling) ---
    try:
        epsilon = 1e-15
        log_probs_train = np.log(np.clip(probs_train, epsilon, 1 - epsilon))
        log_probs_test = np.log(np.clip(probs_raw, epsilon, 1 - epsilon))
        dirichlet = LogisticRegression(C=1e5, multi_class="multinomial", max_iter=1000)
        dirichlet.fit(log_probs_train, y_train)
        probs_dirichlet = dirichlet.predict_proba(log_probs_test)
        results["DIRICHLET_logloss"] = log_loss(y_test, probs_dirichlet)
    except Exception:
        results["DIRICHLET_logloss"] = np.nan

    # --- Temperature Scaling ---
    try:
        temp = LogisticRegression(C=0.1, multi_class="multinomial", max_iter=1000)
        temp.fit(log_probs_train, y_train)
        probs_temp = temp.predict_proba(log_probs_test)
        results["TEMP_logloss"] = log_loss(y_test, probs_temp)
    except Exception:
        results["TEMP_logloss"] = np.nan

    return results


def plot_binary_results(results_list, output_dir):
    """Plot binary calibration competition results."""
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)

    df = pd.DataFrame(results_list)
    ns = df["n"].values

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Brier Score
    ax = axes[0]
    ax.plot(ns, df["RF_brier"], "o-", lw=2, label="RF (Raw)", color="#7F8C8D")
    ax.plot(ns, df["ISO_brier"], "s-", lw=2, label="Isotonic", color="#E74C3C")
    ax.plot(ns, df["PLATT_brier"], "^-", lw=2, label="Platt", color="#3498DB")
    ax.plot(ns, df["BETA_brier"], "d-", lw=2, label="Beta Proxy", color="#27AE60")
    ax.set_xlabel("Sample Size (N)")
    ax.set_ylabel("Brier Score (lower = better)")
    ax.set_title("Binary: Brier Score by Method", fontweight="bold")
    ax.legend()
    ax.grid(alpha=0.3)
    ax.set_xscale("log")

    # ECE
    ax = axes[1]
    ax.plot(ns, df["RF_ece"], "o-", lw=2, label="RF (Raw)", color="#7F8C8D")
    ax.plot(ns, df["ISO_ece"], "s-", lw=2, label="Isotonic", color="#E74C3C")
    ax.plot(ns, df["PLATT_ece"], "^-", lw=2, label="Platt", color="#3498DB")
    ax.plot(ns, df["BETA_ece"], "d-", lw=2, label="Beta Proxy", color="#27AE60")
    ax.set_xlabel("Sample Size (N)")
    ax.set_ylabel("ECE (lower = better)")
    ax.set_title("Binary: ECE by Method", fontweight="bold")
    ax.legend()
    ax.grid(alpha=0.3)
    ax.set_xscale("log")

    plt.suptitle(
        "Binary Classification: Calibration Method Competition",
        fontsize=14,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(
        output_dir / "binary_calibration_competition.png", dpi=300, bbox_inches="tight"
    )
    plt.close()
    print("Saved: binary_calibration_competition.png")

    return df


def plot_multiclass_results(results_list, output_dir):
    """Plot multiclass calibration competition results."""
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)

    df = pd.DataFrame(results_list)
    ns = df["n"].values

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(ns, df["RF_logloss"], "o-", lw=2, label="RF (Raw)", color="#7F8C8D")
    ax.plot(ns, df["DIRICHLET_logloss"], "s-", lw=2, label="Dirichlet", color="#E74C3C")
    ax.plot(ns, df["TEMP_logloss"], "^-", lw=2, label="Temperature", color="#3498DB")

    ax.set_xlabel("Sample Size (N)")
    ax.set_ylabel("Log Loss (lower = better)")
    ax.set_title("Multiclass: Log Loss by Calibration Method", fontweight="bold")
    ax.legend()
    ax.grid(alpha=0.3)
    ax.set_xscale("log")

    plt.suptitle(
        "Multiclass Classification: Calibration Method Competition",
        fontsize=14,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(
        output_dir / "multiclass_calibration_competition.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()
    print("Saved: multiclass_calibration_competition.png")

    return df


if __name__ == "__main__":
    print("=" * 60)
    print("TITAN Calibration Method Competition Analysis")
    print("=" * 60)

    output_dir = Path(__file__).parent.parent / "figures"
    output_dir.mkdir(exist_ok=True)

    sample_sizes = [100, 250, 500, 1000, 2500, 5000, 10000, 25000, 50000]

    # === BINARY ===
    print("\n[1/2] BINARY CLASSIFICATION")
    print("-" * 40)
    print("Generating binary data (N=50,000)...")
    X_bin, y_bin = generate_binary_data(50000)
    print(f"Event rate: {y_bin.mean():.1%}")

    binary_results = []
    for n in sample_sizes:
        print(f"  N={n:,}...", end=" ")
        res = run_binary_experiment(X_bin, y_bin, n)
        binary_results.append(res)
        print(
            f"Brier(RF)={res['RF_brier']:.3f}, ECE(RF)={res['RF_ece']:.3f}, ECE(ISO)={res.get('ISO_ece', np.nan):.3f}"
        )

    binary_df = plot_binary_results(binary_results, output_dir)

    # === MULTICLASS ===
    print("\n[2/2] MULTICLASS CLASSIFICATION")
    print("-" * 40)
    print("Generating multiclass data (N=50,000, 4 classes)...")
    X_multi, y_multi = generate_multiclass_data(50000, n_classes=4)
    print(f"Class distribution: {y_multi.value_counts().to_dict()}")

    multiclass_results = []
    for n in sample_sizes:
        print(f"  N={n:,}...", end=" ")
        res = run_multiclass_experiment(X_multi, y_multi, n)
        multiclass_results.append(res)
        print(
            f"LogLoss(RF)={res['RF_logloss']:.3f}, LogLoss(DIRICHLET)={res.get('DIRICHLET_logloss', np.nan):.3f}"
        )

    multiclass_df = plot_multiclass_results(multiclass_results, output_dir)

    # === SUMMARY ===
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)

    print("\nBinary Results (last row = N=50k):")
    print(
        binary_df[["n", "RF_brier", "ISO_brier", "PLATT_brier", "BETA_brier"]]
        .tail(3)
        .to_string(index=False)
    )

    print("\nMulticlass Results (last row = N=50k):")
    print(
        multiclass_df[["n", "RF_logloss", "DIRICHLET_logloss", "TEMP_logloss"]]
        .tail(3)
        .to_string(index=False)
    )

    # Save CSVs
    binary_df.to_csv(output_dir / "binary_calibration_results.csv", index=False)
    multiclass_df.to_csv(output_dir / "multiclass_calibration_results.csv", index=False)
    print(f"\nSaved results to {output_dir}")
