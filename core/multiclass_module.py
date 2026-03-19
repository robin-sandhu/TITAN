#!/usr/bin/env python3
"""
Multiclass Classification Module for TITAN
-------------------------------------------
Provides comprehensive multiclass classification support including:
- Model training with cross-validation
- Extensive performance metrics (Brier, Kappa, MCC)
- Calibration analysis (ECE, Reliability Diagrams)
- Feature importance and interpretability (SHAP, Permutation)

References:
    [1] Brier GW. Verification of forecasts expressed in terms of probability. Mon Weather Rev 1950.
    [2] Guo C, et al. On calibration of modern neural networks. ICML 2017.
    [3] Hand DJ, Till RJ. A simple generalisation of the area under the ROC curve for multiple class classification problems. Mach Learn 2001.
    [4] Mehrabi N, Morstatter F, Saxena N, Lerman K, Galstyan A. A Survey on Bias and Fairness in Machine Learning. ACM Comput Surv 2021;54(6):1-35.
"""

import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# Suppress warnings during import
warnings.filterwarnings("ignore", category=FutureWarning)

import joblib

# sklearn imports
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
    roc_auc_score,
    top_k_accuracy_score,
)
from sklearn.model_selection import (
    RepeatedStratifiedKFold,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

# TITAN Imports
try:
    from .calibration_module import TitanCalibratedClassifier
except ImportError:
    TitanCalibratedClassifier = None  # Fallback logic handled in code

try:
    from titan_imputation import TitanImputerFactory
except ImportError:
    TitanImputerFactory = None

# Optional imports
try:
    import matplotlib.pyplot as plt
    import seaborn as sns

    PLOTTING_AVAILABLE = True
except ImportError:
    PLOTTING_AVAILABLE = False

try:
    import shap

    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False


# Constants
RANDOM_STATE = 42
MIN_SAMPLES_PER_CLASS = 10
CV_FOLDS = 5
REPEATED_CV_REPEATS = 3


# Utility Functions


def _ensure_dense(X):
    """Convert sparse matrix to dense if needed."""
    if hasattr(X, "toarray"):
        return X.toarray()
    return X


def _get_class_distribution(y: np.ndarray) -> Dict[str, Any]:
    """Get class distribution statistics."""
    unique, counts = np.unique(y, return_counts=True)
    total = len(y)
    return {
        "n_classes": len(unique),
        "classes": unique.tolist(),
        "counts": counts.tolist(),
        "proportions": (counts / total).tolist(),
        "min_class_size": int(counts.min()),
        "max_class_size": int(counts.max()),
        "imbalance_ratio": float(counts.max() / counts.min())
        if counts.min() > 0
        else np.inf,
    }


def compute_multiclass_brier_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """
    Compute multiclass Brier score (mean squared error of probability estimates).

    For multiclass: Brier = (1/N) * sum_i sum_k (p_ik - y_ik)^2
    where p_ik is predicted probability for sample i, class k
    and y_ik is 1 if sample i belongs to class k, else 0.

    Reference:
    Brier GW. Verification of forecasts expressed in terms of probability.
    Monthly Weather Review 1950;78(1):1-3.
    """
    n_classes = y_prob.shape[1]
    y_onehot = np.zeros_like(y_prob)
    y_onehot[np.arange(len(y_true)), y_true] = 1
    return float(np.mean(np.sum((y_prob - y_onehot) ** 2, axis=1)))


def compute_expected_calibration_error(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> Dict[str, Any]:
    """
    Compute Expected Calibration Error (ECE) for multiclass.

    ECE measures the difference between predicted confidence and actual accuracy.
    For multiclass, we use the maximum predicted probability as confidence (top-label ECE).
    """
    # Get predicted class and confidence (max probability)
    # Get predicted class and confidence (max probability)
    y_pred = np.argmax(y_prob, axis=1)
    confidences = np.max(y_prob, axis=1)
    accuracies = (y_pred == y_true).astype(float)

    # Bin by confidence
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    bin_data = []

    for i in range(n_bins):
        bin_lower, bin_upper = bin_boundaries[i], bin_boundaries[i + 1]
        in_bin = (confidences > bin_lower) & (confidences <= bin_upper)
        prop_in_bin = in_bin.mean()

        if prop_in_bin > 0:
            avg_confidence = confidences[in_bin].mean()
            avg_accuracy = accuracies[in_bin].mean()
            ece += prop_in_bin * np.abs(avg_accuracy - avg_confidence)
            bin_data.append(
                {
                    "bin": i + 1,
                    "lower": float(bin_lower),
                    "upper": float(bin_upper),
                    "count": int(in_bin.sum()),
                    "avg_confidence": float(avg_confidence),
                    "avg_accuracy": float(avg_accuracy),
                    "gap": float(avg_accuracy - avg_confidence),
                }
            )

    return {
        "ece": float(ece),
        "n_bins": n_bins,
        "bin_data": bin_data,
    }


def bootstrap_multiclass_auc_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bootstrap: int = 1000,
    confidence_level: float = 0.95,
) -> Dict[str, float]:
    """
    Compute bootstrap confidence intervals for multiclass AUC (OvR).
    """
    rng = np.random.RandomState(RANDOM_STATE)
    n_samples = len(y_true)

    if n_samples < 30:
        return {"auc_mean": np.nan, "ci_low": np.nan, "ci_high": np.nan}

    aucs = []
    for _ in range(n_bootstrap):
        indices = rng.choice(n_samples, n_samples, replace=True)
        y_true_boot = y_true[indices]
        y_prob_boot = y_prob[indices]

        # Skip if any class is missing
        if len(np.unique(y_true_boot)) < len(np.unique(y_true)):
            continue

        try:
            auc = roc_auc_score(
                y_true_boot, y_prob_boot, multi_class="ovr", average="macro"
            )
            aucs.append(auc)
        except Exception:
            continue

    if len(aucs) < 100:
        return {"auc_mean": np.nan, "ci_low": np.nan, "ci_high": np.nan}

    alpha = (1 - confidence_level) / 2
    return {
        "auc_mean": float(np.mean(aucs)),
        "ci_low": float(np.percentile(aucs, alpha * 100)),
        "ci_high": float(np.percentile(aucs, (1 - alpha) * 100)),
        "n_successful_boots": len(aucs),
    }


def compute_ovr_epv(
    y: np.ndarray,
    n_features: int,
    min_epv: int = 10,
) -> Dict[str, Any]:
    """
    Compute One-vs-Rest Events Per Variable (EPV) for each class.

    EPV is a rule of thumb for minimum sample size in prediction models.
    For multiclass OvR, we compute EPV for each class vs rest.
    """
    unique, counts = np.unique(y, return_counts=True)

    epv_results = []
    warnings = []

    for cls, count in zip(unique, counts):
        # For OvR, "events" is the count of this class
        epv = count / n_features if n_features > 0 else 0
        sufficient = epv >= min_epv

        epv_results.append(
            {
                "class": int(cls),
                "n_events": int(count),
                "n_features": n_features,
                "epv": float(epv),
                "sufficient": sufficient,
            }
        )

        if not sufficient:
            warnings.append(f"Class {cls}: EPV={epv:.1f} < {min_epv}")

    return {
        "per_class_epv": epv_results,
        "min_epv_threshold": min_epv,
        "all_sufficient": all(r["sufficient"] for r in epv_results),
        "warnings": warnings,
    }


def compute_multiclass_fairness(
    df: pd.DataFrame,
    target: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    test_indices: List[int],
    y_prob: Optional[np.ndarray] = None,
    protected_attributes: Optional[List[str]] = None,
    audit: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Compute comprehensive fairness metrics for multiclass classification.

    Metrics per group (matching binary TITAN.py fairness):
    - Accuracy and balanced accuracy
    - Demographic parity (prediction rate per class)
    - Equalized odds (per-class recall/TPR disparity)
    - Brier score per group (calibration quality)
    - Macro AUC per group (if probabilities available)
    - Per-class precision and recall
    - Confusion matrix

    - Confusion matrix

    Reference:
    Mehrabi N, Morstatter F, Saxena N, Lerman K, Galstyan A.
    A Survey on Bias and Fairness in Machine Learning.
    ACM Comput Surv 2021;54(6):1-35.
    """

    # Auto-detect protected attributes if not provided
    if protected_attributes is None:
        protected_patterns = [
            "sex",
            "gender",
            "race",
            "ethnicity",
            "age_group",
            "age_cat",
        ]
        protected_attributes = [
            c
            for c in df.columns
            if any(p in c.lower() for p in protected_patterns) and c != target
        ]

    if not protected_attributes:
        return {"message": "No protected attributes detected", "groups": []}

    df_test = df.iloc[test_indices].copy()
    df_test["_y_true"] = y_true
    df_test["_y_pred"] = y_pred

    # Get unique classes
    classes = np.unique(y_true)
    n_classes = len(classes)

    fairness_results = {"protected_attributes": protected_attributes, "groups": []}

    for attr in protected_attributes:
        if attr not in df_test.columns:
            continue

        groups = df_test[attr].dropna().unique()
        if len(groups) < 2 or len(groups) > 10:
            continue

        group_metrics = []
        for group_val in groups:
            mask = df_test[attr] == group_val
            n_group = int(mask.sum())
            if n_group < 20:
                continue

            y_t = df_test.loc[mask, "_y_true"].values
            y_p = df_test.loc[mask, "_y_pred"].values

            # Basic accuracy
            acc = float(accuracy_score(y_t, y_p))
            bal_acc = float(balanced_accuracy_score(y_t, y_p))

            # Per-class precision, recall, F1
            prec, rec, f1, support = precision_recall_fscore_support(
                y_t, y_p, labels=classes, zero_division=0
            )

            # Confusion matrix
            cm = confusion_matrix(y_t, y_p, labels=classes).tolist()

            # Demographic Parity: P(Ŷ=k) for each class k
            # (prediction rate per class)
            pred_counts = np.bincount(y_p.astype(int), minlength=n_classes)
            demographic_parity = (pred_counts / n_group).tolist()

            # Group metrics dict
            gm = {
                "group": str(group_val),
                "n_samples": n_group,
                "accuracy": acc,
                "balanced_accuracy": bal_acc,
                "demographic_parity": demographic_parity,
                "per_class_precision": prec.tolist(),
                "per_class_recall": rec.tolist(),  # TPR per class (equalized odds)
                "per_class_f1": f1.tolist(),
                "confusion_matrix": cm,
            }

            # Brier score per group (if probabilities available)
            if y_prob is not None:
                # Get probabilities for this group
                group_indices = np.where(mask.values)[0]
                p_g = y_prob[group_indices]

                # One-hot encode true labels
                y_onehot = np.zeros((len(y_t), n_classes))
                y_onehot[np.arange(len(y_t)), y_t.astype(int)] = 1

                # Multiclass Brier
                brier_group = float(np.mean(np.sum((p_g - y_onehot) ** 2, axis=1)))
                gm["brier_score"] = brier_group

                # Macro AUC for this group (if enough samples per class)
                try:
                    if len(np.unique(y_t)) > 1:
                        auc_group = float(
                            roc_auc_score(y_t, p_g, multi_class="ovr", average="macro")
                        )
                        gm["auc_macro"] = auc_group
                except Exception:
                    gm["auc_macro"] = np.nan

            group_metrics.append(gm)

        if len(group_metrics) >= 2:
            # Compute disparities
            accuracies = [g["accuracy"] for g in group_metrics]
            acc_disparity = max(accuracies) - min(accuracies)

            bal_accuracies = [g["balanced_accuracy"] for g in group_metrics]
            bal_acc_disparity = max(bal_accuracies) - min(bal_accuracies)

            # Equalized Odds: max disparity in per-class TPR (recall)
            # Compute for each class separately
            eod_per_class = []
            for cls_idx in range(n_classes):
                recalls = [g["per_class_recall"][cls_idx] for g in group_metrics]
                eod_per_class.append(max(recalls) - min(recalls))
            max_eod = float(max(eod_per_class))

            # Brier disparity (if available)
            brier_scores = [g.get("brier_score", np.nan) for g in group_metrics]
            brier_disparity = (
                float(max(brier_scores) - min(brier_scores))
                if not any(np.isnan(brier_scores))
                else np.nan
            )

            # AUC disparity
            aucs = [g.get("auc_macro", np.nan) for g in group_metrics]
            auc_disparity = (
                float(max(aucs) - min(aucs)) if not any(np.isnan(aucs)) else np.nan
            )

            fairness_results["groups"].append(
                {
                    "attribute": attr,
                    "group_metrics": group_metrics,
                    "accuracy_disparity": float(acc_disparity),
                    "balanced_accuracy_disparity": float(bal_acc_disparity),
                    "equalized_odds_disparity": max_eod,
                    "brier_disparity": brier_disparity,
                    "auc_disparity": auc_disparity,
                }
            )

    if audit and fairness_results["groups"]:
        audit.log(
            "MULTICLASS_FAIRNESS_COMPUTED",
            {
                "n_attributes": len(fairness_results["groups"]),
                "attributes": [g["attribute"] for g in fairness_results["groups"]],
            },
        )

    return fairness_results


def compute_multiclass_subgroup_metrics(
    df: pd.DataFrame,
    target: str,
    y_test: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    test_indices: List[int],
    tables_dir: Optional[Path] = None,
    audit: Optional[Any] = None,
    min_subgroup_n: int = 50,
) -> pd.DataFrame:
    """
    Compute multiclass metrics for clinically relevant subgroups.

    Automatically detects categorical columns suitable for stratification.
    Similar to binary compute_subgroup_aucs but for multiclass.

    Returns DataFrame with metrics per subgroup.
    """
    df_test = df.iloc[test_indices].copy()
    df_test["_y_true"] = y_test
    df_test["_y_pred"] = y_pred

    classes = np.unique(y_test)
    n_classes = len(classes)

    # Find suitable stratification columns
    strat_cols = []
    for col in df_test.columns:
        if col in ["_y_true", "_y_pred", target]:
            continue
        try:
            nunique = df_test[col].nunique(dropna=True)
            if 2 <= nunique <= 10:
                strat_cols.append(col)
        except Exception:
            continue

    subgroup_results = []

    for col in strat_cols[:15]:  # Limit to 15 columns
        try:
            for group_val in df_test[col].dropna().unique():
                mask = df_test[col] == group_val
                n_group = int(mask.sum())

                if n_group < min_subgroup_n:
                    continue

                y_t = df_test.loc[mask, "_y_true"].values
                y_p = df_test.loc[mask, "_y_pred"].values
                group_indices = np.where(mask.values)[0]
                p_g = y_prob[group_indices]

                # Metrics
                acc = float(accuracy_score(y_t, y_p))
                bal_acc = float(balanced_accuracy_score(y_t, y_p))

                # Macro F1
                try:
                    macro_f1 = float(
                        f1_score(y_t, y_p, average="macro", zero_division=0)
                    )
                except Exception:
                    macro_f1 = np.nan

                # Macro AUC
                try:
                    if len(np.unique(y_t)) > 1:
                        auc_macro = float(
                            roc_auc_score(y_t, p_g, multi_class="ovr", average="macro")
                        )
                    else:
                        auc_macro = np.nan
                except Exception:
                    auc_macro = np.nan

                subgroup_results.append(
                    {
                        "stratification_variable": col,
                        "subgroup_value": str(group_val),
                        "n": n_group,
                        "accuracy": acc,
                        "balanced_accuracy": bal_acc,
                        "macro_f1": macro_f1,
                        "auc_macro": auc_macro,
                    }
                )
        except Exception as e:
            if audit:
                audit.log("SUBGROUP_METRICS_FAILED", {"col": col, "error": str(e)})
            continue

    if not subgroup_results:
        if audit:
            audit.log("SUBGROUP_METRICS_SKIPPED", {"reason": "no_valid_subgroups"})
        return pd.DataFrame()

    df_subgroups = pd.DataFrame(subgroup_results)
    df_subgroups = df_subgroups.sort_values(
        ["stratification_variable", "accuracy"], ascending=[True, False]
    )

    if tables_dir:
        tables_dir = Path(tables_dir)
        tables_dir.mkdir(parents=True, exist_ok=True)
        df_subgroups.to_csv(tables_dir / "Multiclass_Subgroup_Metrics.csv", index=False)

    if audit:
        audit.log(
            "SUBGROUP_METRICS_COMPUTED",
            {
                "n_subgroups": len(df_subgroups),
                "n_variables": df_subgroups["stratification_variable"].nunique(),
            },
        )

    return df_subgroups


def save_reliability_diagram(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    output_path: Path,
    n_bins: int = 10,
) -> None:
    """
    Save reliability diagram (calibration plot for multiclass).
    """
    if not PLOTTING_AVAILABLE:
        return

    ece_result = compute_expected_calibration_error(y_true, y_prob, n_bins)
    bin_data = ece_result["bin_data"]

    if not bin_data:
        return

    fig, ax = plt.subplots(figsize=(8, 8))

    # Perfect calibration line
    ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration")

    # Actual calibration
    confidences = [b["avg_confidence"] for b in bin_data]
    accuracies = [b["avg_accuracy"] for b in bin_data]
    counts = [b["count"] for b in bin_data]

    # Bar chart showing gap
    ax.bar(
        confidences,
        accuracies,
        width=1.0 / n_bins * 0.8,
        alpha=0.7,
        color="#2E86AB",
        edgecolor="black",
        label=f"ECE = {ece_result['ece']:.3f}",
    )

    ax.set_xlabel("Mean Predicted Confidence")
    ax.set_ylabel("Fraction of Positives (Accuracy)")
    ax.set_title("Reliability Diagram (Multiclass)")
    ax.legend(loc="lower right")
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1])
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=250, bbox_inches="tight")
    plt.close(fig)


# Advanced ML Journal Metrics (JMLR, Nature Methods best practices)


def compute_learning_curve(
    X: np.ndarray,
    y: np.ndarray,
    model: Any,
    train_sizes: Optional[List[float]] = None,
    cv: int = 5,
    scoring: str = "accuracy",
) -> Dict[str, Any]:
    """
    Compute learning curve (performance vs training set size).

    Essential for understanding if more data would improve performance.
    """
    from sklearn.model_selection import learning_curve as sklearn_learning_curve

    if train_sizes is None:
        train_sizes = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

    train_sizes_abs, train_scores, test_scores = sklearn_learning_curve(
        model,
        X,
        y,
        train_sizes=train_sizes,
        cv=cv,
        scoring=scoring,
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )

    return {
        "train_sizes": train_sizes_abs.tolist(),
        "train_scores_mean": np.mean(train_scores, axis=1).tolist(),
        "train_scores_std": np.std(train_scores, axis=1).tolist(),
        "test_scores_mean": np.mean(test_scores, axis=1).tolist(),
        "test_scores_std": np.std(test_scores, axis=1).tolist(),
        "final_train_score": float(np.mean(train_scores[-1])),
        "final_test_score": float(np.mean(test_scores[-1])),
        "gap": float(np.mean(train_scores[-1]) - np.mean(test_scores[-1])),
    }


def compute_permutation_importance(
    model: Any,
    X: np.ndarray,
    y: np.ndarray,
    feature_names: List[str],
    n_repeats: int = 10,
    scoring: str = "accuracy",
) -> pd.DataFrame:
    """
    Compute permutation importance (model-agnostic feature importance).

    More reliable than Gini importance for correlated features.
    """
    from sklearn.inspection import permutation_importance

    result = permutation_importance(
        model,
        X,
        y,
        n_repeats=n_repeats,
        random_state=RANDOM_STATE,
        scoring=scoring,
        n_jobs=-1,
    )

    importance_df = pd.DataFrame(
        {
            "feature": feature_names,
            "importance_mean": result.importances_mean,
            "importance_std": result.importances_std,
        }
    ).sort_values("importance_mean", ascending=False)

    return importance_df


def compute_classwise_ece(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> Dict[str, Any]:
    """
    Compute Expected Calibration Error per class.

    Important for detecting if calibration is poor for specific classes.
    """
    n_classes = y_prob.shape[1]
    class_ece = {}

    for cls in range(n_classes):
        # Binary ECE for this class (OvR)
        y_binary = (y_true == cls).astype(int)
        prob_cls = y_prob[:, cls]

        bin_boundaries = np.linspace(0, 1, n_bins + 1)
        ece = 0.0

        for i in range(n_bins):
            in_bin = (prob_cls > bin_boundaries[i]) & (
                prob_cls <= bin_boundaries[i + 1]
            )
            prop_in_bin = in_bin.mean()

            if prop_in_bin > 0:
                avg_confidence = prob_cls[in_bin].mean()
                avg_accuracy = y_binary[in_bin].mean()
                ece += prop_in_bin * np.abs(avg_accuracy - avg_confidence)

        class_ece[f"class_{cls}"] = float(ece)

    return {
        "per_class_ece": class_ece,
        "mean_classwise_ece": float(np.mean(list(class_ece.values()))),
        "max_classwise_ece": float(np.max(list(class_ece.values()))),
    }


def compute_brier_decomposition(
    y_true: np.ndarray,
    y_prob: np.ndarray,
) -> Dict[str, float]:
    """
    Brier Score Decomposition into Reliability, Resolution, Uncertainty.

    - Reliability: measures calibration (lower is better)
    - Resolution: measures discrimination ability (higher is better)
    - Uncertainty: inherent uncertainty in data (constant for dataset)

    Brier = Reliability - Resolution + Uncertainty

    Reference:
    Murphy AH. A new vector partition of the probability score.
    J Appl Meteorol 1973;12(4):595-600.
    """
    n_samples = len(y_true)
    n_classes = y_prob.shape[1]

    # One-hot encode true labels
    y_onehot = np.zeros_like(y_prob)
    y_onehot[np.arange(n_samples), y_true] = 1

    # Overall Brier score
    brier = np.mean(np.sum((y_prob - y_onehot) ** 2, axis=1))

    # Class frequencies (base rates)
    class_freq = np.bincount(y_true, minlength=n_classes) / n_samples

    # Uncertainty: Brier score of base rate predictions
    uncertainty = np.sum(class_freq * (1 - class_freq))

    # For resolution and reliability, we need to bin predictions
    n_bins = 10
    reliability = 0.0
    resolution = 0.0

    for cls in range(n_classes):
        prob_cls = y_prob[:, cls]
        y_binary = (y_true == cls).astype(float)
        base_rate = class_freq[cls]

        bin_boundaries = np.linspace(0, 1, n_bins + 1)

        for i in range(n_bins):
            in_bin = (prob_cls > bin_boundaries[i]) & (
                prob_cls <= bin_boundaries[i + 1]
            )
            n_k = in_bin.sum()

            if n_k > 0:
                avg_prob = prob_cls[in_bin].mean()
                avg_outcome = y_binary[in_bin].mean()

                # Reliability: weighted squared difference between avg prob and avg outcome
                reliability += (n_k / n_samples) * (avg_prob - avg_outcome) ** 2

                # Resolution: weighted squared difference between avg outcome and base rate
                resolution += (n_k / n_samples) * (avg_outcome - base_rate) ** 2

    return {
        "brier_total": float(brier),
        "reliability": float(reliability),
        "resolution": float(resolution),
        "uncertainty": float(uncertainty),
        "calibration_index": float(1 - reliability) if reliability < 1 else 0.0,
    }


def mcnemar_test(
    y_true: np.ndarray,
    y_pred_1: np.ndarray,
    y_pred_2: np.ndarray,
) -> Dict[str, float]:
    """
    McNemars test for comparing two classifiers.

    Tests if the disagreement between two classifiers is symmetric.
    Recommended by JMLR for paired classifier comparison.
    """
    # Count disagreements
    correct_1 = y_pred_1 == y_true
    correct_2 = y_pred_2 == y_true

    # Contingency table
    b = np.sum(correct_1 & ~correct_2)  # Model 1 correct, Model 2 wrong
    c = np.sum(~correct_1 & correct_2)  # Model 1 wrong, Model 2 correct

    # McNemar statistic with continuity correction
    if b + c == 0:
        return {"statistic": 0.0, "p_value": 1.0, "significant": False}

    statistic = (abs(b - c) - 1) ** 2 / (b + c)

    from scipy import stats

    p_value = 1 - stats.chi2.cdf(statistic, df=1)

    return {
        "statistic": float(statistic),
        "p_value": float(p_value),
        "b": int(b),
        "c": int(c),
        "significant": p_value < 0.05,
    }


def friedman_test(
    performance_matrix: np.ndarray,
) -> Dict[str, Any]:
    """
    Friedman test for comparing multiple classifiers over multiple datasets.

    Input: matrix of shape (n_datasets, n_classifiers)

    Recommended by JMLR (Demsar 2006) for multi-classifier comparison.
    """
    from scipy import stats

    n_datasets, n_classifiers = performance_matrix.shape

    # Rank classifiers for each dataset
    ranks = np.zeros_like(performance_matrix)
    for i in range(n_datasets):
        ranks[i] = stats.rankdata(-performance_matrix[i])  # Negative for descending

    avg_ranks = ranks.mean(axis=0)

    # Friedman statistic
    statistic, p_value = stats.friedmanchisquare(
        *[performance_matrix[:, j] for j in range(n_classifiers)]
    )

    return {
        "statistic": float(statistic),
        "p_value": float(p_value),
        "average_ranks": avg_ranks.tolist(),
        "significant": p_value < 0.05,
    }


def compute_prediction_confidence(
    y_prob: np.ndarray,
) -> Dict[str, Any]:
    """
    Compute prediction confidence statistics.

    Useful for understanding model certainty distribution.
    """
    max_probs = np.max(y_prob, axis=1)

    return {
        "mean_confidence": float(np.mean(max_probs)),
        "std_confidence": float(np.std(max_probs)),
        "median_confidence": float(np.median(max_probs)),
        "min_confidence": float(np.min(max_probs)),
        "max_confidence": float(np.max(max_probs)),
        "low_confidence_pct": float((max_probs < 0.5).mean() * 100),
        "high_confidence_pct": float((max_probs > 0.9).mean() * 100),
        "percentile_25": float(np.percentile(max_probs, 25)),
        "percentile_75": float(np.percentile(max_probs, 75)),
    }


def compute_model_complexity_metrics(
    model: Any,
    n_features: int,
    n_samples: int,
) -> Dict[str, Any]:
    """
    Compute model complexity metrics for interpretability assessment.
    """
    metrics = {
        "n_features": n_features,
        "n_samples": n_samples,
        "samples_per_feature": n_samples / n_features if n_features > 0 else 0,
    }

    # RandomForest specific
    if hasattr(model, "n_estimators"):
        metrics["n_estimators"] = model.n_estimators
    if hasattr(model, "estimators_"):
        trees = model.estimators_
        depths = [t.get_depth() for t in trees]
        n_leaves = [t.get_n_leaves() for t in trees]
        metrics["avg_tree_depth"] = float(np.mean(depths))
        metrics["max_tree_depth"] = int(np.max(depths))
        metrics["avg_n_leaves"] = float(np.mean(n_leaves))
        metrics["total_leaves"] = int(np.sum(n_leaves))

    return metrics


def save_learning_curve_plot(
    learning_curve_data: Dict[str, Any],
    output_path: Path,
) -> None:
    """Save learning curve plot."""
    if not PLOTTING_AVAILABLE:
        return

    train_sizes = learning_curve_data["train_sizes"]
    train_mean = learning_curve_data["train_scores_mean"]
    train_std = learning_curve_data["train_scores_std"]
    test_mean = learning_curve_data["test_scores_mean"]
    test_std = learning_curve_data["test_scores_std"]

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.fill_between(
        train_sizes,
        np.array(train_mean) - np.array(train_std),
        np.array(train_mean) + np.array(train_std),
        alpha=0.2,
        color="blue",
    )
    ax.fill_between(
        train_sizes,
        np.array(test_mean) - np.array(test_std),
        np.array(test_mean) + np.array(test_std),
        alpha=0.2,
        color="orange",
    )

    ax.plot(train_sizes, train_mean, "o-", color="blue", label="Training score")
    ax.plot(
        train_sizes, test_mean, "o-", color="orange", label="Cross-validation score"
    )

    ax.set_xlabel("Training Set Size")
    ax.set_ylabel("Score")
    ax.set_title("Learning Curve")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=250, bbox_inches="tight")
    plt.close(fig)


def save_permutation_importance_plot(
    importance_df: pd.DataFrame,
    output_path: Path,
    top_n: int = 25,
) -> None:
    """Save permutation importance plot with error bars."""
    if not PLOTTING_AVAILABLE or importance_df is None:
        return

    df_top = importance_df.head(top_n)

    fig, ax = plt.subplots(figsize=(10, 8))

    y_pos = range(len(df_top))
    ax.barh(
        y_pos,
        df_top["importance_mean"].values,
        xerr=df_top["importance_std"].values,
        color="#2E86AB",
        capsize=3,
    )
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df_top["feature"].values, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Permutation Importance (Accuracy Decrease)")
    ax.set_title(f"Top {top_n} Features by Permutation Importance")

    fig.tight_layout()
    fig.savefig(output_path, dpi=250, bbox_inches="tight")
    plt.close(fig)


def save_confidence_histogram(
    y_prob: np.ndarray,
    output_path: Path,
) -> None:
    """Save prediction confidence distribution histogram."""
    if not PLOTTING_AVAILABLE:
        return

    max_probs = np.max(y_prob, axis=1)

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.hist(max_probs, bins=50, color="#2E86AB", edgecolor="black", alpha=0.7)
    ax.axvline(x=0.5, color="red", linestyle="--", label="50% threshold")
    ax.axvline(
        x=np.mean(max_probs),
        color="green",
        linestyle="--",
        label=f"Mean = {np.mean(max_probs):.3f}",
    )

    ax.set_xlabel("Max Predicted Probability (Confidence)")
    ax.set_ylabel("Frequency")
    ax.set_title("Prediction Confidence Distribution")
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=250, bbox_inches="tight")
    plt.close(fig)


# Preprocessing


def build_multiclass_preprocessor(
    df: pd.DataFrame,
    target: str,
    aux_cols: Optional[List[str]] = None,
) -> Tuple[ColumnTransformer, List[str]]:
    """
    Build preprocessing pipeline for multiclass classification.

    Returns:
        Tuple of (preprocessor, feature_names)
    """
    aux_cols = aux_cols or []
    feature_cols = [c for c in df.columns if c != target and c not in aux_cols]

    numeric_cols = df[feature_cols].select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = (
        df[feature_cols].select_dtypes(exclude=[np.number]).columns.tolist()
    )

    transformers = []

    if numeric_cols:
        # Use Factory if available
        if TitanImputerFactory:
            imp_name, imp_est = TitanImputerFactory.create_numeric_imputer(len(df))
            num_steps = [
                (imp_name, imp_est),
                ("scaler", StandardScaler()),
            ]
        else:
            num_steps = [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]

        numeric_pipeline = Pipeline(num_steps)
        transformers.append(("num", numeric_pipeline, numeric_cols))

    if categorical_cols:
        # Use Factory if available
        if TitanImputerFactory:
            cat_imp_name, cat_imp_est = TitanImputerFactory.create_categorical_imputer(
                "most_frequent"
            )
            cat_steps = [
                (cat_imp_name, cat_imp_est),
                (
                    "encoder",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ),
            ]
        else:
            cat_steps = [
                ("imputer", SimpleImputer(strategy="most_frequent")),
                (
                    "encoder",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ),
            ]

        categorical_pipeline = Pipeline(cat_steps)
        transformers.append(("cat", categorical_pipeline, categorical_cols))

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
    )

    return preprocessor, feature_cols


# Model Training


def train_multiclass_model(
    df: pd.DataFrame,
    target: str,
    aux_cols: Optional[List[str]] = None,
    audit: Optional[Any] = None,
    save_model_path: Optional[Path] = None,
    test_size: float = 0.2,
    calibrate: bool = True,
) -> Dict[str, Any]:
    """
    Train a multiclass classification model with comprehensive evaluation.

    Args:
        df: Input DataFrame
        target: Target column name
        aux_cols: Auxiliary columns to exclude
        audit: AuditLog instance
        save_model_path: Path to save model
        test_size: Test set proportion
        calibrate: Whether to calibrate probabilities

    Returns:
        Dictionary with model, metrics, and predictions
    """
    aux_cols = aux_cols or []

    # Encode target
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(df[target].values)
    classes = label_encoder.classes_
    n_classes = len(classes)

    # Get class distribution
    class_dist = _get_class_distribution(y)

    if audit:
        audit.log(
            "MULTICLASS_TARGET_ENCODED",
            {
                "n_classes": n_classes,
                "classes": classes.tolist(),
                "distribution": class_dist,
            },
        )

    # Check minimum samples per class
    if class_dist["min_class_size"] < MIN_SAMPLES_PER_CLASS:
        warning = f"Some classes have fewer than {MIN_SAMPLES_PER_CLASS} samples"
        if audit:
            audit.log("MULTICLASS_LOW_SAMPLE_WARNING", {"warning": warning})

    # Build preprocessor
    preprocessor, feature_cols = build_multiclass_preprocessor(df, target, aux_cols)

    # Prepare features
    X = df[feature_cols].copy()

    # Train/test split with stratification
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=RANDOM_STATE, stratify=y
    )

    # Fit preprocessor on training data
    X_train_t = preprocessor.fit_transform(X_train)
    X_test_t = preprocessor.transform(X_test)

    # Get feature names after transformation
    try:
        feature_names = list(preprocessor.get_feature_names_out())
    except Exception:
        feature_names = [f"feature_{i}" for i in range(X_train_t.shape[1])]

    # Train base model
    base_model = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        min_samples_split=5,
        min_samples_leaf=2,
        max_features="sqrt",
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    base_model.fit(X_train_t, y_train)

    # Calibrate if requested
    if calibrate and n_classes > 2:
        try:
            if TitanCalibratedClassifier is not None:
                calibrated_model = TitanCalibratedClassifier(base_estimator=base_model)
                calibrated_model.fit(X_train_t, y_train)
                model = calibrated_model
                if audit:
                    audit.log(
                        "MULTICLASS_SMART_CALIBRATION",
                        {"status": "TITAN Smart Calibration Used"},
                    )
            else:
                # Fallback to standard isotonic if module missing
                calibrated_model = CalibratedClassifierCV(
                    base_model,
                    method="isotonic",
                    cv="prefit",
                )
                calibrated_model.fit(X_train_t, y_train)
                model = calibrated_model
        except Exception as e:
            if audit:
                audit.log("MULTICLASS_CALIBRATION_FAILED", {"error": str(e)})
            model = base_model
    else:
        model = base_model

    # Predictions
    y_pred = model.predict(X_test_t)
    y_prob = model.predict_proba(X_test_t)

    # Compute comprehensive metrics
    metrics = compute_multiclass_metrics(y_test, y_pred, y_prob, classes, audit)

    # Bootstrap CI for AUC
    bootstrap_ci = bootstrap_multiclass_auc_ci(y_test, y_prob)
    metrics["auc_ci_low"] = bootstrap_ci.get("ci_low", np.nan)
    metrics["auc_ci_high"] = bootstrap_ci.get("ci_high", np.nan)
    metrics["auc_bootstrap_n"] = bootstrap_ci.get("n_successful_boots", 0)

    # OVR EPV Check
    epv_results = compute_ovr_epv(y_train, len(feature_names))
    if not epv_results["all_sufficient"]:
        for warning in epv_results["warnings"]:
            print(f"  ⚠️ EPV Warning: {warning}")
        if audit:
            audit.log("MULTICLASS_EPV_WARNING", epv_results)

    # Cross-validation scores
    cv_results = compute_cv_metrics(X_train_t, y_train, base_model, n_classes, audit)

    # Feature importance
    if hasattr(base_model, "feature_importances_"):
        importance_df = pd.DataFrame(
            {
                "feature": feature_names,
                "importance": base_model.feature_importances_,
            }
        ).sort_values("importance", ascending=False)
    else:
        importance_df = None

    # Advanced metrics
    # Class-wise ECE
    classwise_ece = compute_classwise_ece(y_test, y_prob)
    metrics["mean_classwise_ece"] = classwise_ece["mean_classwise_ece"]
    metrics["max_classwise_ece"] = classwise_ece["max_classwise_ece"]

    # Brier decomposition
    brier_decomp = compute_brier_decomposition(y_test, y_prob)
    metrics["brier_reliability"] = brier_decomp["reliability"]
    metrics["brier_resolution"] = brier_decomp["resolution"]
    metrics["brier_uncertainty"] = brier_decomp["uncertainty"]
    metrics["calibration_index"] = brier_decomp["calibration_index"]

    # Prediction confidence
    confidence_stats = compute_prediction_confidence(y_prob)
    metrics["mean_confidence"] = confidence_stats["mean_confidence"]
    metrics["low_confidence_pct"] = confidence_stats["low_confidence_pct"]

    # Model complexity
    model_complexity = compute_model_complexity_metrics(
        base_model, len(feature_names), len(y_train)
    )

    # Permutation importance (computed on test set for unbiased estimate)
    print("  → Computing permutation importance...")
    try:
        perm_importance = compute_permutation_importance(
            model, X_test_t, y_test, feature_names
        )
    except Exception:
        perm_importance = None

    result = {
        "model": model,
        "base": base_model,
        "preprocessor": preprocessor,
        "label_encoder": label_encoder,
        "feature_names": feature_names,
        "classes": classes.tolist(),
        "n_classes": n_classes,
        "class_distribution": class_dist,
        "y_train": y_train,
        "y_test": y_test,
        "y_pred": y_pred,
        "y_prob": y_prob,
        "X_train": X_train,
        "X_test": X_test,
        "X_train_t": X_train_t,
        "X_test_t": X_test_t,
        "test_indices": X_test.index.tolist(),
        "metrics": metrics,
        "cv_results": cv_results,
        "feature_importance": importance_df,
        "permutation_importance": perm_importance,
        "epv_results": epv_results,
        "bootstrap_ci": bootstrap_ci,
        "classwise_ece": classwise_ece,
        "brier_decomposition": brier_decomp,
        "confidence_stats": confidence_stats,
        "model_complexity": model_complexity,
    }

    # Save model if path provided
    if save_model_path:
        try:
            save_model_path = Path(save_model_path)
            # If path is a directory (or doesn't exist but has no extension), treat as dir
            if save_model_path.is_dir() or (
                not save_model_path.exists() and not save_model_path.suffix
            ):
                save_model_path.mkdir(parents=True, exist_ok=True)
                save_model_path = save_model_path / "multiclass_model.joblib"
            else:
                save_model_path.parent.mkdir(parents=True, exist_ok=True)

            joblib.dump(model, save_model_path)
            if audit:
                audit.log("MODEL_SAVED", {"path": str(save_model_path)})
        except Exception as e:
            if audit:
                audit.log(
                    "MODEL_SAVE_FAILED", {"path": str(save_model_path), "error": str(e)}
                )

    if audit:
        audit.log(
            "MULTICLASS_MODEL_TRAINED",
            {
                "n_classes": n_classes,
                "n_train": len(y_train),
                "n_test": len(y_test),
                "n_features": len(feature_names),
                "accuracy": metrics["accuracy"],
                "macro_f1": metrics["macro_f1"],
                "weighted_f1": metrics["weighted_f1"],
                "auc_ovr_macro": metrics.get("auc_ovr_macro", np.nan),
                "auc_ci": f"[{bootstrap_ci.get('ci_low', np.nan):.3f}, {bootstrap_ci.get('ci_high', np.nan):.3f}]",
                "ece": metrics.get("ece", np.nan),
                "brier": metrics.get("brier_multiclass", np.nan),
            },
        )

    return result


# Metrics Computation


def compute_multiclass_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    classes: np.ndarray,
    audit: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Compute comprehensive multiclass classification metrics.

    Metrics computed:
    - Accuracy (standard and balanced)
    - Precision, Recall, F1 (macro, micro, weighted)
    - Cohens Kappa
    - Matthews Correlation Coefficient (MCC)
    - Log Loss
    - ROC-AUC (OvR and OvO)
    - Top-K Accuracy
    - Per-class metrics
    - Confusion matrix
    """
    n_classes = len(classes)
    metrics = {}

    # Basic accuracy metrics
    metrics["accuracy"] = float(accuracy_score(y_true, y_pred))
    metrics["balanced_accuracy"] = float(balanced_accuracy_score(y_true, y_pred))

    # Precision, Recall, F1 - multiple averaging strategies
    for avg in ["macro", "micro", "weighted"]:
        metrics[f"{avg}_precision"] = float(
            precision_score(y_true, y_pred, average=avg, zero_division=0)
        )
        metrics[f"{avg}_recall"] = float(
            recall_score(y_true, y_pred, average=avg, zero_division=0)
        )
        metrics[f"{avg}_f1"] = float(
            f1_score(y_true, y_pred, average=avg, zero_division=0)
        )

    # Cohen's Kappa (inter-rater agreement)
    metrics["cohen_kappa"] = float(cohen_kappa_score(y_true, y_pred))

    # Matthews Correlation Coefficient
    metrics["mcc"] = float(matthews_corrcoef(y_true, y_pred))

    # Log Loss (cross-entropy)
    try:
        metrics["log_loss"] = float(log_loss(y_true, y_prob))
    except Exception:
        metrics["log_loss"] = np.nan

    # Multiclass Brier Score
    try:
        metrics["brier_multiclass"] = compute_multiclass_brier_score(y_true, y_prob)
    except Exception:
        metrics["brier_multiclass"] = np.nan

    # Expected Calibration Error (ECE)
    try:
        ece_result = compute_expected_calibration_error(y_true, y_prob)
        metrics["ece"] = ece_result["ece"]
        metrics["calibration_bins"] = ece_result["bin_data"]
    except Exception:
        metrics["ece"] = np.nan
        metrics["calibration_bins"] = []

    # ROC-AUC scores
    try:
        # One-vs-Rest AUC
        metrics["auc_ovr_macro"] = float(
            roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro")
        )
        metrics["auc_ovr_weighted"] = float(
            roc_auc_score(y_true, y_prob, multi_class="ovr", average="weighted")
        )

        # One-vs-One AUC
        metrics["auc_ovo_macro"] = float(
            roc_auc_score(y_true, y_prob, multi_class="ovo", average="macro")
        )
        metrics["auc_ovo_weighted"] = float(
            roc_auc_score(y_true, y_prob, multi_class="ovo", average="weighted")
        )
    except Exception:
        metrics["auc_ovr_macro"] = np.nan
        metrics["auc_ovr_weighted"] = np.nan
        metrics["auc_ovo_macro"] = np.nan
        metrics["auc_ovo_weighted"] = np.nan

    # Top-K accuracy (if more than 2 classes)
    if n_classes > 2:
        for k in [2, 3, 5]:
            if k < n_classes:
                try:
                    metrics[f"top_{k}_accuracy"] = float(
                        top_k_accuracy_score(y_true, y_prob, k=k)
                    )
                except Exception:
                    metrics[f"top_{k}_accuracy"] = np.nan

    # Per-class metrics
    precision_per_class, recall_per_class, f1_per_class, support = (
        precision_recall_fscore_support(y_true, y_pred, zero_division=0)
    )

    per_class_metrics = []
    for i, cls in enumerate(classes):
        per_class_metrics.append(
            {
                "class": str(cls),
                "precision": float(precision_per_class[i]),
                "recall": float(recall_per_class[i]),
                "f1": float(f1_per_class[i]),
                "support": int(support[i]),
            }
        )
    metrics["per_class"] = per_class_metrics

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    metrics["confusion_matrix"] = cm.tolist()

    # Classification report (text)
    metrics["classification_report"] = classification_report(
        y_true, y_pred, target_names=[str(c) for c in classes], zero_division=0
    )

    if audit:
        audit.log(
            "MULTICLASS_METRICS_COMPUTED",
            {
                "accuracy": metrics["accuracy"],
                "balanced_accuracy": metrics["balanced_accuracy"],
                "macro_f1": metrics["macro_f1"],
                "weighted_f1": metrics["weighted_f1"],
                "cohen_kappa": metrics["cohen_kappa"],
                "mcc": metrics["mcc"],
                "auc_ovr_macro": metrics.get("auc_ovr_macro", np.nan),
            },
        )

    return metrics


def compute_cv_metrics(
    X: np.ndarray,
    y: np.ndarray,
    model: Any,
    n_classes: int,
    audit: Optional[Any] = None,
    cv_folds: int = CV_FOLDS,
    n_repeats: int = REPEATED_CV_REPEATS,
) -> Dict[str, Any]:
    """
    Compute cross-validation metrics for model robustness assessment.
    """
    results = {}

    # Standard CV
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE)

    # Accuracy
    acc_scores = cross_val_score(model, X, y, cv=cv, scoring="accuracy", n_jobs=-1)
    results["cv_accuracy_mean"] = float(np.mean(acc_scores))
    results["cv_accuracy_std"] = float(np.std(acc_scores))
    results["cv_accuracy_scores"] = acc_scores.tolist()

    # F1 macro
    f1_scores = cross_val_score(model, X, y, cv=cv, scoring="f1_macro", n_jobs=-1)
    results["cv_f1_macro_mean"] = float(np.mean(f1_scores))
    results["cv_f1_macro_std"] = float(np.std(f1_scores))

    # Repeated stratified CV for more robust estimates
    try:
        repeated_cv = RepeatedStratifiedKFold(
            n_splits=cv_folds, n_repeats=n_repeats, random_state=RANDOM_STATE
        )
        repeated_acc = cross_val_score(
            model, X, y, cv=repeated_cv, scoring="accuracy", n_jobs=-1
        )
        results["repeated_cv_accuracy_mean"] = float(np.mean(repeated_acc))
        results["repeated_cv_accuracy_std"] = float(np.std(repeated_acc))
        results["repeated_cv_accuracy_ci_low"] = float(np.percentile(repeated_acc, 2.5))
        results["repeated_cv_accuracy_ci_high"] = float(
            np.percentile(repeated_acc, 97.5)
        )
    except Exception as e:
        if audit:
            audit.log("REPEATED_CV_FAILED", {"error": str(e)})

    if audit:
        audit.log(
            "MULTICLASS_CV_COMPLETE",
            {
                "cv_folds": cv_folds,
                "cv_accuracy_mean": results["cv_accuracy_mean"],
                "cv_f1_macro_mean": results["cv_f1_macro_mean"],
            },
        )

    return results


# Visualization


def save_multiclass_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    classes: np.ndarray,
    output_path: Path,
    normalize: bool = True,
) -> None:
    """Save confusion matrix heatmap."""
    if not PLOTTING_AVAILABLE:
        return

    cm = confusion_matrix(y_true, y_pred)
    if normalize:
        cm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        cm,
        annot=True,
        fmt=".2f" if normalize else "d",
        cmap="Blues",
        xticklabels=classes,
        yticklabels=classes,
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix" + (" (Normalized)" if normalize else ""))
    fig.tight_layout()
    fig.savefig(output_path, dpi=250, bbox_inches="tight")
    plt.close(fig)


def save_multiclass_roc_curves(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    classes: np.ndarray,
    output_path: Path,
) -> None:
    """Save per-class ROC curves."""
    if not PLOTTING_AVAILABLE:
        return

    from sklearn.metrics import auc, roc_curve
    from sklearn.preprocessing import label_binarize

    n_classes = len(classes)
    y_bin = label_binarize(y_true, classes=range(n_classes))

    fig, ax = plt.subplots(figsize=(10, 8))

    colors = plt.cm.tab10(np.linspace(0, 1, n_classes))

    for i, (cls, color) in enumerate(zip(classes, colors)):
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_prob[:, i])
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=color, lw=2, label=f"{cls} (AUC = {roc_auc:.3f})")

    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Per-Class ROC Curves (One-vs-Rest)")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=250, bbox_inches="tight")
    plt.close(fig)


def save_multiclass_precision_recall_curves(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    classes: np.ndarray,
    output_path: Path,
) -> None:
    """Save per-class Precision-Recall curves."""
    if not PLOTTING_AVAILABLE:
        return

    from sklearn.metrics import average_precision_score, precision_recall_curve
    from sklearn.preprocessing import label_binarize

    n_classes = len(classes)
    y_bin = label_binarize(y_true, classes=range(n_classes))

    fig, ax = plt.subplots(figsize=(10, 8))
    colors = plt.cm.tab10(np.linspace(0, 1, n_classes))

    for i, (cls, color) in enumerate(zip(classes, colors)):
        precision, recall, _ = precision_recall_curve(y_bin[:, i], y_prob[:, i])
        ap = average_precision_score(y_bin[:, i], y_prob[:, i])
        ax.plot(recall, precision, color=color, lw=2, label=f"{cls} (AP = {ap:.3f})")

    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Per-Class Precision-Recall Curves")
    ax.legend(loc="lower left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=250, bbox_inches="tight")
    plt.close(fig)


def save_feature_importance_plot(
    importance_df: pd.DataFrame,
    output_path: Path,
    top_n: int = 25,
) -> None:
    """Save feature importance bar plot."""
    if not PLOTTING_AVAILABLE or importance_df is None:
        return

    df_top = importance_df.head(top_n)

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.barh(range(len(df_top)), df_top["importance"].values, color="#2E86AB")
    ax.set_yticks(range(len(df_top)))
    ax.set_yticklabels(df_top["feature"].values, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Feature Importance (Gini)")
    ax.set_title(f"Top {top_n} Feature Importances")
    fig.tight_layout()
    fig.savefig(output_path, dpi=250, bbox_inches="tight")
    plt.close(fig)


def compute_multiclass_shap(
    preprocessor: Any,
    model: Any,
    X_sample: pd.DataFrame,
    charts_dir: Path,
    audit: Optional[Any] = None,
    max_samples: int = 500,
) -> None:
    """Compute and save SHAP summary for multiclass model."""
    if not SHAP_AVAILABLE:
        if audit:
            audit.log("MULTICLASS_SHAP_SKIPPED", {"reason": "shap not installed"})
        return

    try:
        if len(X_sample) > max_samples:
            X_bg = X_sample.sample(n=max_samples, random_state=RANDOM_STATE)
        else:
            X_bg = X_sample.copy()

        X_bg_t = _ensure_dense(preprocessor.transform(X_bg))

        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_bg_t)

        try:
            feature_names = list(preprocessor.get_feature_names_out())
        except Exception:
            feature_names = [f"f{i}" for i in range(X_bg_t.shape[1])]

        # If multiclass, shap_values is a list (one per class)
        if isinstance(shap_values, list):
            # Average absolute SHAP values across classes
            mean_abs_shap = np.mean([np.abs(sv) for sv in shap_values], axis=0)
        else:
            mean_abs_shap = np.abs(shap_values)

        shap.summary_plot(
            shap_values if not isinstance(shap_values, list) else shap_values[0],
            features=X_bg_t,
            feature_names=feature_names,
            max_display=20,
            show=False,
        )
        plt.tight_layout()
        plt.savefig(
            charts_dir / "SHAP_Summary_Multiclass.png", dpi=250, bbox_inches="tight"
        )
        plt.close()

        if audit:
            audit.log("MULTICLASS_SHAP_COMPLETE", {"n_samples": len(X_bg)})

    except Exception as e:
        if audit:
            audit.log("MULTICLASS_SHAP_FAILED", {"error": str(e)})


# Export Functions


def export_multiclass_metrics(
    result: Dict[str, Any],
    tables_dir: Path,
    audit: Optional[Any] = None,
) -> None:
    """Export all multiclass metrics to CSV files."""
    metrics = result["metrics"]

    # Summary metrics
    summary_data = {
        "metric": [],
        "value": [],
    }
    for key, val in metrics.items():
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            summary_data["metric"].append(key)
            summary_data["value"].append(val)

    summary_df = pd.DataFrame(summary_data)
    summary_df.to_csv(tables_dir / "Multiclass_Metrics_Summary.csv", index=False)

    # Per-class metrics
    if "per_class" in metrics:
        per_class_df = pd.DataFrame(metrics["per_class"])
        per_class_df.to_csv(tables_dir / "Multiclass_PerClass_Metrics.csv", index=False)

    # Confusion matrix
    if "confusion_matrix" in metrics:
        cm_df = pd.DataFrame(
            metrics["confusion_matrix"],
            index=result.get("classes", []),
            columns=result.get("classes", []),
        )
        cm_df.to_csv(tables_dir / "Multiclass_Confusion_Matrix.csv")

    # Feature importance
    if result.get("feature_importance") is not None:
        result["feature_importance"].to_csv(
            tables_dir / "Multiclass_Feature_Importance.csv", index=False
        )

    # CV results
    if result.get("cv_results"):
        cv_df = pd.DataFrame([result["cv_results"]])
        cv_df.to_csv(tables_dir / "Multiclass_CV_Results.csv", index=False)

    # Classification report
    if "classification_report" in metrics:
        with open(tables_dir / "Multiclass_Classification_Report.txt", "w") as f:
            f.write(metrics["classification_report"])

    if audit:
        audit.log("MULTICLASS_METRICS_EXPORTED", {"path": str(tables_dir)})


# Main Entry Point


def run_multiclass_pipeline(
    df: pd.DataFrame,
    target: str,
    aux_cols: Optional[List[str]] = None,
    audit: Optional[Any] = None,
    charts_dir: Optional[Path] = None,
    tables_dir: Optional[Path] = None,
    save_model_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Complete multiclass classification pipeline.

    Args:
        df: Input DataFrame
        target: Target column name
        aux_cols: Auxiliary columns to exclude
        audit: AuditLog instance
        charts_dir: Directory for charts
        tables_dir: Directory for tables
        save_model_path: Path to save model

    Returns:
        Dictionary with all results
    """
    print("• Training multiclass classification model...")

    # Train model
    result = train_multiclass_model(
        df=df,
        target=target,
        aux_cols=aux_cols,
        audit=audit,
        save_model_path=save_model_path,
    )

    metrics = result["metrics"]
    bootstrap_ci = result.get("bootstrap_ci", {})

    # Enhanced console output
    print(f"  → Classes detected: {result['n_classes']}")
    print(f"  → Accuracy: {metrics['accuracy']:.3f}")
    print(f"  → Balanced Accuracy: {metrics['balanced_accuracy']:.3f}")
    print(f"  → Macro F1: {metrics['macro_f1']:.3f}")
    print(f"  → Weighted F1: {metrics['weighted_f1']:.3f}")
    print(f"  → Cohen's Kappa: {metrics['cohen_kappa']:.3f}")
    print(f"  → MCC: {metrics['mcc']:.3f}")

    if not np.isnan(metrics.get("auc_ovr_macro", np.nan)):
        ci_low = bootstrap_ci.get("ci_low", np.nan)
        ci_high = bootstrap_ci.get("ci_high", np.nan)
        if not np.isnan(ci_low):
            print(
                f"  → AUC (OvR macro): {metrics['auc_ovr_macro']:.3f} (95% CI: [{ci_low:.3f}, {ci_high:.3f}])"
            )
        else:
            print(f"  → AUC (OvR macro): {metrics['auc_ovr_macro']:.3f}")

    if not np.isnan(metrics.get("brier_multiclass", np.nan)):
        print(f"  → Brier Score: {metrics['brier_multiclass']:.3f}")

    if not np.isnan(metrics.get("ece", np.nan)):
        print(f"  → ECE: {metrics['ece']:.3f}")

    # Compute fairness metrics
    print("• Computing fairness metrics...")
    fairness_results = compute_multiclass_fairness(
        df=df,
        target=target,
        y_true=result["y_test"],
        y_pred=result["y_pred"],
        test_indices=result["test_indices"],
        y_prob=result["y_prob"],
        audit=audit,
    )
    result["fairness"] = fairness_results

    if fairness_results.get("groups"):
        for group in fairness_results["groups"]:
            eod = group.get("equalized_odds_disparity", 0)
            print(
                f"  → Fairness ({group['attribute']}): acc_disparity={group['accuracy_disparity']:.3f}, eod={eod:.3f}"
            )

    # Generate visualizations
    if charts_dir:
        print("• Generating multiclass visualizations...")
        charts_dir = Path(charts_dir)
        charts_dir.mkdir(parents=True, exist_ok=True)

        classes = np.array(result["classes"])

        # Confusion matrices
        save_multiclass_confusion_matrix(
            result["y_test"],
            result["y_pred"],
            classes,
            charts_dir / "Multiclass_Confusion_Matrix.png",
            normalize=True,
        )

        save_multiclass_confusion_matrix(
            result["y_test"],
            result["y_pred"],
            classes,
            charts_dir / "Multiclass_Confusion_Matrix_Counts.png",
            normalize=False,
        )

        # ROC curves
        save_multiclass_roc_curves(
            result["y_test"],
            result["y_prob"],
            classes,
            charts_dir / "Multiclass_ROC_Curves.png",
        )

        # Precision-Recall curves
        save_multiclass_precision_recall_curves(
            result["y_test"],
            result["y_prob"],
            classes,
            charts_dir / "Multiclass_PR_Curves.png",
        )

        # Reliability Diagram (Calibration)
        save_reliability_diagram(
            result["y_test"],
            result["y_prob"],
            charts_dir / "Multiclass_Reliability_Diagram.png",
        )

        # Feature importance
        if result.get("feature_importance") is not None:
            save_feature_importance_plot(
                result["feature_importance"],
                charts_dir / "Multiclass_Feature_Importance.png",
            )

        # SHAP
        feature_cols = [
            c for c in df.columns if c != target and c not in (aux_cols or [])
        ]
        compute_multiclass_shap(
            result["preprocessor"],
            result["base"],
            df[feature_cols],
            charts_dir,
            audit,
        )

        # Permutation importance plot
        if result.get("permutation_importance") is not None:
            save_permutation_importance_plot(
                result["permutation_importance"],
                charts_dir / "Multiclass_Permutation_Importance.png",
            )

        # Prediction confidence histogram
        save_confidence_histogram(
            result["y_prob"],
            charts_dir / "Multiclass_Confidence_Histogram.png",
        )

        # Learning curve (can be time-consuming)
        print("  → Computing learning curve...")
        try:
            from sklearn.base import clone

            learning_curve_data = compute_learning_curve(
                result["X_train_t"], result["y_train"], clone(result["base"])
            )
            result["learning_curve"] = learning_curve_data
            save_learning_curve_plot(
                learning_curve_data,
                charts_dir / "Multiclass_Learning_Curve.png",
            )
        except Exception as e:
            if audit:
                audit.log("LEARNING_CURVE_FAILED", {"error": str(e)})

    # Export metrics
    if tables_dir:
        print("• Exporting multiclass metrics...")
        tables_dir = Path(tables_dir)
        tables_dir.mkdir(parents=True, exist_ok=True)
        export_multiclass_metrics(result, tables_dir, audit)

        # Export additional tables
        # EPV Results
        if result.get("epv_results"):
            epv_df = pd.DataFrame(result["epv_results"]["per_class_epv"])
            epv_df.to_csv(tables_dir / "Multiclass_OVR_EPV.csv", index=False)

        # Bootstrap CI
        if result.get("bootstrap_ci"):
            ci_df = pd.DataFrame([result["bootstrap_ci"]])
            ci_df.to_csv(tables_dir / "Multiclass_Bootstrap_CI.csv", index=False)

        # Calibration bins (ECE)
        if metrics.get("calibration_bins"):
            cal_df = pd.DataFrame(metrics["calibration_bins"])
            cal_df.to_csv(tables_dir / "Multiclass_Calibration_Bins.csv", index=False)

        # Class-wise ECE
        if result.get("classwise_ece"):
            ece_data = [
                {"class": k, "ece": v}
                for k, v in result["classwise_ece"]["per_class_ece"].items()
            ]
            ece_df = pd.DataFrame(ece_data)
            ece_df.to_csv(tables_dir / "Multiclass_Classwise_ECE.csv", index=False)

        # Brier decomposition
        if result.get("brier_decomposition"):
            brier_df = pd.DataFrame([result["brier_decomposition"]])
            brier_df.to_csv(
                tables_dir / "Multiclass_Brier_Decomposition.csv", index=False
            )

        # Confidence statistics
        if result.get("confidence_stats"):
            conf_df = pd.DataFrame([result["confidence_stats"]])
            conf_df.to_csv(tables_dir / "Multiclass_Confidence_Stats.csv", index=False)

        # Model complexity
        if result.get("model_complexity"):
            complexity_df = pd.DataFrame([result["model_complexity"]])
            complexity_df.to_csv(
                tables_dir / "Multiclass_Model_Complexity.csv", index=False
            )

        # Permutation importance
        if result.get("permutation_importance") is not None:
            result["permutation_importance"].to_csv(
                tables_dir / "Multiclass_Permutation_Importance.csv", index=False
            )

        # Learning curve
        if result.get("learning_curve"):
            lc_df = pd.DataFrame(
                {
                    "train_size": result["learning_curve"]["train_sizes"],
                    "train_score_mean": result["learning_curve"]["train_scores_mean"],
                    "train_score_std": result["learning_curve"]["train_scores_std"],
                    "test_score_mean": result["learning_curve"]["test_scores_mean"],
                    "test_score_std": result["learning_curve"]["test_scores_std"],
                }
            )
            lc_df.to_csv(tables_dir / "Multiclass_Learning_Curve.csv", index=False)

        # Fairness results
        if fairness_results.get("groups"):
            fairness_data = []
            for group in fairness_results["groups"]:
                for gm in group["group_metrics"]:
                    fairness_data.append(
                        {
                            "attribute": group["attribute"],
                            "group": gm["group"],
                            "n_samples": gm["n_samples"],
                            "accuracy": gm["accuracy"],
                        }
                    )
            if fairness_data:
                fairness_df = pd.DataFrame(fairness_data)
                fairness_df.to_csv(
                    tables_dir / "Multiclass_Fairness_Metrics.csv", index=False
                )

    print("\n✓ Multiclass classification complete")

    return result
