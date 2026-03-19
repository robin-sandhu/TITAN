"""
Titan Smart Calibration Module
------------------------------
Implements adaptive calibration logic ("Smart Switch") using a tournament approach
to select the optimal calibration method based on internal cross-validation.
"""

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.calibration import _SigmoidCalibration
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.validation import check_is_fitted


def _logit(p):
    """Safe logit transform for calibration."""
    p = np.clip(p, 1e-15, 1 - 1e-15)
    return np.log(p / (1 - p))


class TitanCalibrator(BaseEstimator, ClassifierMixin):
    """
    TITAN Robust Calibration Module.

    Implements scientifically validated guidelines for calibration:
    1. Binary: ECE pre-check (skip if < 0.02), Isotonic (N>250), Platt (N>250k)
    2. Multiclass: Per-Class Beta (N>500), Safe Dirichlet (N>25k)
    3. Safety: Skips calibration for small N or when base model is already calibrated.
    """

    def __init__(self, method="auto", cv_select=3):
        self.method = method
        self.cv_select = cv_select
        self.best_calibrator_ = None
        self.mode = None
        self.classes_ = None
        self.best_name_ = None

    def fit(self, X_probs, y):
        n_samples = X_probs.shape[0]
        self.classes_ = np.unique(y)

        # Determine mode
        if X_probs.ndim == 1 or X_probs.shape[1] == 2:
            self.mode = "binary"
            probs = X_probs if X_probs.ndim == 1 else X_probs[:, 1]

            # --- BINARY GUIDELINES ---

            # 1. Skip if N is too small (RF/LR usually better raw)
            if n_samples < 250:
                self.best_name_ = "passthrough"
                return self

            # 2. Check ECE of raw model
            raw_ece = self._calculate_ece(y, probs)
            if raw_ece < 0.02:
                self.best_name_ = "passthrough"
                return self

            # 3. Define Candidates based on N
            candidates = {}
            # Isotonic is safe and effective for N >= 250
            candidates["isotonic"] = IsotonicRegression(out_of_bounds="clip")

            # Platt/Beta helpful for very large N (noisy data)
            if n_samples >= 5000:
                candidates["platt"] = _SigmoidCalibration()

        else:
            self.mode = "multiclass"

            # --- MULTICLASS GUIDELINES ---

            # 1. Skip if N is too small
            if n_samples < 500:
                self.best_name_ = "passthrough"
                return self

            # 2. Define Candidates
            candidates = {}

            # Per-Class Beta (Always stable, no log-transform)
            candidates["beta_perclass"] = _TitanPerClassBeta()

            # Matrix Scaling (Stable)
            candidates["matrix"] = LogisticRegression(
                C=1.0, solver="lbfgs", max_iter=1000, multi_class="multinomial"
            )

            # Dirichlet (Log-transform) - Only if safe (no zeros) and N is large
            if n_samples >= 25000 and not np.any(X_probs == 0):
                candidates["dirichlet"] = LogisticRegression(
                    C=1e5, solver="lbfgs", max_iter=1000, multi_class="multinomial"
                )

        # 4. Run Tournament
        self._run_tournament(candidates, X_probs, y)

        # 5. Fit Winner
        self._fit_winner(X_probs, y)

        return self

    def _run_tournament(self, candidates, X_probs, y):
        """Run internal CV to select best calibrator."""
        if not candidates:
            self.best_name_ = "passthrough"
            return

        best_score = float("inf")
        best_name = "passthrough"

        # Baseline score (raw probs)
        skf = StratifiedKFold(n_splits=self.cv_select, shuffle=True, random_state=42)

        # Evaluate Candidates
        for name, model in candidates.items():
            scores = []
            try:
                for train_idx, val_idx in skf.split(X_probs, y):
                    # Clone model
                    if name == "beta_perclass":
                        clf = _TitanPerClassBeta()
                    else:
                        clf = clone(model)

                    X_train, X_val = X_probs[train_idx], X_probs[val_idx]
                    y_train, y_val = y[train_idx], y[val_idx]

                    # Fit & Predict
                    self._fit_candidate(clf, name, X_train, y_train)
                    p_pred = self._predict_candidate(clf, name, X_val)

                    # Score
                    if self.mode == "binary":
                        # Handle binary prediction shape
                        p_metric = p_pred if p_pred.ndim == 1 else p_pred[:, 1]
                        score = brier_score_loss(y_val, p_metric)
                    else:
                        score = log_loss(y_val, p_pred)
                    scores.append(score)

                avg_score = np.mean(scores)
                if avg_score < best_score:
                    best_score = avg_score
                    best_name = name
            except Exception:
                continue

        self.best_name_ = best_name
        self.best_calibrator_ = candidates.get(best_name)

    def _fit_candidate(self, clf, name, X, y):
        """Helper to fit candidates with correct data transforms."""
        if self.mode == "binary":
            p = X if X.ndim == 1 else X[:, 1]
            if name == "isotonic":
                clf.fit(p, y)
            elif name == "platt":
                clf.fit(_logit(p), y)
        else:
            if name == "beta_perclass":
                clf.fit(X, y)
            elif name == "matrix":
                clf.fit(X, y)
            elif name == "dirichlet":
                clf.fit(np.log(np.clip(X, 1e-15, 1 - 1e-15)), y)

    def _predict_candidate(self, clf, name, X):
        """Helper to predict with correct data transforms."""
        if self.mode == "binary":
            p = X if X.ndim == 1 else X[:, 1]
            if name == "isotonic":
                return clf.predict(p)
            elif name == "platt":
                return clf.predict(_logit(p))
        else:
            if name == "beta_perclass":
                return clf.predict_proba(X)
            elif name == "matrix":
                return clf.predict_proba(X)
            elif name == "dirichlet":
                return clf.predict_proba(np.log(np.clip(X, 1e-15, 1 - 1e-15)))

    def _fit_winner(self, X_probs, y):
        """Fit the winning calibrator on full data."""
        if self.best_name_ == "passthrough":
            return
        self._fit_candidate(self.best_calibrator_, self.best_name_, X_probs, y)

    def predict_proba(self, X_probs):
        check_is_fitted(self, ["classes_", "mode", "best_name_"])

        if self.best_name_ == "passthrough":
            return X_probs

        probs = self._predict_candidate(self.best_calibrator_, self.best_name_, X_probs)

        if self.mode == "binary" and probs.ndim == 1:
            return np.vstack([1 - probs, probs]).T
        return probs

    def predict(self, X_probs):
        probs = self.predict_proba(X_probs)
        return self.classes_[np.argmax(probs, axis=1)]

    def _calculate_ece(self, y_true, y_prob, n_bins=10):
        """Quantile ECE calculation."""
        if len(y_prob) < n_bins:
            return 0.0
        quantiles = np.percentile(y_prob, np.linspace(0, 100, n_bins + 1))
        quantiles[0], quantiles[-1] = 0.0, 1.0
        ece = 0.0
        for i in range(n_bins):
            mask = (y_prob >= quantiles[i]) & (y_prob < quantiles[i + 1])
            if i == n_bins - 1:
                mask = (y_prob >= quantiles[i]) & (y_prob <= quantiles[i + 1])
            if np.any(mask):
                ece += np.abs(y_prob[mask].mean() - y_true[mask].mean()) * mask.mean()
        return ece


class _TitanPerClassBeta(BaseEstimator):
    """Internal helper for Per-Class Beta Calibration."""

    def __init__(self):
        self.calibrators = []

    def fit(self, X, y):
        self.calibrators = []
        n_classes = X.shape[1]
        for c in range(n_classes):
            clf = LogisticRegression(C=999.0, solver="lbfgs", max_iter=500)
            clf.fit(X[:, c].reshape(-1, 1), (y == c).astype(int))
            self.calibrators.append(clf)
        return self

    def predict_proba(self, X):
        preds = np.zeros_like(X)
        for c, clf in enumerate(self.calibrators):
            preds[:, c] = clf.predict_proba(X[:, c].reshape(-1, 1))[:, 1]
        # Normalize
        return preds / preds.sum(axis=1, keepdims=True)


class TitanCalibratedClassifier(BaseEstimator, ClassifierMixin):
    """
    Wrapper to make TitanCalibrator behave like CalibratedClassifierCV.
    Takes a fitted base_estimator, predicts probabilities, and fits calibration.
    """

    def __init__(self, base_estimator=None, cv=3):
        self.base_estimator = base_estimator
        self.calibrator = TitanCalibrator(cv_select=cv)
        self.classes_ = None

    def fit(self, X, y):
        if self.base_estimator is None:
            raise ValueError("base_estimator must be provided and fitted.")

        preds = self.base_estimator.predict_proba(X)
        self.calibrator.fit(preds, y)
        self.classes_ = self.calibrator.classes_
        return self

    def predict_proba(self, X):
        preds = self.base_estimator.predict_proba(X)
        return self.calibrator.predict_proba(preds)

    def predict(self, X):
        probs = self.predict_proba(X)
        return self.classes_[np.argmax(probs, axis=1)]
