#!/usr/bin/env python3
"""
TITAN Imputation Module
-----------------------
Provides robust imputation strategies with a focus on MICE (Multiple Imputation by Chained Equations)
with automatic fallback to SimpleImputation for scalability.

This module is designed to be shared between Binary and Multiclass pipelines.
"""

import warnings
from typing import Any, List, Tuple

from sklearn.compose import ColumnTransformer

# sklearn imports
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Handle Experimental Import for MICE
try:
    from sklearn.experimental import enable_iterative_imputer  # noqa
    from sklearn.impute import IterativeImputer

    MICE_AVAILABLE = True
except ImportError:
    MICE_AVAILABLE = False
    warnings.warn(
        "MICE (IterativeImputer) not available. Falling back to SimpleImputer."
    )

# Constants
MICE_MAX_ROWS = 20000  # Threshold: Use MICE if N <= 20k, else Simple (for speed)
RANDOM_STATE = 42


class TitanImputerFactory:
    """
    Factory for creating robust, scale-aware imputation pipelines.
    """

    @staticmethod
    def create_numeric_imputer(
        n_samples: int, audit_logger: Any = None
    ) -> Tuple[str, Any]:
        """
        Returns a (name, estimator) tuple for the numeric imputation step.
        """
        use_mice = MICE_AVAILABLE and (n_samples <= MICE_MAX_ROWS)

        if use_mice:
            imputer = IterativeImputer(
                max_iter=10, random_state=RANDOM_STATE, initial_strategy="median"
            )
            imputer_name = "IterativeImputer_MICE"
        else:
            imputer = SimpleImputer(strategy="median")
            imputer_name = "SimpleImputer_median"

        if audit_logger:
            audit_logger.log(
                "IMPUTATION_STRATEGY",
                {
                    "numeric_strategy": imputer_name,
                    "n_samples": n_samples,
                    "mice_available": MICE_AVAILABLE,
                    "mice_threshold": MICE_MAX_ROWS,
                },
            )

        return (imputer_name, imputer)

    @staticmethod
    def create_categorical_imputer(strategy: str = "most_frequent") -> Tuple[str, Any]:
        """
        Returns a (name, estimator) tuple for categorical imputation.
        """
        # MICE for categorical is complex/slow in sklearn (needs encoding logic).
        # We stick to SimpleImputer for categorical to avoid explosion of pipeline complexity.
        return ("imputer_cat", SimpleImputer(strategy=strategy))


def get_titan_preprocessor(
    df: Any, num_cols: List[str], cat_cols: List[str], audit_logger: Any = None
) -> ColumnTransformer:
    """
    Builds the full ColumnTransformer with smart imputation.
    """
    n_samples = len(df)

    # Numeric Pipeline
    num_steps: List[Tuple[str, Any]] = []
    num_steps.append(
        TitanImputerFactory.create_numeric_imputer(n_samples, audit_logger)
    )
    num_steps.append(("scaler", StandardScaler(with_mean=False)))
    numeric_transformer = Pipeline(steps=num_steps)

    # Categorical Pipeline
    cat_steps: List[Tuple[str, Any]] = []
    cat_steps.append(TitanImputerFactory.create_categorical_imputer("most_frequent"))
    # drop=None enables explicit One-Hot, which is safer for handling unknown categories
    # (they become all-zeros instead of being aliased to the dropped reference category)
    cat_steps.append(("onehot", OneHotEncoder(drop=None, handle_unknown="ignore")))
    categorical_transformer = Pipeline(steps=cat_steps)

    # Combine
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, num_cols),
            ("cat", categorical_transformer, cat_cols),
        ],
        remainder="drop",
        sparse_threshold=0.3,  # Optimize memory
    )

    return preprocessor
