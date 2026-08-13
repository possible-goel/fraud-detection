"""Preprocessing pipeline and class-imbalance handling.

Only Amount and Time need scaling — V1-V28 already come out of a PCA and are
on a comparable scale. Everything is wrapped in a ColumnTransformer so the
scaler can be fitted on the training split alone and reused at inference time.
"""

import logging

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler

from src.data.loader import AMOUNT_COL, PCA_FEATURES, TIME_COL

logger = logging.getLogger(__name__)

SCALE_COLS = [AMOUNT_COL, TIME_COL]
PASSTHROUGH_COLS = PCA_FEATURES

IMBALANCE_STRATEGIES = ("class_weight", "smote", "undersample")


def build_preprocessor() -> ColumnTransformer:
    """Scale Amount and Time, pass the PCA components through unchanged."""
    return ColumnTransformer(
        transformers=[
            ("scale", StandardScaler(), SCALE_COLS),
            ("passthrough", "passthrough", PASSTHROUGH_COLS),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def get_transformed_feature_names() -> list[str]:
    """Column order produced by build_preprocessor().

    The ColumnTransformer emits the scaled columns first, so this differs from
    the raw CSV order. Feature importance and SHAP plots must use this order or
    the labels end up attached to the wrong columns.
    """
    return list(SCALE_COLS) + list(PASSTHROUGH_COLS)


def apply_imbalance_strategy(
    X_train: np.ndarray | pd.DataFrame,
    y_train: np.ndarray | pd.Series,
    strategy: str = "class_weight",
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Resample the training set according to the chosen strategy.

    'class_weight' returns the data untouched — the classifier reweights the
    loss itself. 'smote' oversamples the frauds, 'undersample' drops legitimate
    transactions until frauds make up 10% of the set.
    """
    X_arr = X_train.values if isinstance(X_train, pd.DataFrame) else X_train
    y_arr = y_train.values if hasattr(y_train, "values") else y_train

    if strategy == "class_weight":
        logger.info("Imbalance strategy: class_weight (no resampling)")
        return X_arr, y_arr

    if strategy == "smote":
        logger.info("Imbalance strategy: SMOTE")
        sampler = SMOTE(random_state=random_state, k_neighbors=5)
    elif strategy == "undersample":
        logger.info("Imbalance strategy: random undersampling")
        sampler = RandomUnderSampler(sampling_strategy=0.1, random_state=random_state)
    else:
        raise ValueError(
            f"Unknown imbalance strategy '{strategy}'. Choose one of {IMBALANCE_STRATEGIES}."
        )

    X_res, y_res = sampler.fit_resample(X_arr, y_arr)
    logger.info("Resampled to %s — fraud rate now %.2f%%", X_res.shape, y_res.mean() * 100)
    return X_res, y_res


def compute_class_weight_ratio(y_train: pd.Series) -> float:
    """scale_pos_weight for XGBoost: how many negatives per positive."""
    n_neg = int((y_train == 0).sum())
    n_pos = int((y_train == 1).sum())
    if n_pos == 0:
        raise ValueError("Training set contains no fraud samples.")
    ratio = n_neg / n_pos
    logger.info("scale_pos_weight = %.1f (neg=%d, pos=%d)", ratio, n_neg, n_pos)
    return ratio
