"""Cleaning and splitting of the raw transaction table.

Nothing here is fitted on the data — scaling and resampling happen later so
they can be restricted to the training split.
"""

import logging

import pandas as pd
from sklearn.model_selection import train_test_split

from src.data.loader import ALL_FEATURES, TARGET_COL

logger = logging.getLogger(__name__)


def clean_data(df: pd.DataFrame, drop_duplicates: bool = True) -> pd.DataFrame:
    """Drop duplicates, keep the known columns and coerce dtypes.

    Rows that still hold a non-numeric feature after coercion are dropped.
    """
    logger.info("Cleaning — initial shape: %s", df.shape)
    original_len = len(df)

    if drop_duplicates:
        df = df.drop_duplicates()
        if len(df) != original_len:
            logger.info("Dropped %d duplicate rows", original_len - len(df))

    keep = [c for c in ALL_FEATURES + [TARGET_COL] if c in df.columns]
    df = df[keep].copy()

    for col in ALL_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df[TARGET_COL] = df[TARGET_COL].astype(int)

    before = len(df)
    df = df.dropna(subset=ALL_FEATURES)
    if len(df) != before:
        logger.warning("Dropped %d rows with unusable feature values", before - len(df))

    logger.info("Cleaning done — final shape: %s", df.shape)
    return df.reset_index(drop=True)


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separate the feature matrix from the binary target."""
    return df[ALL_FEATURES].copy(), df[TARGET_COL].copy()


def train_val_test_split(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.20,
    val_size: float = 0.10,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """Stratified three-way split into train / validation / test.

    test_size and val_size are fractions of the *whole* dataset. Stratifying is
    essential here: frauds are 0.17% of the rows, so a plain random split can
    easily leave a fold with almost none.

    Returns X_train, X_val, X_test, y_train, y_val, y_test.
    """
    if test_size + val_size >= 1.0:
        raise ValueError("test_size + val_size must leave room for a training set.")

    X_pool, X_test, y_pool, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )

    # val_size is relative to the full dataset, so rescale it for the remaining pool.
    relative_val = val_size / (1.0 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_pool, y_pool, test_size=relative_val, stratify=y_pool, random_state=random_state
    )

    logger.info(
        "Split — train: %d, val: %d, test: %d | frauds in train: %d (%.3f%%)",
        len(X_train),
        len(X_val),
        len(X_test),
        y_train.sum(),
        y_train.mean() * 100,
    )
    return X_train, X_val, X_test, y_train, y_val, y_test
