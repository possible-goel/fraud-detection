"""Loading and schema definition for the Credit Card Fraud dataset."""

import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

TARGET_COL = "Class"
TIME_COL = "Time"
AMOUNT_COL = "Amount"

# V1-V28 are the anonymised PCA components shipped with the dataset.
PCA_FEATURES = [f"V{i}" for i in range(1, 29)]
ALL_FEATURES = PCA_FEATURES + [TIME_COL, AMOUNT_COL]
EXPECTED_COLUMNS = ALL_FEATURES + [TARGET_COL]


def load_raw_data(path: str | Path) -> pd.DataFrame:
    """Read creditcard.csv and check it has the columns we expect.

    Raises FileNotFoundError if the file is missing (run ./download_data.sh)
    and ValueError if any expected column is absent.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Run ./download_data.sh to fetch it from Kaggle."
        )

    logger.info("Loading dataset from %s ...", path)
    df = pd.read_csv(path)
    logger.info("Loaded %d rows x %d columns", len(df), df.shape[1])

    missing = set(EXPECTED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in dataset: {sorted(missing)}")

    extra = set(df.columns) - set(EXPECTED_COLUMNS)
    if extra:
        logger.warning("Ignoring unexpected columns: %s", sorted(extra))

    df[TARGET_COL] = df[TARGET_COL].astype(int)
    return df


def get_feature_names() -> list[str]:
    """Feature columns in the order they appear in the raw CSV."""
    return list(ALL_FEATURES)


def get_target_name() -> str:
    return TARGET_COL
