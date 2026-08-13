"""Fixtures shared across the test suite.

Everything runs on small synthetic frames rather than the real 150 MB CSV, so
the suite has no data or network dependency.
"""

import numpy as np
import pandas as pd
import pytest

from src.data.loader import AMOUNT_COL, TARGET_COL, TIME_COL


def make_transactions(n: int = 2000, fraud_rate: float = 0.01, seed: int = 42) -> pd.DataFrame:
    """Synthetic frame with the same schema as creditcard.csv.

    Frauds are shifted on a few PCA components so a classifier has something
    learnable to pick up.
    """
    rng = np.random.default_rng(seed)
    is_fraud = rng.random(n) < fraud_rate

    data = {f"V{i}": rng.standard_normal(n) for i in range(1, 29)}
    for col in ("V1", "V3", "V14"):
        data[col] = data[col] + is_fraud * 2.5

    data[TIME_COL] = rng.uniform(0, 172_800, n)
    data[AMOUNT_COL] = rng.exponential(100, n)
    data[TARGET_COL] = is_fraud.astype(int)
    return pd.DataFrame(data)


@pytest.fixture(scope="session")
def transactions() -> pd.DataFrame:
    return make_transactions()


@pytest.fixture
def mlflow_tracking(tmp_path, monkeypatch):
    """Point MLflow at a throwaway local store for the duration of a test."""
    import mlflow

    uri = (tmp_path / "mlruns").as_uri()
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    mlflow.set_tracking_uri(uri)
    yield uri
    mlflow.set_tracking_uri(None)
