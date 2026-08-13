"""End-to-end check of the training pipeline.

Runs the real train_pipeline() against a synthetic dataset large enough to
clear the quality gate, using a local MLflow store. Marked slow because it
fits an actual model; skip it with -m "not slow".
"""

import mlflow
import pytest

from src.models.train import train_pipeline
from tests.conftest import make_transactions

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def dataset_path(tmp_path_factory):
    """A CSV big enough to satisfy the gate's 100k-row minimum."""
    path = tmp_path_factory.mktemp("data") / "creditcard.csv"
    make_transactions(n=120_000, fraud_rate=0.003, seed=11).to_csv(path, index=False)
    return path


@pytest.fixture
def config(dataset_path, tmp_path, mlflow_tracking):
    return {
        "model": {"name": "xgboost", "hyperparams": {"n_estimators": 20, "max_depth": 3}},
        "data": {
            "raw_path": str(dataset_path),
            "test_size": 0.20,
            "val_size": 0.10,
            "random_seed": 42,
        },
        "preprocessing": {"imbalance_strategy": "class_weight"},
        "threshold": {"optimization_strategy": "f1"},
        "mlflow": {"tracking_uri": mlflow_tracking, "experiment_name": "test-pipeline"},
        "artifacts": {"output_dir": str(tmp_path / "artifacts"), "save_shap": False},
        "promotion": {"metric": "pr_auc", "tolerance": 0.01},
    }


def test_pipeline_logs_a_complete_run(config, tmp_path):
    run_id = train_pipeline(config)
    run = mlflow.get_run(run_id)

    assert run.info.status == "FINISHED"
    assert run.data.metrics["pr_auc"] > 0.5, "should beat random on separable synthetic frauds"
    assert 0.0 <= run.data.metrics["threshold"] <= 1.0
    assert run.data.params["model_name"] == "xgboost"
    assert run.data.tags["promotion_status"] == "first_run"

    artifacts = tmp_path / "artifacts"
    for name in (
        "classification_report.txt",
        "confusion_matrix.png",
        "pr_curve.png",
        "roc_curve.png",
        "threshold_analysis.png",
        "feature_importance.png",
    ):
        assert (artifacts / name).exists(), f"{name} was not produced"


def test_second_run_is_compared_against_the_first(config):
    train_pipeline(config)
    second_id = train_pipeline(config)
    tags = mlflow.get_run(second_id).data.tags
    assert tags["promotion_status"] in ("champion", "rejected")
    assert "reference_run_id" in tags


def test_registered_model_scores_raw_transactions(config, dataset_path):
    import pandas as pd

    run_id = train_pipeline(config)
    model = mlflow.sklearn.load_model(f"runs:/{run_id}/model")

    # The registered pipeline carries the scaler, so raw CSV rows go straight in.
    raw = pd.read_csv(dataset_path, nrows=5).drop(columns=["Class"])
    probabilities = model.predict_proba(raw)[:, 1]
    assert probabilities.shape == (5,)
    assert ((probabilities >= 0) & (probabilities <= 1)).all()
