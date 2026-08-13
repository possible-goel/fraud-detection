"""End-to-end training pipeline with MLflow tracking.

    python -m src.models.train --config configs/train_config.yaml

The run does, in order: quality gate, clean and split, fit the scaler on the
training split only, fit the classifier, pick a decision threshold on the
validation split, score the held-out test split, log everything to MLflow, and
compare the result against the current champion run.
"""

import argparse
import logging
import os
import sys
from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.data.loader import load_raw_data
from src.data.quality_gate import run_quality_gate
from src.evaluation.metrics import (
    classification_report_str,
    compute_all_metrics,
    find_optimal_threshold,
)
from src.evaluation.plots import (
    plot_confusion_matrix,
    plot_feature_importance,
    plot_pr_curve,
    plot_roc_curve,
    plot_shap_summary,
    plot_threshold_analysis,
)
from src.models.compare import get_champion_run, should_promote
from src.preprocessing.cleaner import clean_data, split_features_target, train_val_test_split
from src.preprocessing.features import (
    apply_imbalance_strategy,
    build_preprocessor,
    compute_class_weight_ratio,
    get_transformed_feature_names,
)

logger = logging.getLogger(__name__)

SUPPORTED_MODELS = ("logistic_regression", "random_forest", "xgboost")


def load_config(path: str | Path) -> dict:
    """Read the YAML training config."""
    with open(path) as f:
        cfg = yaml.safe_load(f)
    logger.info("Config loaded from %s", path)
    return cfg


def _get(cfg: dict, *keys, default=None):
    """Read a nested config key, returning default if any level is missing."""
    node = cfg
    for key in keys:
        if not isinstance(node, dict) or key not in node:
            return default
        node = node[key]
    return node if node is not None else default


def build_model(
    model_name: str,
    hyperparams: dict,
    imbalance_strategy: str,
    scale_pos_weight: float = 1.0,
    random_state: int = 42,
) -> tuple[object, dict]:
    """Instantiate a classifier and return it with the parameters actually used.

    When the imbalance is handled by reweighting rather than resampling, the
    class weights are set here; SMOTE and undersampling already balance the
    training set, so weighting on top of them would double-count the frauds.
    """
    reweight = imbalance_strategy == "class_weight"
    class_weight = "balanced" if reweight else None

    if model_name == "logistic_regression":
        params = {
            "C": hyperparams.get("C", 1.0),
            "max_iter": hyperparams.get("max_iter", 1000),
            "solver": hyperparams.get("solver", "lbfgs"),
            "class_weight": class_weight,
            "random_state": random_state,
        }
        clf = LogisticRegression(**params)

    elif model_name == "random_forest":
        params = {
            "n_estimators": hyperparams.get("n_estimators", 200),
            "max_depth": hyperparams.get("max_depth", None),
            "min_samples_leaf": hyperparams.get("min_samples_leaf", 4),
            "class_weight": class_weight,
            "random_state": random_state,
            "n_jobs": -1,
        }
        clf = RandomForestClassifier(**params)

    elif model_name == "xgboost":
        params = {
            "n_estimators": hyperparams.get("n_estimators", 300),
            "max_depth": hyperparams.get("max_depth", 6),
            "learning_rate": hyperparams.get("learning_rate", 0.05),
            "subsample": hyperparams.get("subsample", 0.8),
            "colsample_bytree": hyperparams.get("colsample_bytree", 0.8),
            "scale_pos_weight": scale_pos_weight if reweight else 1.0,
            "eval_metric": "aucpr",
            "random_state": random_state,
            "n_jobs": -1,
        }
        clf = XGBClassifier(**params)

    else:
        raise ValueError(f"Unknown model '{model_name}'. Choose one of {SUPPORTED_MODELS}.")

    logger.info("Built %s with strategy '%s'", model_name, imbalance_strategy)
    return clf, params


def _log_shap_summary(clf, model_name, X_test_scaled, X_train_scaled, feature_names, config, out):
    """Best-effort SHAP beeswarm. Returns the figure path, or "" if it failed."""
    try:
        import shap
    except ImportError:
        logger.warning("shap is not installed — skipping SHAP.")
        return ""

    try:
        max_samples = _get(config, "artifacts", "shap_max_samples", default=1000)
        X_shap = X_test_scaled[:max_samples]
        if model_name in ("xgboost", "random_forest"):
            explainer = shap.TreeExplainer(clf)
        else:
            explainer = shap.Explainer(clf, X_train_scaled[:500])
        return plot_shap_summary(
            explainer.shap_values(X_shap), X_shap, feature_names, output_path=out
        )
    except Exception as exc:  # explainers fail in model-specific ways
        logger.warning("SHAP computation failed: %s", exc)
        return ""


def train_pipeline(config: dict) -> str:
    """Run the whole pipeline and return the MLflow run id."""
    tracking_uri = os.getenv(
        "MLFLOW_TRACKING_URI",
        _get(config, "mlflow", "tracking_uri", default="http://localhost:5000"),
    )
    mlflow.set_tracking_uri(tracking_uri)
    experiment = _get(config, "mlflow", "experiment_name", default="fraud-detection-v1")
    mlflow.set_experiment(experiment)

    seed = _get(config, "data", "random_seed", default=42)
    np.random.seed(seed)

    model_name = _get(config, "model", "name", default="xgboost")
    imbalance_strategy = _get(config, "preprocessing", "imbalance_strategy", default="class_weight")
    threshold_strategy = _get(config, "threshold", "optimization_strategy", default="f1")
    test_size = _get(config, "data", "test_size", default=0.20)
    val_size = _get(config, "data", "val_size", default=0.10)
    artifacts_dir = Path(_get(config, "artifacts", "output_dir", default="artifacts"))
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    logger.info("--- Quality gate ---")
    raw_path = _get(config, "data", "raw_path", default="data/raw/creditcard.csv")
    report = run_quality_gate(raw_path)
    if not report.passed:
        logger.error("Quality gate failed, aborting:\n%s", "\n".join(report.violations))
        sys.exit(1)

    logger.info("--- Cleaning and splitting ---")
    df = clean_data(load_raw_data(raw_path))
    X, y = split_features_target(df)
    X_train, X_val, X_test, y_train, y_val, y_test = train_val_test_split(
        X, y, test_size=test_size, val_size=val_size, random_state=seed
    )

    logger.info("--- Preprocessing ---")
    preprocessor = build_preprocessor()
    X_train_scaled = preprocessor.fit_transform(X_train)
    X_val_scaled = preprocessor.transform(X_val)
    X_test_scaled = preprocessor.transform(X_test)
    feature_names = get_transformed_feature_names()

    scale_pos_weight = compute_class_weight_ratio(y_train)
    X_train_final, y_train_final = apply_imbalance_strategy(
        X_train_scaled, y_train, strategy=imbalance_strategy, random_state=seed
    )

    clf, clf_params = build_model(
        model_name,
        _get(config, "model", "hyperparams", default={}),
        imbalance_strategy,
        scale_pos_weight=scale_pos_weight,
        random_state=seed,
    )

    tags = dict(_get(config, "mlflow", "tags", default={}))
    tags.update(
        model=model_name,
        imbalance_strategy=imbalance_strategy,
        threshold_strategy=threshold_strategy,
    )
    run_name = f"{model_name}_{imbalance_strategy}_seed{seed}"

    with mlflow.start_run(run_name=run_name, tags=tags) as run:
        run_id = run.info.run_id
        logger.info("MLflow run_id: %s", run_id)

        mlflow.log_params(
            {
                "model_name": model_name,
                "imbalance_strategy": imbalance_strategy,
                "threshold_strategy": threshold_strategy,
                "random_seed": seed,
                "test_size": test_size,
                "val_size": val_size,
                "train_samples": len(X_train_final),
                "val_samples": len(X_val),
                "test_samples": len(X_test),
                "fraud_rate_train": float(y_train.mean()),
                "n_features": len(feature_names),
            }
        )
        mlflow.log_params({f"clf_{k}": v for k, v in clf_params.items()})

        logger.info("--- Fitting %s on %d samples ---", model_name, len(X_train_final))
        clf.fit(X_train_final, y_train_final)

        # The threshold is tuned on validation data so the test score stays honest.
        y_val_proba = clf.predict_proba(X_val_scaled)[:, 1]
        threshold = find_optimal_threshold(y_val.values, y_val_proba, strategy=threshold_strategy)
        mlflow.log_param("optimal_threshold", threshold)

        y_test_proba = clf.predict_proba(X_test_scaled)[:, 1]
        y_test_pred = (y_test_proba >= threshold).astype(int)

        test_metrics = compute_all_metrics(y_test.values, y_test_proba, threshold=threshold)
        mlflow.log_metrics(test_metrics)

        # Validation metrics are logged too, so a gap against test is visible.
        val_metrics = compute_all_metrics(y_val.values, y_val_proba, threshold=threshold)
        mlflow.log_metrics({f"val_{k}": v for k, v in val_metrics.items()})

        report_txt = classification_report_str(y_test.values, y_test_pred)
        logger.info("\n%s", report_txt)
        report_path = artifacts_dir / "classification_report.txt"
        report_path.write_text(report_txt)
        mlflow.log_artifact(str(report_path))

        logger.info("--- Generating figures ---")
        precisions, recalls, thresholds = precision_recall_curve(y_test.values, y_test_proba)
        figures = [
            plot_confusion_matrix(
                y_test.values, y_test_pred, artifacts_dir / "confusion_matrix.png"
            ),
            plot_pr_curve(
                y_test.values, y_test_proba, test_metrics["pr_auc"], artifacts_dir / "pr_curve.png"
            ),
            plot_roc_curve(
                y_test.values,
                y_test_proba,
                test_metrics["roc_auc"],
                artifacts_dir / "roc_curve.png",
            ),
            plot_threshold_analysis(
                precisions,
                recalls,
                thresholds,
                threshold,
                artifacts_dir / "threshold_analysis.png",
            ),
        ]

        if hasattr(clf, "feature_importances_"):
            figures.append(
                plot_feature_importance(
                    clf.feature_importances_,
                    feature_names,
                    artifacts_dir / "feature_importance.png",
                )
            )

        if _get(config, "artifacts", "save_shap", default=True):
            figures.append(
                _log_shap_summary(
                    clf,
                    model_name,
                    X_test_scaled,
                    X_train_scaled,
                    feature_names,
                    config,
                    artifacts_dir / "shap_summary.png",
                )
            )

        for path in filter(None, figures):
            mlflow.log_artifact(path)

        # Register the scaler and the classifier together so the API only has to
        # feed it raw transaction rows.
        inference_pipeline = Pipeline([("preprocessor", preprocessor), ("classifier", clf)])
        mlflow.sklearn.log_model(
            sk_model=inference_pipeline,
            name="model",
            registered_model_name=f"fraud-detector-{model_name}",
            input_example=X_test.head(5),
        )
        logger.info("Registered model fraud-detector-%s from run %s", model_name, run_id)

        _record_promotion_decision(experiment, run_id, config)

        logger.info(
            "--- Done — PR-AUC %.4f | ROC-AUC %.4f | F1 %.4f ---",
            test_metrics["pr_auc"],
            test_metrics["roc_auc"],
            test_metrics["f1_fraud"],
        )

    return run_id


def _record_promotion_decision(experiment: str, run_id: str, config: dict) -> None:
    """Tag the active run with how it compares to the current champion."""
    metric = _get(config, "promotion", "metric", default="pr_auc")
    tolerance = _get(config, "promotion", "tolerance", default=0.01)

    champion = get_champion_run(experiment, metric)
    if champion is None or champion.info.run_id == run_id:
        mlflow.set_tag("promotion_status", "first_run")
        logger.info("No previous champion — this run becomes the reference.")
        return

    promoted = should_promote(run_id, champion.info.run_id, metric=metric, tolerance=tolerance)
    mlflow.set_tag("promotion_status", "champion" if promoted else "rejected")
    if promoted:
        logger.info("Promoted as the new champion.")
    else:
        logger.warning(
            "Not promoted — %s is more than %.1f%% below the champion.", metric, tolerance * 100
        )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a fraud detection model and log to MLflow")
    parser.add_argument(
        "--config", default="configs/train_config.yaml", help="Path to the YAML training config"
    )
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    run_id = train_pipeline(load_config(_parse_args().config))
    print(f"\nMLflow run_id: {run_id}")
