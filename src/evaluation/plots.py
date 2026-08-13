"""Figures logged as MLflow artefacts.

Every function writes a PNG and returns its path so the caller can hand it
straight to mlflow.log_artifact(). An empty string means the figure was
skipped rather than failed.
"""

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # No display in Docker or CI.

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
    confusion_matrix,
)

logger = logging.getLogger(__name__)

STYLE = "seaborn-v0_8-darkgrid"
FIG_DPI = 150


def _save(fig: plt.Figure, path: str | Path) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved figure: %s", path)
    return str(path)


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    output_path: str | Path = "artifacts/confusion_matrix.png",
) -> str:
    with plt.style.context(STYLE):
        fig, ax = plt.subplots(figsize=(6, 5))
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        ConfusionMatrixDisplay(cm, display_labels=["Normal", "Fraud"]).plot(
            ax=ax, colorbar=True, cmap="Blues"
        )
        ax.set_title("Confusion Matrix", fontsize=14, fontweight="bold")
    return _save(fig, output_path)


def plot_pr_curve(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    pr_auc: float,
    output_path: str | Path = "artifacts/pr_curve.png",
) -> str:
    """Precision-recall curve with the random-guess baseline for reference."""
    with plt.style.context(STYLE):
        fig, ax = plt.subplots(figsize=(7, 5))
        PrecisionRecallDisplay.from_predictions(
            y_true, y_proba, ax=ax, name=f"Model (PR-AUC={pr_auc:.4f})"
        )
        baseline = float(np.mean(y_true))
        ax.axhline(
            baseline,
            color="grey",
            linestyle="--",
            alpha=0.7,
            label=f"Random baseline ({baseline:.4f})",
        )
        ax.set_title("Precision-Recall Curve", fontsize=14, fontweight="bold")
        ax.legend(loc="upper right")
    return _save(fig, output_path)


def plot_roc_curve(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    roc_auc: float,
    output_path: str | Path = "artifacts/roc_curve.png",
) -> str:
    with plt.style.context(STYLE):
        fig, ax = plt.subplots(figsize=(7, 5))
        RocCurveDisplay.from_predictions(y_true, y_proba, ax=ax, name=f"Model (AUC={roc_auc:.4f})")
        ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random classifier")
        ax.set_title("ROC Curve", fontsize=14, fontweight="bold")
        ax.legend(loc="lower right")
    return _save(fig, output_path)


def plot_feature_importance(
    importances: np.ndarray,
    feature_names: list[str],
    output_path: str | Path = "artifacts/feature_importance.png",
    top_n: int = 20,
) -> str:
    """Horizontal bar chart of the most important features, best at the top.

    feature_names must follow the preprocessor's output order, not the raw CSV
    order — see preprocessing.features.get_transformed_feature_names().
    """
    if len(importances) != len(feature_names):
        raise ValueError(
            f"Got {len(importances)} importances for {len(feature_names)} feature names."
        )

    top_n = min(top_n, len(importances))
    order = np.argsort(importances)[-top_n:]  # ascending, so barh reads top-down
    names = [feature_names[i] for i in order]

    with plt.style.context(STYLE):
        fig, ax = plt.subplots(figsize=(9, 6))
        ax.barh(range(top_n), importances[order], color="steelblue", edgecolor="white")
        ax.set_yticks(range(top_n))
        ax.set_yticklabels(names)
        ax.set_xlabel("Importance", fontsize=12)
        ax.set_title(f"Top {top_n} Feature Importances", fontsize=14, fontweight="bold")
    return _save(fig, output_path)


def plot_shap_summary(
    shap_values: np.ndarray,
    X_sample: np.ndarray | pd.DataFrame,
    feature_names: list[str],
    output_path: str | Path = "artifacts/shap_summary.png",
) -> str:
    """SHAP beeswarm plot. Returns "" if shap is unavailable or the plot fails."""
    try:
        import shap
    except ImportError:
        logger.warning("shap is not installed — skipping the SHAP summary.")
        return ""

    try:
        with plt.style.context(STYLE):
            shap.summary_plot(
                shap_values,
                X_sample,
                feature_names=feature_names,
                show=False,
                plot_size=(10, 7),
            )
            plt.title("SHAP Feature Impact", fontsize=14, fontweight="bold")
            plt.tight_layout()
        return _save(plt.gcf(), output_path)
    except Exception as exc:  # shap is brittle across model types
        logger.warning("SHAP plot failed: %s", exc)
        plt.close("all")
        return ""


def plot_threshold_analysis(
    precisions: np.ndarray,
    recalls: np.ndarray,
    thresholds: np.ndarray,
    optimal_threshold: float,
    output_path: str | Path = "artifacts/threshold_analysis.png",
) -> str:
    """Precision and recall as the decision threshold moves, with the pick marked.

    Expects the raw output of sklearn's precision_recall_curve, where
    precisions and recalls carry one extra trailing point.
    """
    with plt.style.context(STYLE):
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(thresholds, precisions[:-1], label="Precision", color="dodgerblue")
        ax.plot(thresholds, recalls[:-1], label="Recall", color="tomato")
        ax.axvline(
            optimal_threshold,
            color="gold",
            linestyle="--",
            label=f"Chosen threshold ({optimal_threshold:.3f})",
        )
        ax.set_xlabel("Decision Threshold", fontsize=12)
        ax.set_ylabel("Score", fontsize=12)
        ax.set_title("Precision / Recall vs. Decision Threshold", fontsize=14, fontweight="bold")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.05)
        ax.legend()
    return _save(fig, output_path)
