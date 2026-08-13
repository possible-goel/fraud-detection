"""Scoring helpers for the fraud classifier.

With a 0.17% positive rate, accuracy and ROC-AUC are close to meaningless, so
PR-AUC (average precision) is the metric everything else is judged against.
"""

import logging

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

logger = logging.getLogger(__name__)

THRESHOLD_STRATEGIES = ("f1", "recall_at_precision_90")


def compute_all_metrics(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Full metric set for one set of predictions, ready for mlflow.log_metrics."""
    y_pred = (y_proba >= threshold).astype(int)

    pr_auc = average_precision_score(y_true, y_proba)
    roc_auc = roc_auc_score(y_true, y_proba)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    logger.info(
        "PR-AUC %.4f | ROC-AUC %.4f | F1 %.4f | precision %.4f | recall %.4f @ threshold %.4f",
        pr_auc,
        roc_auc,
        f1,
        precision,
        recall,
        threshold,
    )

    return {
        "pr_auc": float(pr_auc),
        "roc_auc": float(roc_auc),
        "f1_fraud": float(f1),
        "precision_fraud": float(precision),
        "recall_fraud": float(recall),
        "threshold": float(threshold),
        "true_positives": int(tp),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_negatives": int(tn),
    }


def find_optimal_threshold(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    strategy: str = "f1",
) -> float:
    """Pick a decision threshold from a probability ranking.

    'f1' maximises F1. 'recall_at_precision_90' takes the highest recall among
    thresholds reaching 90% precision, which is what you want when analysts can
    only review a limited number of alerts. It falls back to 'f1' if no
    threshold reaches that precision.
    """
    if strategy not in THRESHOLD_STRATEGIES:
        raise ValueError(f"Unknown threshold strategy '{strategy}'. Choose {THRESHOLD_STRATEGIES}.")

    precisions, recalls, thresholds = precision_recall_curve(y_true, y_proba)
    # precision_recall_curve returns one more point than thresholds; the last
    # point is the degenerate (precision=1, recall=0) corner with no threshold.
    precisions, recalls = precisions[:-1], recalls[:-1]

    if strategy == "recall_at_precision_90":
        mask = precisions >= 0.90
        if mask.any():
            best = int(np.argmax(np.where(mask, recalls, -1.0)))
            logger.info(
                "Threshold %.4f (recall@P>=0.90) — P=%.4f, R=%.4f",
                thresholds[best],
                precisions[best],
                recalls[best],
            )
            return float(thresholds[best])
        logger.warning("No threshold reaches 90%% precision — falling back to F1.")

    denom = precisions + recalls
    f1_scores = np.divide(
        2 * precisions * recalls, denom, out=np.zeros_like(denom), where=denom > 0
    )
    best = int(np.argmax(f1_scores))
    logger.info(
        "Threshold %.4f (F1) — F1=%.4f, P=%.4f, R=%.4f",
        thresholds[best],
        f1_scores[best],
        precisions[best],
        recalls[best],
    )
    return float(thresholds[best])


def classification_report_str(y_true: np.ndarray, y_pred: np.ndarray) -> str:
    """Per-class report with readable labels, saved alongside each run."""
    return classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["Normal (0)", "Fraud (1)"],
        digits=4,
        zero_division=0,
    )
