"""Tests for the metrics, the figures and drift detection."""

import numpy as np
import pandas as pd
import pytest

from src.evaluation.drift_detector import detect_drift, simulate_concept_drift, simulate_data_drift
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
    plot_threshold_analysis,
)


@pytest.fixture
def scores():
    """Labels and probabilities from a good-but-imperfect ranker."""
    rng = np.random.default_rng(7)
    n = 1000
    y_true = (rng.random(n) < 0.05).astype(int)
    y_proba = np.clip(rng.normal(0.15, 0.1, n) + y_true * 0.6, 0.0, 0.99)
    return y_true, y_proba


class TestMetrics:
    def test_reports_every_expected_key(self, scores):
        metrics = compute_all_metrics(*scores, threshold=0.5)
        assert set(metrics) == {
            "pr_auc",
            "roc_auc",
            "f1_fraud",
            "precision_fraud",
            "recall_fraud",
            "threshold",
            "true_positives",
            "false_positives",
            "false_negatives",
            "true_negatives",
        }

    def test_confusion_counts_add_up(self, scores):
        y_true, _ = scores
        m = compute_all_metrics(*scores, threshold=0.5)
        total = m["true_positives"] + m["false_positives"]
        total += m["false_negatives"] + m["true_negatives"]
        assert total == len(y_true)

    def test_perfect_ranking_scores_one(self):
        y_true = np.array([0, 0, 1, 1])
        m = compute_all_metrics(y_true, np.array([0.1, 0.2, 0.8, 0.9]), threshold=0.5)
        assert m["pr_auc"] == pytest.approx(1.0)
        assert m["roc_auc"] == pytest.approx(1.0)
        assert m["f1_fraud"] == pytest.approx(1.0)

    def test_a_higher_threshold_cannot_increase_recall(self, scores):
        low = compute_all_metrics(*scores, threshold=0.3)
        high = compute_all_metrics(*scores, threshold=0.8)
        assert high["recall_fraud"] <= low["recall_fraud"]

    def test_threshold_ranking_metrics_are_threshold_independent(self, scores):
        assert compute_all_metrics(*scores, threshold=0.3)["pr_auc"] == pytest.approx(
            compute_all_metrics(*scores, threshold=0.9)["pr_auc"]
        )

    def test_metrics_survive_a_threshold_nothing_reaches(self, scores):
        m = compute_all_metrics(*scores, threshold=1.0)
        assert m["recall_fraud"] == 0.0
        assert m["precision_fraud"] == 0.0


class TestOptimalThreshold:
    def test_f1_threshold_is_a_probability(self, scores):
        assert 0.0 <= find_optimal_threshold(*scores, strategy="f1") <= 1.0

    def test_f1_threshold_beats_the_default(self, scores):
        y_true, y_proba = scores
        tuned = find_optimal_threshold(y_true, y_proba, strategy="f1")
        best = compute_all_metrics(y_true, y_proba, threshold=tuned)["f1_fraud"]
        default = compute_all_metrics(y_true, y_proba, threshold=0.5)["f1_fraud"]
        assert best >= default

    def test_precision_constraint_is_met_when_reachable(self, scores):
        y_true, y_proba = scores
        threshold = find_optimal_threshold(y_true, y_proba, strategy="recall_at_precision_90")
        assert compute_all_metrics(y_true, y_proba, threshold=threshold)["precision_fraud"] >= 0.85

    def test_precision_constraint_falls_back_to_f1(self):
        # Pure noise: no threshold can reach 90% precision.
        rng = np.random.default_rng(0)
        y_true = (rng.random(500) < 0.05).astype(int)
        y_proba = rng.random(500)
        assert 0.0 <= find_optimal_threshold(y_true, y_proba, "recall_at_precision_90") <= 1.0

    def test_unknown_strategy_raises(self, scores):
        with pytest.raises(ValueError, match="Unknown threshold strategy"):
            find_optimal_threshold(*scores, strategy="vibes")


class TestReportAndPlots:
    def test_report_names_both_classes(self, scores):
        y_true, y_proba = scores
        report = classification_report_str(y_true, (y_proba >= 0.5).astype(int))
        assert "Normal (0)" in report and "Fraud (1)" in report

    def test_figures_are_written(self, scores, tmp_path):
        y_true, y_proba = scores
        y_pred = (y_proba >= 0.5).astype(int)
        from sklearn.metrics import precision_recall_curve

        precisions, recalls, thresholds = precision_recall_curve(y_true, y_proba)
        paths = [
            plot_confusion_matrix(y_true, y_pred, tmp_path / "cm.png"),
            plot_pr_curve(y_true, y_proba, 0.8, tmp_path / "pr.png"),
            plot_roc_curve(y_true, y_proba, 0.9, tmp_path / "roc.png"),
            plot_threshold_analysis(precisions, recalls, thresholds, 0.5, tmp_path / "th.png"),
        ]
        for path in paths:
            assert path and (tmp_path / path.rsplit("\\")[-1]).exists()

    def test_feature_importance_handles_fewer_features_than_top_n(self, tmp_path):
        path = plot_feature_importance(
            np.array([0.5, 0.3, 0.2]), ["a", "b", "c"], tmp_path / "fi.png", top_n=20
        )
        assert path

    def test_feature_importance_rejects_mismatched_names(self, tmp_path):
        with pytest.raises(ValueError, match="importances"):
            plot_feature_importance(np.array([0.5, 0.5]), ["only-one"], tmp_path / "fi.png")


class TestDriftDetection:
    @pytest.fixture
    def reference(self):
        rng = np.random.default_rng(3)
        n = 600
        return pd.DataFrame(
            {
                "V1": rng.standard_normal(n),
                "V2": rng.standard_normal(n),
                "Amount": rng.exponential(100, n),
            }
        )

    def test_identical_data_shows_no_drift(self, reference, tmp_path):
        result = detect_drift(
            reference, reference.copy(), tmp_path / "drift.html", log_to_mlflow=False
        )
        assert result["drift_share"] == 0.0
        assert result["drifted_features"] == []

    def test_a_shifted_column_is_reported(self, reference, tmp_path):
        current = reference.copy()
        current["V1"] += 3.0
        result = detect_drift(reference, current, tmp_path / "drift.html", log_to_mlflow=False)
        assert result["drift_share"] > 0
        assert "V1" in result["drifted_features"]

    def test_report_file_is_written(self, reference, tmp_path):
        out = tmp_path / "nested" / "drift.html"
        detect_drift(reference, reference.copy(), out, log_to_mlflow=False)
        assert out.exists()

    def test_disjoint_columns_raise(self, reference, tmp_path):
        other = pd.DataFrame({"Z": [1.0, 2.0, 3.0]})
        with pytest.raises(ValueError, match="no numeric columns"):
            detect_drift(reference, other, tmp_path / "drift.html", log_to_mlflow=False)

    def test_simulated_data_drift_changes_only_a_copy(self, reference):
        before = reference.copy()
        drifted = simulate_data_drift(reference)
        pd.testing.assert_frame_equal(reference, before)
        assert drifted["Amount"].sum() > before["Amount"].sum()
        assert drifted["V1"].isna().mean() == pytest.approx(0.05, abs=0.01)

    def test_simulated_concept_drift_relabels_by_amount(self, reference):
        relabelled = simulate_concept_drift(reference, amount_min=100, amount_max=300)
        frauds = relabelled[relabelled["Class"] == 1]["Amount"]
        assert frauds.between(100, 300).all()
