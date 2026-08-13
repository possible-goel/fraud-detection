"""Tests for model construction, the config loader and the promotion gate."""

import mlflow
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from src.models.compare import compare_all_runs, get_champion_run, should_promote
from src.models.train import build_model, load_config


class TestBuildModel:
    @pytest.mark.parametrize(
        "name,expected",
        [
            ("logistic_regression", LogisticRegression),
            ("random_forest", RandomForestClassifier),
            ("xgboost", XGBClassifier),
        ],
    )
    def test_builds_the_requested_classifier(self, name, expected):
        clf, _ = build_model(name, {}, "class_weight")
        assert isinstance(clf, expected)

    def test_unknown_model_raises(self):
        with pytest.raises(ValueError, match="Unknown model"):
            build_model("unicorn", {}, "class_weight")

    def test_class_weight_strategy_balances_sklearn_models(self):
        clf, _ = build_model("logistic_regression", {}, "class_weight")
        assert clf.class_weight == "balanced"

    def test_resampling_strategies_leave_weights_alone(self):
        clf, _ = build_model("random_forest", {}, "smote")
        assert clf.class_weight is None

    def test_xgboost_uses_scale_pos_weight_when_reweighting(self):
        clf, _ = build_model("xgboost", {}, "class_weight", scale_pos_weight=100.0)
        assert clf.scale_pos_weight == 100.0

    def test_xgboost_drops_scale_pos_weight_when_resampling(self):
        # SMOTE already balances the set; weighting on top would double-count.
        clf, _ = build_model("xgboost", {}, "smote", scale_pos_weight=100.0)
        assert clf.scale_pos_weight == 1.0

    def test_hyperparams_override_the_defaults(self):
        clf, params = build_model("random_forest", {"n_estimators": 10}, "class_weight")
        assert params["n_estimators"] == 10
        assert clf.n_estimators == 10

    def test_returned_params_match_the_estimator(self):
        clf, params = build_model("logistic_regression", {"C": 0.25}, "smote", random_state=99)
        assert params["random_state"] == clf.random_state == 99
        assert params["C"] == clf.C == 0.25

    def test_the_model_can_actually_fit(self, transactions):
        from src.preprocessing.cleaner import clean_data, split_features_target

        X, y = split_features_target(clean_data(transactions))
        clf, _ = build_model("xgboost", {"n_estimators": 10, "max_depth": 2}, "class_weight")
        clf.fit(X, y)
        proba = clf.predict_proba(X)[:, 1]
        assert proba.shape == (len(y),)
        assert 0.0 <= proba.min() <= proba.max() <= 1.0


class TestLoadConfig:
    def test_reads_nested_keys(self, tmp_path):
        path = tmp_path / "config.yaml"
        path.write_text("model:\n  name: xgboost\ndata:\n  random_seed: 42\n")
        cfg = load_config(path)
        assert cfg["model"]["name"] == "xgboost"
        assert cfg["data"]["random_seed"] == 42

    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_config(tmp_path / "nope.yaml")

    def test_the_shipped_config_is_valid(self):
        cfg = load_config("configs/train_config.yaml")
        assert cfg["model"]["name"] in ("logistic_regression", "random_forest", "xgboost")
        assert cfg["preprocessing"]["imbalance_strategy"] in (
            "class_weight",
            "smote",
            "undersample",
        )
        assert cfg["threshold"]["optimization_strategy"] in ("f1", "recall_at_precision_90")


class TestPromotionGate:
    """Exercised against a throwaway file-based MLflow store."""

    @staticmethod
    def _log_run(experiment: str, pr_auc: float) -> str:
        mlflow.set_experiment(experiment)
        with mlflow.start_run() as run:
            mlflow.log_metric("pr_auc", pr_auc)
            mlflow.log_param("model_name", "xgboost")
            mlflow.log_param("imbalance_strategy", "class_weight")
            return run.info.run_id

    def test_promotes_a_better_run(self, mlflow_tracking):
        champion = self._log_run("promote-better", 0.80)
        candidate = self._log_run("promote-better", 0.85)
        assert should_promote(candidate, champion, tolerance=0.01)

    def test_promotes_a_slightly_worse_run_within_tolerance(self, mlflow_tracking):
        champion = self._log_run("promote-within", 0.80)
        candidate = self._log_run("promote-within", 0.795)
        assert should_promote(candidate, champion, tolerance=0.01)

    def test_rejects_a_run_below_tolerance(self, mlflow_tracking):
        champion = self._log_run("promote-reject", 0.80)
        candidate = self._log_run("promote-reject", 0.78)
        assert not should_promote(candidate, champion, tolerance=0.01)

    def test_records_the_decision_on_the_candidate(self, mlflow_tracking):
        champion = self._log_run("promote-tags", 0.80)
        candidate = self._log_run("promote-tags", 0.85)
        should_promote(candidate, champion)
        tags = mlflow.get_run(candidate).data.tags
        assert tags["reference_run_id"] == champion
        assert "comparison_pr_auc" in tags

    def test_candidate_without_the_metric_is_rejected(self, mlflow_tracking):
        champion = self._log_run("promote-nometric", 0.80)
        candidate = self._log_run("promote-nometric", 0.85)
        assert not should_promote(candidate, champion, metric="nonexistent")

    def test_champion_is_the_best_finished_run(self, mlflow_tracking):
        for value in (0.70, 0.85, 0.60):
            self._log_run("champion-pick", value)
        champion = get_champion_run("champion-pick")
        assert champion is not None
        assert champion.data.metrics["pr_auc"] == pytest.approx(0.85)

    def test_no_champion_in_an_unknown_experiment(self, mlflow_tracking):
        assert get_champion_run("never-created") is None

    def test_leaderboard_is_sorted_best_first(self, mlflow_tracking):
        for value in (0.75, 0.82, 0.68):
            self._log_run("leaderboard", value)
        board = compare_all_runs("leaderboard")
        assert len(board) == 3
        assert [r["pr_auc"] for r in board] == sorted((r["pr_auc"] for r in board), reverse=True)

    def test_leaderboard_of_an_unknown_experiment_is_empty(self, mlflow_tracking):
        assert compare_all_runs("never-created") == []
