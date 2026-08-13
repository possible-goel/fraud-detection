"""Champion comparison and promotion gate.

A candidate run replaces the current champion only if it does not lose more
than `tolerance` on the tracked metric. Small regressions are tolerated so a
run is not rejected over run-to-run noise.

    python -m src.models.compare --experiment fraud-detection-v1 --leaderboard
    python -m src.models.compare --new-run-id <RUN_ID> --metric pr_auc
"""

import argparse
import logging
import sys

from mlflow.entities import Run
from mlflow.tracking import MlflowClient

logger = logging.getLogger(__name__)


def get_champion_run(experiment_name: str, metric: str = "pr_auc") -> Run | None:
    """Best finished run of an experiment, or None if there is not one yet."""
    client = MlflowClient()
    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        logger.warning("Experiment '%s' does not exist yet.", experiment_name)
        return None

    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string="attributes.status = 'FINISHED'",
        order_by=[f"metrics.{metric} DESC"],
        max_results=1,
    )
    if not runs:
        logger.info("No finished runs in '%s' yet.", experiment_name)
        return None

    champion = runs[0]
    logger.info(
        "Champion is %s with %s=%s",
        champion.info.run_id,
        metric,
        champion.data.metrics.get(metric, "n/a"),
    )
    return champion


def should_promote(
    new_run_id: str,
    reference_run_id: str,
    metric: str = "pr_auc",
    tolerance: float = 0.01,
) -> bool:
    """Whether the candidate run should become the new champion.

    The decision is tagged onto the candidate run so it stays visible in the
    MLflow UI afterwards.
    """
    client = MlflowClient()
    new_val = client.get_run(new_run_id).data.metrics.get(metric)
    ref_val = client.get_run(reference_run_id).data.metrics.get(metric)

    if new_val is None:
        logger.error("Run %s has no '%s' metric — cannot promote.", new_run_id, metric)
        return False
    if ref_val is None:
        logger.warning("Champion %s has no '%s' metric — promoting.", reference_run_id, metric)
        return True

    minimum = ref_val - tolerance
    promoted = new_val >= minimum
    logger.info(
        "%s: candidate %.4f vs champion %.4f (minimum %.4f) -> %s",
        metric,
        new_val,
        ref_val,
        minimum,
        "promote" if promoted else "reject",
    )

    client.set_tag(new_run_id, f"comparison_{metric}", f"{new_val:.4f}_vs_{ref_val:.4f}")
    client.set_tag(new_run_id, "reference_run_id", reference_run_id)
    return promoted


def compare_all_runs(
    experiment_name: str,
    metric: str = "pr_auc",
    max_results: int = 10,
) -> list[dict]:
    """Top runs of an experiment, best first, as plain dicts."""
    client = MlflowClient()
    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        return []

    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string="attributes.status = 'FINISHED'",
        order_by=[f"metrics.{metric} DESC"],
        max_results=max_results,
    )

    return [
        {
            "run_id": run.info.run_id[:8],
            "run_name": run.info.run_name,
            "model": run.data.params.get("model_name", "?"),
            "strategy": run.data.params.get("imbalance_strategy", "?"),
            "pr_auc": run.data.metrics.get("pr_auc"),
            "roc_auc": run.data.metrics.get("roc_auc"),
            "f1_fraud": run.data.metrics.get("f1_fraud"),
            "recall_fraud": run.data.metrics.get("recall_fraud"),
            "precision_fraud": run.data.metrics.get("precision_fraud"),
            "threshold": run.data.metrics.get("threshold"),
        }
        for run in runs
    ]


def print_leaderboard(experiment_name: str, metric: str = "pr_auc") -> None:
    rows = compare_all_runs(experiment_name, metric)
    if not rows:
        print("No finished runs found.")
        return

    header = (
        f"{'Run':8} | {'Model':20} | {'Strategy':14} | "
        f"{'PR-AUC':7} | {'ROC-AUC':7} | {'F1':7} | {'Recall':7}"
    )
    rule = "=" * len(header)
    print(f"\n{rule}\n{'Leaderboard — ' + experiment_name:^{len(header)}}\n{rule}")
    print(header)
    print("-" * len(header))
    for r in rows:
        print(
            f"{r['run_id']:8} | {r['model']:20} | {r['strategy']:14} | "
            f"{_fmt(r['pr_auc']):7} | {_fmt(r['roc_auc']):7} | "
            f"{_fmt(r['f1_fraud']):7} | {_fmt(r['recall_fraud']):7}"
        )
    print(rule + "\n")


def _fmt(value: float | None) -> str:
    return f"{value:.4f}" if value is not None else "  N/A  "


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare a run against the current champion")
    parser.add_argument("--experiment", default="fraud-detection-v1")
    parser.add_argument("--new-run-id", help="Run id of the candidate model")
    parser.add_argument("--metric", default="pr_auc")
    parser.add_argument("--tolerance", type=float, default=0.01, help="Allowed regression")
    parser.add_argument("--leaderboard", action="store_true", help="Print the leaderboard and exit")
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = _parse_args()

    if args.leaderboard:
        print_leaderboard(args.experiment, metric=args.metric)
        sys.exit(0)

    if not args.new_run_id:
        print("Error: --new-run-id is required unless --leaderboard is given.")
        sys.exit(2)

    champion = get_champion_run(args.experiment, args.metric)
    if champion is None or champion.info.run_id == args.new_run_id:
        print("No previous champion — the new run becomes the reference.")
        sys.exit(0)

    ok = should_promote(args.new_run_id, champion.info.run_id, args.metric, args.tolerance)
    print("Promotion decision: " + ("PROMOTED" if ok else "REJECTED"))
    sys.exit(0 if ok else 1)
