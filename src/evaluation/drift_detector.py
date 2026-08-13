"""Data drift monitoring.

Compares a recent batch of transactions against the distribution the model was
trained on, writes an Evidently HTML report and, when an MLflow run is active,
attaches the report and a drift metric to it.

    python -m src.evaluation.drift_detector \\
        --reference data/processed/reference.csv \\
        --current   data/processed/current.csv \\
        --output    artifacts/drift_report.html

Exit code 2 means drift was detected — that is a monitoring signal, not a
failure of the script itself.
"""

import argparse
import logging
import sys
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd

from src.data.loader import AMOUNT_COL

logger = logging.getLogger(__name__)

# Fraction of drifted columns above which the run is flagged.
DRIFT_SHARE_ALERT = 0.20


def detect_drift(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    output_path: str | Path = "artifacts/drift_report.html",
    log_to_mlflow: bool = True,
) -> dict:
    """Compare two datasets column by column.

    Returns {"drift_share": float, "drifted_features": list[str]}, with
    drift_share set to None if Evidently is not installed.
    """
    try:
        from evidently import Report
        from evidently.presets import DataDriftPreset
    except ImportError:
        logger.error("evidently is not installed — cannot run drift detection.")
        return {"drift_share": None, "drifted_features": []}

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Evidently needs identical, numeric columns on both sides.
    common = [
        c
        for c in reference_df.columns
        if c in current_df.columns and pd.api.types.is_numeric_dtype(reference_df[c])
    ]
    if not common:
        raise ValueError("Reference and current datasets share no numeric columns.")

    snapshot = Report([DataDriftPreset()]).run(
        reference_data=reference_df[common],
        current_data=current_df[common],
    )
    snapshot.save_html(str(output_path))
    logger.info("Drift report written to %s", output_path)

    drift_share, drifted = _parse_snapshot(snapshot)
    logger.info(
        "Drift share %.1f%% | drifted columns: %s",
        drift_share * 100,
        ", ".join(drifted) if drifted else "none",
    )

    if log_to_mlflow:
        _log_to_mlflow(drift_share, drifted, output_path)

    return {"drift_share": drift_share, "drifted_features": drifted}


def _parse_snapshot(snapshot) -> tuple[float, list[str]]:
    """Pull the drift share and the drifted column names out of a snapshot.

    Evidently reports one ValueDrift metric per column, holding a p-value that
    is compared against the threshold stored in the metric's own config.
    """
    drift_share = 0.0
    drifted: list[str] = []

    for metric in snapshot.dict().get("metrics", []):
        config = metric.get("config", {})
        metric_type = config.get("type", "")
        value = metric.get("value")

        if metric_type.endswith("DriftedColumnsCount") and isinstance(value, dict):
            drift_share = float(value.get("share", 0.0))
        elif metric_type.endswith("ValueDrift"):
            column = config.get("column")
            threshold = config.get("threshold", 0.05)
            if column is not None and value is not None and float(value) < threshold:
                drifted.append(column)

    return drift_share, sorted(drifted)


def _log_to_mlflow(drift_share: float, drifted: list[str], report_path: Path) -> None:
    """Attach the drift results to the active run, if there is one."""
    if mlflow.active_run() is None:
        logger.debug("No active MLflow run — skipping drift logging.")
        return

    try:
        mlflow.log_metric("drift_share", drift_share)
        mlflow.log_metric("n_drifted_features", len(drifted))
        mlflow.log_artifact(str(report_path))
        if drift_share > DRIFT_SHARE_ALERT:
            alert = f"{drift_share:.1%} of columns drifted: {', '.join(drifted)}"
            mlflow.set_tag("alert", alert)
            logger.warning("Drift alert — %s", alert)
        else:
            mlflow.set_tag("alert", "none")
    except Exception as exc:
        logger.warning("Could not log drift results to MLflow: %s", exc)


def simulate_data_drift(df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Inject synthetic drift into a copy of df, for testing the monitoring.

    Two shifts are applied: Amount is inflated by 30% on a fifth of the rows,
    and 5% of V1 is blanked out to mimic an upstream feed losing a field.
    """
    rng = np.random.default_rng(seed)
    drifted = df.copy()

    n_inflated = int(len(drifted) * 0.20)
    rows = rng.choice(len(drifted), size=n_inflated, replace=False)
    drifted.iloc[rows, drifted.columns.get_loc(AMOUNT_COL)] *= 1.3
    logger.info("Inflated Amount by 30%% on %d rows", n_inflated)

    if "V1" in drifted.columns:
        n_missing = int(len(drifted) * 0.05)
        rows = rng.choice(len(drifted), size=n_missing, replace=False)
        drifted.iloc[rows, drifted.columns.get_loc("V1")] = np.nan
        logger.info("Blanked V1 on %d rows", n_missing)

    return drifted


def simulate_concept_drift(
    df: pd.DataFrame,
    amount_min: float = 300.0,
    amount_max: float = 700.0,
) -> pd.DataFrame:
    """Relabel a copy of df under a different fraud rule.

    The features stay the same and only the labels move, which is what concept
    drift looks like: fraudsters splitting large payments into mid-sized ones
    the old model was never trained to flag.
    """
    drifted = df.copy()
    drifted["Class"] = (
        (drifted[AMOUNT_COL] > amount_min) & (drifted[AMOUNT_COL] < amount_max)
    ).astype(int)
    logger.info("Relabelled under the new rule — fraud rate %.3f%%", drifted["Class"].mean() * 100)
    return drifted


def run_drift_monitoring(
    reference_path: str | Path,
    current_path: str | Path,
    output_path: str | Path = "artifacts/drift_report.html",
) -> dict:
    """Load two datasets from disk (.csv or .parquet) and compare them."""

    def _load(p: Path) -> pd.DataFrame:
        return pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)

    reference_df = _load(Path(reference_path))
    current_df = _load(Path(current_path))
    logger.info("Reference: %d rows | current: %d rows", len(reference_df), len(current_df))
    return detect_drift(reference_df, current_df, output_path=output_path)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare a recent batch against a reference set")
    parser.add_argument("--reference", required=True, help="Baseline dataset (.csv or .parquet)")
    parser.add_argument("--current", required=True, help="Recent dataset (.csv or .parquet)")
    parser.add_argument("--output", default="artifacts/drift_report.html")
    parser.add_argument(
        "--alert-threshold",
        type=float,
        default=DRIFT_SHARE_ALERT,
        help="Drifted-column share above which the command exits with code 2",
    )
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = _parse_args()
    results = run_drift_monitoring(args.reference, args.current, args.output)
    if (results.get("drift_share") or 0.0) > args.alert_threshold:
        sys.exit(2)
    sys.exit(0)
