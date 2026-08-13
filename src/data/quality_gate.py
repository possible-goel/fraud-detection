"""Data quality gate.

Runs a handful of sanity checks on the raw CSV before anything is trained on
it. Violations block the pipeline; warnings are recorded but let it continue.

    python -m src.data.quality_gate --data data/raw/creditcard.csv
"""

import argparse
import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from .loader import AMOUNT_COL, PCA_FEATURES, TARGET_COL, TIME_COL, load_raw_data

logger = logging.getLogger(__name__)

# Columns the model cannot work without.
CRITICAL_COLUMNS = [TARGET_COL, AMOUNT_COL] + PCA_FEATURES


@dataclass
class QualityConfig:
    """Thresholds used by the checks below."""

    max_missing_rate: float = 0.05
    min_rows: int = 100_000
    max_amount: float = 100_000.0
    fraud_rate_min: float = 0.001
    fraud_rate_max: float = 0.005
    max_duplicate_rate: float = 0.01


@dataclass
class QualityReport:
    """Violations and warnings collected during a gate run."""

    violations: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.violations

    def add_violation(self, msg: str) -> None:
        logger.error("[quality gate] VIOLATION: %s", msg)
        self.violations.append(msg)

    def add_warning(self, msg: str) -> None:
        logger.warning("[quality gate] warning: %s", msg)
        self.warnings.append(msg)

    def summary(self) -> str:
        lines = ["=== Data Quality Report ==="]
        if self.passed:
            lines.append("All quality checks passed.")
        else:
            lines.append(f"{len(self.violations)} violation(s) — pipeline blocked:")
            lines.extend(f"  - {v}" for v in self.violations)
        if self.warnings:
            lines.append(f"{len(self.warnings)} warning(s):")
            lines.extend(f"  - {w}" for w in self.warnings)
        return "\n".join(lines)


class DataQualityGate:
    """Applies every check to a DataFrame and returns a QualityReport."""

    def __init__(self, config: QualityConfig | None = None):
        self.config = config or QualityConfig()

    def run(self, df: pd.DataFrame) -> QualityReport:
        report = QualityReport()
        self._check_volume(df, report)
        self._check_missing_values(df, report)
        self._check_duplicates(df, report)
        self._check_class_distribution(df, report)
        self._check_amount_outliers(df, report)
        self._check_negative_values(df, report)
        logger.info("\n%s", report.summary())
        return report

    def _check_volume(self, df: pd.DataFrame, report: QualityReport) -> None:
        if len(df) < self.config.min_rows:
            report.add_violation(
                f"Dataset has {len(df):,} rows, expected at least {self.config.min_rows:,}."
            )

    def _check_missing_values(self, df: pd.DataFrame, report: QualityReport) -> None:
        for col in CRITICAL_COLUMNS:
            if col not in df.columns:
                continue
            missing_rate = df[col].isna().mean()
            if missing_rate > self.config.max_missing_rate:
                report.add_violation(
                    f"Column '{col}' is {missing_rate:.1%} missing "
                    f"(limit {self.config.max_missing_rate:.0%})."
                )
            elif missing_rate > 0:
                report.add_warning(f"Column '{col}' is {missing_rate:.2%} missing.")

    def _check_duplicates(self, df: pd.DataFrame, report: QualityReport) -> None:
        dup_rate = df.duplicated().mean()
        if dup_rate > self.config.max_duplicate_rate:
            report.add_violation(
                f"Duplicate rows are {dup_rate:.1%} of the dataset "
                f"(limit {self.config.max_duplicate_rate:.0%})."
            )
        elif dup_rate > 0:
            report.add_warning(f"Dataset contains {int(dup_rate * len(df))} duplicate rows.")

    def _check_class_distribution(self, df: pd.DataFrame, report: QualityReport) -> None:
        if TARGET_COL not in df.columns:
            return
        fraud_rate = df[TARGET_COL].mean()
        if not self.config.fraud_rate_min <= fraud_rate <= self.config.fraud_rate_max:
            report.add_warning(
                f"Fraud rate {fraud_rate:.3%} is outside the expected range "
                f"[{self.config.fraud_rate_min:.3%}, {self.config.fraud_rate_max:.3%}] — "
                "the label distribution may have shifted."
            )

    def _check_amount_outliers(self, df: pd.DataFrame, report: QualityReport) -> None:
        if AMOUNT_COL not in df.columns:
            return
        max_val = df[AMOUNT_COL].max()
        if max_val > self.config.max_amount:
            report.add_warning(
                f"Largest Amount is {max_val:,.2f} (cap {self.config.max_amount:,.0f})."
            )

    def _check_negative_values(self, df: pd.DataFrame, report: QualityReport) -> None:
        for col in (AMOUNT_COL, TIME_COL):
            if col not in df.columns:
                continue
            neg_count = int((df[col] < 0).sum())
            if neg_count:
                report.add_violation(f"Column '{col}' contains {neg_count} negative value(s).")


def run_quality_gate(data_path: str | Path, config: QualityConfig | None = None) -> QualityReport:
    """Load the CSV at data_path and run the gate over it."""
    df = load_raw_data(data_path)
    return DataQualityGate(config).run(df)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the data quality gate on a raw CSV")
    parser.add_argument("--data", default="data/raw/creditcard.csv", help="Path to the raw CSV")
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    report = run_quality_gate(_parse_args().data)
    sys.exit(0 if report.passed else 1)
