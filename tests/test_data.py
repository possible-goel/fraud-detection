"""Tests for the loader and the data quality gate."""

import pandas as pd
import pytest

from src.data.loader import TARGET_COL, get_feature_names, get_target_name, load_raw_data
from src.data.quality_gate import DataQualityGate, QualityConfig, run_quality_gate
from tests.conftest import make_transactions


@pytest.fixture
def csv_path(tmp_path, transactions):
    path = tmp_path / "creditcard.csv"
    transactions.to_csv(path, index=False)
    return path


@pytest.fixture
def lenient_config():
    """Same rules as production, scaled down to the size of the test frame."""
    return QualityConfig(min_rows=500, fraud_rate_min=0.0001, fraud_rate_max=0.05)


class TestLoader:
    def test_expects_thirty_features(self):
        assert len(get_feature_names()) == 30

    def test_target_name(self):
        assert get_target_name() == "Class"

    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_raw_data(tmp_path / "nope.csv")

    def test_missing_columns_raise(self, tmp_path):
        bad = tmp_path / "bad.csv"
        bad.write_text("A,B,C\n1,2,3\n")
        with pytest.raises(ValueError, match="Missing columns"):
            load_raw_data(bad)

    def test_roundtrip_preserves_schema(self, csv_path, transactions):
        df = load_raw_data(csv_path)
        assert df[TARGET_COL].dtype == int
        assert len(df) == len(transactions)

    def test_extra_columns_are_tolerated(self, tmp_path, transactions):
        path = tmp_path / "extra.csv"
        transactions.assign(Merchant="acme").to_csv(path, index=False)
        assert "Merchant" in load_raw_data(path).columns


class TestQualityGate:
    def test_clean_data_passes(self, transactions, lenient_config):
        report = DataQualityGate(lenient_config).run(transactions)
        assert report.passed, report.violations

    def test_blocks_on_missing_values(self, transactions, lenient_config):
        df = transactions.copy()
        df.loc[: int(len(df) * 0.10), TARGET_COL] = None
        report = DataQualityGate(lenient_config).run(df)
        assert not report.passed
        assert any("missing" in v.lower() for v in report.violations)

    def test_blocks_on_low_volume(self, transactions):
        report = DataQualityGate(QualityConfig(min_rows=10_000)).run(transactions)
        assert not report.passed
        assert any("rows" in v.lower() for v in report.violations)

    def test_blocks_on_negative_amount(self, transactions, lenient_config):
        df = transactions.copy()
        df.loc[0, "Amount"] = -1.0
        report = DataQualityGate(lenient_config).run(df)
        assert not report.passed
        assert any("negative" in v.lower() for v in report.violations)

    def test_blocks_on_too_many_duplicates(self, transactions, lenient_config):
        df = pd.concat([transactions, transactions.head(200)], ignore_index=True)
        report = DataQualityGate(lenient_config).run(df)
        assert not report.passed
        assert any("duplicate" in v.lower() for v in report.violations)

    def test_warns_but_passes_on_few_duplicates(self, transactions, lenient_config):
        df = pd.concat([transactions, transactions.head(5)], ignore_index=True)
        report = DataQualityGate(lenient_config).run(df)
        assert report.passed
        assert any("duplicate" in w.lower() for w in report.warnings)

    def test_unexpected_fraud_rate_only_warns(self, lenient_config):
        df = make_transactions(n=1000, fraud_rate=0.30, seed=1)
        report = DataQualityGate(lenient_config).run(df)
        assert report.passed
        assert any("fraud rate" in w.lower() for w in report.warnings)

    def test_summary_mentions_the_outcome(self, transactions, lenient_config):
        summary = DataQualityGate(lenient_config).run(transactions).summary()
        assert "Data Quality Report" in summary

    def test_run_quality_gate_reads_from_disk(self, csv_path, lenient_config):
        assert run_quality_gate(csv_path, lenient_config).passed
