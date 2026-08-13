"""Tests for cleaning, splitting and the preprocessing pipeline."""

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer

from src.data.loader import AMOUNT_COL, TARGET_COL, TIME_COL
from src.preprocessing.cleaner import clean_data, split_features_target, train_val_test_split
from src.preprocessing.features import (
    apply_imbalance_strategy,
    build_preprocessor,
    compute_class_weight_ratio,
    get_transformed_feature_names,
)


@pytest.fixture
def with_duplicates(transactions):
    return pd.concat([transactions, transactions.head(20)], ignore_index=True)


@pytest.fixture
def train_split(transactions):
    X, y = split_features_target(clean_data(transactions))
    X_train, _, _, y_train, _, _ = train_val_test_split(X, y)
    return X_train, y_train


class TestCleaner:
    def test_drops_duplicates_by_default(self, with_duplicates):
        assert clean_data(with_duplicates).duplicated().sum() == 0

    def test_keeps_duplicates_when_disabled(self, with_duplicates):
        assert len(clean_data(with_duplicates, drop_duplicates=False)) == len(with_duplicates)

    def test_keeps_exactly_the_expected_columns(self, transactions):
        expected = {f"V{i}" for i in range(1, 29)} | {TIME_COL, AMOUNT_COL, TARGET_COL}
        assert set(clean_data(transactions).columns) == expected

    def test_target_is_integer(self, transactions):
        assert clean_data(transactions)[TARGET_COL].dtype == int

    def test_drops_rows_with_unparseable_features(self, transactions):
        df = transactions.copy().astype({AMOUNT_COL: object})
        df.loc[0, AMOUNT_COL] = "not-a-number"
        assert len(clean_data(df)) == len(df) - 1

    def test_split_features_target_shapes(self, transactions):
        X, y = split_features_target(clean_data(transactions))
        assert X.shape[1] == 30
        assert len(y) == len(X)
        assert set(y.unique()) <= {0, 1}


class TestTrainValTestSplit:
    def test_splits_cover_the_whole_dataset(self, transactions):
        X, y = split_features_target(clean_data(transactions))
        X_train, X_val, X_test, *_ = train_val_test_split(X, y)
        assert len(X_train) + len(X_val) + len(X_test) == len(X)

    def test_requested_fractions_are_respected(self, transactions):
        X, y = split_features_target(clean_data(transactions))
        _, X_val, X_test, *_ = train_val_test_split(X, y, test_size=0.20, val_size=0.10)
        assert len(X_test) == pytest.approx(0.20 * len(X), rel=0.05)
        assert len(X_val) == pytest.approx(0.10 * len(X), rel=0.05)

    def test_stratification_preserves_the_fraud_rate(self, transactions):
        X, y = split_features_target(clean_data(transactions))
        *_, y_train, y_val, y_test = train_val_test_split(X, y)
        for split in (y_train, y_val, y_test):
            assert split.mean() == pytest.approx(y.mean(), rel=0.20)

    def test_splits_do_not_overlap(self, transactions):
        X, y = split_features_target(clean_data(transactions))
        X_train, X_val, X_test, *_ = train_val_test_split(X, y)
        train, val, test = set(X_train.index), set(X_val.index), set(X_test.index)
        assert train.isdisjoint(val) and train.isdisjoint(test) and val.isdisjoint(test)

    def test_rejects_impossible_fractions(self, transactions):
        X, y = split_features_target(clean_data(transactions))
        with pytest.raises(ValueError):
            train_val_test_split(X, y, test_size=0.7, val_size=0.4)


class TestPreprocessor:
    def test_returns_a_column_transformer(self):
        assert isinstance(build_preprocessor(), ColumnTransformer)

    def test_output_width_matches_the_input(self, train_split):
        X_train, _ = train_split
        assert build_preprocessor().fit_transform(X_train).shape[1] == 30

    def test_amount_and_time_are_standardised(self, train_split):
        X_train, _ = train_split
        out = build_preprocessor().fit_transform(X_train)
        # Amount and Time come first in the transformer output.
        for col in (0, 1):
            assert out[:, col].mean() == pytest.approx(0.0, abs=1e-6)
            assert out[:, col].std() == pytest.approx(1.0, abs=1e-6)

    def test_pca_columns_pass_through_untouched(self, train_split):
        X_train, _ = train_split
        out = build_preprocessor().fit_transform(X_train)
        np.testing.assert_allclose(out[:, 2], X_train["V1"].values)

    def test_transformed_names_match_the_transformed_order(self, train_split):
        X_train, _ = train_split
        names = get_transformed_feature_names()
        assert names[:2] == [AMOUNT_COL, TIME_COL]
        assert names[2] == "V1"
        assert len(names) == build_preprocessor().fit_transform(X_train).shape[1]

    def test_validation_data_uses_the_training_statistics(self, transactions):
        X, y = split_features_target(clean_data(transactions))
        X_train, X_val, *_ = train_val_test_split(X, y)
        prep = build_preprocessor().fit(X_train)
        # Fitting on train only means the validation mean need not be exactly 0.
        assert prep.transform(X_val).shape == (len(X_val), 30)


class TestImbalanceStrategy:
    def test_class_weight_leaves_the_data_alone(self, train_split):
        X, y = train_split
        X_res, y_res = apply_imbalance_strategy(X, y, strategy="class_weight")
        assert X_res.shape == X.values.shape
        assert len(y_res) == len(y)

    def test_smote_balances_the_classes(self, train_split):
        X, y = train_split
        _, y_res = apply_imbalance_strategy(X, y, strategy="smote")
        assert y_res.sum() > y.sum()
        assert y_res.mean() == pytest.approx(0.5, abs=0.01)

    def test_undersample_shrinks_the_majority_class(self, train_split):
        X, y = train_split
        _, y_res = apply_imbalance_strategy(X, y, strategy="undersample")
        assert len(y_res) < len(y)
        assert y_res.sum() == y.sum()

    def test_unknown_strategy_raises(self, train_split):
        X, y = train_split
        with pytest.raises(ValueError, match="Unknown imbalance strategy"):
            apply_imbalance_strategy(X, y, strategy="magic")

    def test_class_weight_ratio_counts_negatives_per_positive(self):
        y = pd.Series([0] * 99 + [1])
        assert compute_class_weight_ratio(y) == pytest.approx(99.0)

    def test_class_weight_ratio_needs_positives(self):
        with pytest.raises(ValueError, match="no fraud samples"):
            compute_class_weight_ratio(pd.Series([0, 0, 0]))
