import pandas as pd
import pytest

from src.data_splitter import DataSplitter, SimpleTrainTestSplitStrategy


@pytest.fixture
def sample_df():
    return pd.DataFrame(
        {
            "feature_a": range(100),
            "feature_b": range(100, 200),
            "target": range(200, 300),
        }
    )


def test_split_produces_expected_sizes(sample_df):
    splitter = DataSplitter(SimpleTrainTestSplitStrategy(test_size=0.2, random_state=42))
    X_train, X_test, y_train, y_test = splitter.split(sample_df, target_column="target")

    assert len(X_train) == 80
    assert len(X_test) == 20
    assert len(y_train) == 80
    assert len(y_test) == 20


def test_split_drops_target_from_features(sample_df):
    splitter = DataSplitter(SimpleTrainTestSplitStrategy())
    X_train, X_test, _, _ = splitter.split(sample_df, target_column="target")

    assert "target" not in X_train.columns
    assert "target" not in X_test.columns


def test_split_is_deterministic_with_fixed_random_state(sample_df):
    splitter = DataSplitter(SimpleTrainTestSplitStrategy(random_state=7))
    X_train_1, X_test_1, y_train_1, y_test_1 = splitter.split(sample_df, target_column="target")

    splitter2 = DataSplitter(SimpleTrainTestSplitStrategy(random_state=7))
    X_train_2, X_test_2, y_train_2, y_test_2 = splitter2.split(sample_df, target_column="target")

    pd.testing.assert_frame_equal(X_train_1, X_train_2)
    pd.testing.assert_series_equal(y_test_1, y_test_2)


def test_split_train_and_test_do_not_overlap(sample_df):
    splitter = DataSplitter(SimpleTrainTestSplitStrategy())
    X_train, X_test, _, _ = splitter.split(sample_df, target_column="target")

    assert set(X_train.index).isdisjoint(set(X_test.index))


def test_set_strategy_switches_behavior(sample_df):
    splitter = DataSplitter(SimpleTrainTestSplitStrategy(test_size=0.2))
    splitter.set_strategy(SimpleTrainTestSplitStrategy(test_size=0.5))
    X_train, X_test, _, _ = splitter.split(sample_df, target_column="target")

    assert len(X_test) == 50
