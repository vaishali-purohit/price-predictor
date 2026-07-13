import numpy as np
import pandas as pd
import pytest

from src.handle_missing_values import (
    DropMissingValuesStrategy,
    FillMissingValuesStrategy,
    MissingValueHandler,
)


@pytest.fixture
def sample_df():
    return pd.DataFrame(
        {
            "num_col": [1.0, np.nan, 3.0, 4.0],
            "cat_col": ["a", "b", None, "b"],
        }
    )


def test_drop_missing_values_rows(sample_df):
    handler = MissingValueHandler(DropMissingValuesStrategy(axis=0))
    result = handler.handle_missing_values(sample_df)

    assert result.isna().sum().sum() == 0
    assert len(result) == 2


def test_fill_missing_values_mean(sample_df):
    handler = MissingValueHandler(FillMissingValuesStrategy(method="mean"))
    result = handler.handle_missing_values(sample_df)

    assert result["num_col"].isna().sum() == 0
    assert result.loc[1, "num_col"] == pytest.approx((1.0 + 3.0 + 4.0) / 3)
    # non-numeric columns are untouched by the mean strategy
    assert result["cat_col"].isna().sum() == 1


def test_fill_missing_values_median(sample_df):
    handler = MissingValueHandler(FillMissingValuesStrategy(method="median"))
    result = handler.handle_missing_values(sample_df)

    assert result["num_col"].isna().sum() == 0


def test_fill_missing_values_mode(sample_df):
    handler = MissingValueHandler(FillMissingValuesStrategy(method="mode"))
    result = handler.handle_missing_values(sample_df)

    assert result.isna().sum().sum() == 0
    assert result.loc[2, "cat_col"] == "b"


def test_fill_missing_values_mode_all_nan_column_does_not_raise():
    df = pd.DataFrame({"all_nan": [np.nan, np.nan, np.nan]})
    handler = MissingValueHandler(FillMissingValuesStrategy(method="mode"))

    result = handler.handle_missing_values(df)

    # No mode exists for an all-NaN column; nothing should be filled, and it
    # must not raise IndexError on an empty `.mode()`.
    assert result["all_nan"].isna().all()


def test_fill_missing_values_constant(sample_df):
    handler = MissingValueHandler(FillMissingValuesStrategy(method="constant", fill_value=0))
    result = handler.handle_missing_values(sample_df)

    assert result.isna().sum().sum() == 0
    assert result.loc[1, "num_col"] == 0


def test_fill_missing_values_unknown_method_returns_unchanged(sample_df):
    handler = MissingValueHandler(FillMissingValuesStrategy(method="not_a_real_method"))
    result = handler.handle_missing_values(sample_df)

    assert result["num_col"].isna().sum() == 1


def test_set_strategy_switches_behavior(sample_df):
    handler = MissingValueHandler(DropMissingValuesStrategy())
    handler.set_strategy(FillMissingValuesStrategy(method="constant", fill_value=-1))
    result = handler.handle_missing_values(sample_df)

    assert len(result) == len(sample_df)
    assert result.loc[1, "num_col"] == -1
