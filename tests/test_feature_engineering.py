import numpy as np
import pandas as pd
import pytest

from src.feature_engineering import (
    FeatureEngineer,
    LogTransformation,
    MinMaxScaling,
    OneHotEncoding,
    StandardScaling,
)


@pytest.fixture
def sample_df():
    return pd.DataFrame(
        {
            "area": [100.0, 200.0, 300.0, 400.0],
            "price": [1000.0, 2000.0, 3000.0, 4000.0],
            "neighborhood": ["A", "B", "A", "C"],
        }
    )


def test_log_transformation(sample_df):
    engineer = FeatureEngineer(LogTransformation(features=["area", "price"]))
    result = engineer.apply_feature_engineering(sample_df)

    np.testing.assert_allclose(result["area"], np.log1p(sample_df["area"]))
    np.testing.assert_allclose(result["price"], np.log1p(sample_df["price"]))
    # Untouched columns are preserved
    assert list(result["neighborhood"]) == list(sample_df["neighborhood"])


def test_log_transformation_handles_zero_without_error():
    df = pd.DataFrame({"value": [0.0, 1.0, 2.0]})
    engineer = FeatureEngineer(LogTransformation(features=["value"]))
    result = engineer.apply_feature_engineering(df)

    assert result["value"].iloc[0] == np.log1p(0.0)


def test_standard_scaling_produces_zero_mean_unit_variance(sample_df):
    engineer = FeatureEngineer(StandardScaling(features=["area", "price"]))
    result = engineer.apply_feature_engineering(sample_df)

    assert result["area"].mean() == pytest.approx(0.0, abs=1e-9)
    assert result["area"].std(ddof=0) == pytest.approx(1.0, abs=1e-9)


def test_minmax_scaling_bounds_values_in_target_range(sample_df):
    engineer = FeatureEngineer(MinMaxScaling(features=["area", "price"], feature_range=(0, 1)))
    result = engineer.apply_feature_engineering(sample_df)

    assert result["area"].min() == pytest.approx(0.0)
    assert result["area"].max() == pytest.approx(1.0)


def test_onehot_encoding_replaces_categorical_column_with_binary_columns(sample_df):
    engineer = FeatureEngineer(OneHotEncoding(features=["neighborhood"]))
    result = engineer.apply_feature_engineering(sample_df)

    assert "neighborhood" not in result.columns
    # drop="first" means 3 categories become 2 dummy columns
    encoded_cols = [c for c in result.columns if c.startswith("neighborhood_")]
    assert len(encoded_cols) == 2
    assert len(result) == len(sample_df)


def test_set_strategy_switches_behavior(sample_df):
    engineer = FeatureEngineer(LogTransformation(features=["area"]))
    engineer.set_strategy(MinMaxScaling(features=["area"]))
    result = engineer.apply_feature_engineering(sample_df)

    assert result["area"].max() == pytest.approx(1.0)
