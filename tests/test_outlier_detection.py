import numpy as np
import pandas as pd
import pytest

from src.outlier_detection import IQROutlierDetection, OutlierDetector, ZScoreOutlierDetection


@pytest.fixture
def df_with_outlier():
    # 20 normal points plus one extreme outlier in "value"
    values = list(range(1, 21)) + [10_000]
    return pd.DataFrame({"value": values})


def test_zscore_detects_outlier(df_with_outlier):
    detector = OutlierDetector(ZScoreOutlierDetection(threshold=3))
    outliers = detector.detect_outliers(df_with_outlier)

    assert outliers["value"].iloc[-1] == True  # noqa: E712
    assert outliers["value"].iloc[:-1].sum() == 0


def test_zscore_handle_outliers_remove(df_with_outlier):
    detector = OutlierDetector(ZScoreOutlierDetection(threshold=3))
    cleaned = detector.handle_outliers(df_with_outlier, method="remove")

    assert 10_000 not in cleaned["value"].values
    assert len(cleaned) == 20


def test_zscore_handle_outliers_cap(df_with_outlier):
    detector = OutlierDetector(ZScoreOutlierDetection(threshold=3))
    cleaned = detector.handle_outliers(df_with_outlier, method="cap")

    assert cleaned["value"].max() < 10_000


def test_handle_outliers_unknown_method_returns_original(df_with_outlier):
    detector = OutlierDetector(ZScoreOutlierDetection(threshold=3))
    result = detector.handle_outliers(df_with_outlier, method="not_a_method")

    pd.testing.assert_frame_equal(result, df_with_outlier)


def test_iqr_detects_outlier(df_with_outlier):
    detector = OutlierDetector(IQROutlierDetection())
    outliers = detector.detect_outliers(df_with_outlier)

    assert outliers["value"].iloc[-1] == True  # noqa: E712


def test_set_strategy_switches_behavior(df_with_outlier):
    detector = OutlierDetector(ZScoreOutlierDetection(threshold=3))
    detector.set_strategy(IQROutlierDetection())
    outliers = detector.detect_outliers(df_with_outlier)

    assert outliers["value"].iloc[-1] == True  # noqa: E712
