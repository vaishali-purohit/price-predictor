import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

from src.model_evaluator import ModelEvaluator, RegressionModelEvaluationStrategy


@pytest.fixture
def fitted_model_and_data():
    X = pd.DataFrame({"x": range(20)})
    y = pd.Series([2 * v + 1 for v in range(20)], dtype=float)
    model = LinearRegression().fit(X, y)
    return model, X, y


def test_evaluate_returns_expected_keys(fitted_model_and_data):
    model, X, y = fitted_model_and_data
    evaluator = ModelEvaluator(strategy=RegressionModelEvaluationStrategy())

    metrics = evaluator.evaluate(model, X, y)

    assert set(metrics.keys()) == {"Mean Squared Error", "R-Squared"}


def test_evaluate_perfect_fit_gives_near_zero_mse_and_r2_one(fitted_model_and_data):
    model, X, y = fitted_model_and_data
    evaluator = ModelEvaluator(strategy=RegressionModelEvaluationStrategy())

    metrics = evaluator.evaluate(model, X, y)

    assert metrics["Mean Squared Error"] == pytest.approx(0.0, abs=1e-6)
    assert metrics["R-Squared"] == pytest.approx(1.0, abs=1e-6)


def test_evaluate_detects_poor_fit():
    X = pd.DataFrame({"x": range(20)})
    y_true = pd.Series(np.random.RandomState(0).normal(size=20))

    class ConstantModel:
        def predict(self, X):
            return np.zeros(len(X))

    evaluator = ModelEvaluator(strategy=RegressionModelEvaluationStrategy())
    metrics = evaluator.evaluate(ConstantModel(), X, y_true)

    assert metrics["R-Squared"] < 1.0
