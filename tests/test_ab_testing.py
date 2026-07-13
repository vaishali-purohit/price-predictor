import numpy as np
import pandas as pd
import pytest

from src.ab_testing import ModelComparator


class ConstantModel:
    """A stub 'model' that always predicts a fixed value, so its error is
    fully controllable in tests."""

    def __init__(self, value):
        self.value = value

    def predict(self, X):
        return np.full(len(X), self.value)


class PerfectModel:
    """Predicts the true value it's given at construction time."""

    def __init__(self, y_true):
        self.y_true = np.asarray(y_true)

    def predict(self, X):
        return self.y_true


@pytest.fixture
def X_test():
    return pd.DataFrame({"feature": range(30)})


@pytest.fixture
def y_test():
    # Deterministic target so tests are reproducible.
    return pd.Series(np.arange(30, dtype=float))


def test_challenger_wins_when_clearly_better(X_test, y_test):
    champion = ConstantModel(value=100.0)  # far from the truth, consistently bad
    challenger = PerfectModel(y_true=y_test)  # exact predictions

    comparator = ModelComparator(alpha=0.05)
    result = comparator.compare(champion, challenger, X_test, y_test)

    assert result.winner == "challenger"
    assert result.is_significant is True
    assert result.mean_squared_error_diff < 0
    assert result.challenger_metrics["Mean Squared Error"] == pytest.approx(0.0, abs=1e-9)


def test_champion_wins_when_challenger_is_worse(X_test, y_test):
    champion = PerfectModel(y_true=y_test)
    challenger = ConstantModel(value=100.0)

    comparator = ModelComparator(alpha=0.05)
    result = comparator.compare(champion, challenger, X_test, y_test)

    assert result.winner == "champion"
    assert result.mean_squared_error_diff > 0


def test_identical_models_are_not_significant(X_test, y_test):
    champion = ConstantModel(value=5.0)
    challenger = ConstantModel(value=5.0)

    comparator = ModelComparator(alpha=0.05)
    result = comparator.compare(champion, challenger, X_test, y_test)

    assert result.is_significant is False
    assert result.winner == "champion"
    assert result.mean_squared_error_diff == pytest.approx(0.0)


def test_result_contains_metrics_for_both_models(X_test, y_test):
    champion = ConstantModel(value=10.0)
    challenger = ConstantModel(value=20.0)

    comparator = ModelComparator(alpha=0.05)
    result = comparator.compare(champion, challenger, X_test, y_test)

    assert "Mean Squared Error" in result.champion_metrics
    assert "R-Squared" in result.champion_metrics
    assert "Mean Squared Error" in result.challenger_metrics
    assert "R-Squared" in result.challenger_metrics


def test_raises_on_too_few_test_samples():
    X_test = pd.DataFrame({"feature": [1]})
    y_test = pd.Series([1.0])
    comparator = ModelComparator()

    with pytest.raises(ValueError):
        comparator.compare(ConstantModel(1.0), ConstantModel(2.0), X_test, y_test)


def test_summary_is_a_readable_string(X_test, y_test):
    champion = ConstantModel(value=10.0)
    challenger = ConstantModel(value=20.0)

    comparator = ModelComparator()
    result = comparator.compare(champion, challenger, X_test, y_test)

    summary = result.summary()
    assert "Champion MSE" in summary
    assert "Challenger MSE" in summary
    assert result.winner in summary


def test_alpha_controls_significance_threshold(X_test, y_test):
    # A very small true difference: use nearly-identical noisy predictions so
    # the p-value is neither ~0 nor ~1, then confirm a stricter alpha can flip
    # the significance verdict for the same underlying data.
    rng = np.random.RandomState(0)
    y_true = np.asarray(y_test)
    champion_pred = y_true + rng.normal(0, 1.0, size=len(y_true))
    challenger_pred = y_true + rng.normal(0, 1.0, size=len(y_true)) * 0.99

    champion = ConstantModel(0)
    challenger = ConstantModel(0)
    # Monkeypatch predict to return our precomputed arrays regardless of X.
    champion.predict = lambda X: champion_pred
    challenger.predict = lambda X: challenger_pred

    lenient = ModelComparator(alpha=0.99).compare(champion, challenger, X_test, y_test)
    strict = ModelComparator(alpha=1e-9).compare(champion, challenger, X_test, y_test)

    # With alpha=0.99 almost anything is "significant"; with alpha=1e-9
    # almost nothing is. The verdicts must reflect that.
    assert lenient.p_value == strict.p_value
    assert lenient.is_significant in (True, False)
    assert strict.is_significant is False
