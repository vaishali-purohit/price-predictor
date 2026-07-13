import logging
from typing import Annotated, Tuple

import pandas as pd
from sklearn.pipeline import Pipeline
from src.ab_testing import ModelComparator
from zenml import step


@step(enable_cache=False)
def ab_test_step(
    champion_model: Pipeline,
    challenger_model: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    alpha: float = 0.05,
) -> Tuple[
    Annotated[dict, "champion_metrics"],
    Annotated[dict, "challenger_metrics"],
    Annotated[float, "p_value"],
    Annotated[bool, "is_significant"],
    Annotated[str, "winner"],
]:
    """Compares a champion and challenger pipeline on the same test set and
    reports which one wins, backed by a paired significance test rather than
    a raw metric comparison.

    Parameters:
    champion_model (Pipeline): The currently deployed/trained model.
    challenger_model (Pipeline): The candidate model to compare against it.
    X_test (pd.DataFrame): Held-out test features shared by both models.
    y_test (pd.Series): Held-out test targets.
    alpha (float): Significance threshold for declaring the challenger a winner.

    Returns:
    Tuple of champion metrics, challenger metrics, p-value, whether the
    difference is statistically significant, and the winner ("champion" or
    "challenger").
    """
    if not isinstance(X_test, pd.DataFrame):
        raise TypeError("X_test must be a pandas DataFrame.")
    if not isinstance(y_test, pd.Series):
        raise TypeError("y_test must be a pandas Series.")

    comparator = ModelComparator(alpha=alpha)
    result = comparator.compare(champion_model, challenger_model, X_test, y_test)

    logging.info(result.summary())

    return (
        result.champion_metrics,
        result.challenger_metrics,
        result.p_value,
        result.is_significant,
        result.winner,
    )
