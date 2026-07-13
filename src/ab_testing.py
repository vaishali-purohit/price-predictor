import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import mean_squared_error, r2_score

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")


@dataclass
class ABTestResult:
    """Outcome of comparing a challenger model against a champion model."""

    champion_metrics: dict
    challenger_metrics: dict
    mean_squared_error_diff: float  # challenger MSE - champion MSE; negative means challenger is better
    p_value: float
    is_significant: bool
    winner: str  # "challenger" or "champion"

    def summary(self) -> str:
        return (
            f"Champion MSE={self.champion_metrics['Mean Squared Error']:.6f} "
            f"(R2={self.champion_metrics['R-Squared']:.4f}), "
            f"Challenger MSE={self.challenger_metrics['Mean Squared Error']:.6f} "
            f"(R2={self.challenger_metrics['R-Squared']:.4f}), "
            f"diff={self.mean_squared_error_diff:.6f}, p={self.p_value:.4f}, "
            f"significant={self.is_significant}, winner={self.winner}"
        )


class ModelComparator:
    """Compares a champion model against a challenger model on the same held-out
    test set.

    Rather than just comparing aggregate MSE (which can differ by chance on
    any single test split), this runs a paired t-test on each model's
    per-sample squared errors. Because both models are scored on the exact
    same rows, the paired test controls for row-level difficulty and tells us
    whether the challenger's improvement (or regression) is likely to hold up,
    not just an artifact of this particular split.
    """

    def __init__(self, alpha: float = 0.05):
        """
        Parameters:
        alpha (float): Significance threshold for the paired t-test. A
            challenger is only declared the winner if its MSE is lower AND
            the p-value is below this threshold.
        """
        self.alpha = alpha

    def compare(self, champion, challenger, X_test: pd.DataFrame, y_test: pd.Series) -> ABTestResult:
        """
        Parameters:
        champion: A fitted model/pipeline exposing .predict(X).
        challenger: A fitted model/pipeline exposing .predict(X), evaluated
            on the same test set as the champion.
        X_test (pd.DataFrame): Held-out test features shared by both models.
        y_test (pd.Series): Held-out test targets.

        Returns:
        ABTestResult: metrics for both models plus the statistical verdict.
        """
        if len(X_test) < 2:
            raise ValueError(
                "A/B comparison requires at least 2 test samples to run a paired t-test, "
                f"got {len(X_test)}."
            )

        y_true = np.asarray(y_test)
        champion_pred = np.asarray(champion.predict(X_test))
        challenger_pred = np.asarray(challenger.predict(X_test))

        champion_sq_err = (y_true - champion_pred) ** 2
        challenger_sq_err = (y_true - challenger_pred) ** 2

        champion_metrics = self._metrics(y_true, champion_pred)
        challenger_metrics = self._metrics(y_true, challenger_pred)

        # Paired t-test: are the two models' per-sample squared errors
        # different on the same test points?
        _, p_value = stats.ttest_rel(challenger_sq_err, champion_sq_err)
        p_value = float(p_value) if not np.isnan(p_value) else 1.0

        mse_diff = (
            challenger_metrics["Mean Squared Error"] - champion_metrics["Mean Squared Error"]
        )
        is_significant = p_value < self.alpha
        winner = "challenger" if (is_significant and mse_diff < 0) else "champion"

        result = ABTestResult(
            champion_metrics=champion_metrics,
            challenger_metrics=challenger_metrics,
            mean_squared_error_diff=mse_diff,
            p_value=p_value,
            is_significant=is_significant,
            winner=winner,
        )
        logging.info(result.summary())
        return result

    @staticmethod
    def _metrics(y_true, y_pred) -> dict:
        return {
            "Mean Squared Error": mean_squared_error(y_true, y_pred),
            "R-Squared": r2_score(y_true, y_pred),
        }
