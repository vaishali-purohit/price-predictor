import os

from steps.ab_test_step import ab_test_step
from steps.data_ingestion_step import data_ingestion_step
from steps.data_splitter_step import data_splitter_step
from steps.feature_engineering_step import feature_engineering_step
from steps.handle_missing_values_step import handle_missing_values_step
from steps.model_building_step import model_building_step
from steps.outlier_detection_step import outlier_detection_step
from zenml import Model, pipeline


@pipeline(
    model=Model(name="prices_predictor"),
)
def ab_testing_pipeline(
    champion_model_type: str = "linear_regression",
    challenger_model_type: str = "random_forest",
    alpha: float = 0.05,
):
    """Trains a champion and a challenger model on identical data splits and
    statistically compares them, so a challenger is only worth promoting when
    it beats the champion by more than noise.
    """

    raw_data = data_ingestion_step(file_path=os.path.join("data", "archive.zip"))

    filled_data = handle_missing_values_step(raw_data)

    engineered_data = feature_engineering_step(
        filled_data, strategy="log", features=["Gr Liv Area", "SalePrice"]
    )

    clean_data = outlier_detection_step(engineered_data, column_name="SalePrice")

    X_train, X_test, y_train, y_test = data_splitter_step(clean_data, target_column="SalePrice")

    champion_model = model_building_step(
        X_train=X_train, y_train=y_train, model_type=champion_model_type, id="champion_model_building_step"
    )
    challenger_model = model_building_step(
        X_train=X_train, y_train=y_train, model_type=challenger_model_type, id="challenger_model_building_step"
    )

    champion_metrics, challenger_metrics, p_value, is_significant, winner = ab_test_step(
        champion_model=champion_model,
        challenger_model=challenger_model,
        X_test=X_test,
        y_test=y_test,
        alpha=alpha,
    )

    return winner


if __name__ == "__main__":
    run = ab_testing_pipeline()
