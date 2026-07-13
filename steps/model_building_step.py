import logging
from typing import Annotated

import mlflow
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from zenml import ArtifactConfig, Model, step
from zenml.client import Client

# Regressors available to model_building_step, keyed by the `model_type`
# argument. Used both for normal training and for building an A/B testing
# challenger that differs from the champion.
REGRESSOR_FACTORIES = {
    "linear_regression": lambda: LinearRegression(),
    "ridge": lambda: Ridge(),
    "random_forest": lambda: RandomForestRegressor(n_estimators=100, random_state=42),
}

# Get the active experiment tracker from the ZenML stack
experiment_tracker = Client().active_stack.experiment_tracker
if experiment_tracker is None:
    raise RuntimeError(
        "No experiment tracker is registered on the active ZenML stack. "
        "Register one (e.g. `zenml experiment-tracker register mlflow_tracker "
        "--flavor=mlflow`) and add it to the active stack before running this pipeline."
    )

MODEL_NAME = "prices_predictor"

model = Model(
    name=MODEL_NAME,
    version=None,
    license="Apache 2.0",
    description="Price prediction model for houses.",
)


@step(enable_cache=False, experiment_tracker=experiment_tracker.name, model=model)
def model_building_step(
    X_train: pd.DataFrame, y_train: pd.Series, model_type: str = "linear_regression"
) -> Annotated[Pipeline, ArtifactConfig(name="sklearn_pipeline", is_model_artifact=True)]:
    """
    Builds and trains a regression model using scikit-learn wrapped in a pipeline.

    Parameters:
    X_train (pd.DataFrame): The training data features.
    y_train (pd.Series): The training data labels/target.
    model_type (str): Which regressor to train — one of "linear_regression"
        (default), "ridge", or "random_forest". Used to build an A/B testing
        challenger that differs from the champion algorithm.

    Returns:
    Pipeline: The trained scikit-learn pipeline including preprocessing and the model.
    """
    # Ensure the inputs are of the correct type
    if not isinstance(X_train, pd.DataFrame):
        raise TypeError("X_train must be a pandas DataFrame.")
    if not isinstance(y_train, pd.Series):
        raise TypeError("y_train must be a pandas Series.")
    if model_type not in REGRESSOR_FACTORIES:
        raise ValueError(
            f"Unsupported model_type: {model_type!r}. "
            f"Choose one of {list(REGRESSOR_FACTORIES)}."
        )

    # Identify categorical and numerical columns
    categorical_cols = X_train.select_dtypes(include=["object", "category"]).columns
    numerical_cols = X_train.select_dtypes(exclude=["object", "category"]).columns

    logging.info(f"Categorical columns: {categorical_cols.tolist()}")
    logging.info(f"Numerical columns: {numerical_cols.tolist()}")

    # Define preprocessing for categorical and numerical features
    numerical_transformer = SimpleImputer(strategy="mean")
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    # Bundle preprocessing for numerical and categorical data
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numerical_transformer, numerical_cols),
            ("cat", categorical_transformer, categorical_cols),
        ]
    )

    # Define the model training pipeline
    regressor = REGRESSOR_FACTORIES[model_type]()
    pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("model", regressor)])

    # ZenML's mlflow experiment tracker manages the run lifecycle for this step
    # (via the `experiment_tracker=` argument on @step), so we only need to
    # enable autologging here rather than starting/ending our own run.
    try:
        mlflow.sklearn.autolog()

        logging.info(f"Building and training the {model_type} model.")
        pipeline.fit(X_train, y_train)
        logging.info("Model training completed.")

        # autolog() only records params/metrics/estimator.html on MLflow 3.x —
        # it does not write the model itself as a run artifact. Log it
        # explicitly under MODEL_NAME so mlflow_model_deployer_step's
        # list_artifacts(run_id, model_name) lookup can find it; otherwise
        # model_uri stays empty and the deployer silently reuses whatever
        # was already deployed instead of this newly trained model.
        # serialization_format must be cloudpickle: skops (the 3.x default)
        # cannot serialize a fitted ColumnTransformer.
        mlflow.sklearn.log_model(
            pipeline,
            name=MODEL_NAME,
            input_example=X_train.head(1),
            serialization_format="cloudpickle",
        )

        # Log the columns the fitted model expects. When there are no
        # categorical columns, ColumnTransformer skips fitting that branch
        # entirely (0 columns selected), so the encoder must not be queried.
        expected_columns = numerical_cols.tolist()
        if len(categorical_cols) > 0:
            onehot_encoder = (
                pipeline.named_steps["preprocessor"].transformers_[1][1].named_steps["onehot"]
            )
            expected_columns += list(onehot_encoder.get_feature_names_out(categorical_cols))
        logging.info(f"Model expects the following columns: {expected_columns}")

    except Exception as e:
        logging.error(f"Error during model training: {e}")
        raise e

    return pipeline
