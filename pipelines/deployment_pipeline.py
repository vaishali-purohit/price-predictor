import os

from steps.data_ingestion_step import data_ingestion_step
from steps.data_splitter_step import data_splitter_step
from steps.dynamic_importer import dynamic_importer
from steps.feature_engineering_step import feature_engineering_step
from steps.handle_missing_values_step import handle_missing_values_step
from steps.model_building_step import model_building_step
from steps.model_evaluator_step import model_evaluator_step
from steps.outlier_detection_step import outlier_detection_step
from steps.prediction_service_loader import prediction_service_loader
from steps.predictor import predictor
from zenml import Model, pipeline
from zenml.integrations.mlflow.steps import mlflow_model_deployer_step

MODEL_NAME = "prices_predictor"


@pipeline(model=Model(name=MODEL_NAME))
def continuous_deployment_pipeline():
    """Train a model and deploy it to MLflow, in a single pipeline run.

    Training must happen in this same pipeline run (rather than by calling
    ml_pipeline() as a nested pipeline) because mlflow_model_deployer_step
    locates the freshly trained model by looking up an MLflow run tagged
    with its own pipeline/run name. A nested ml_pipeline() run logs training
    under a different pipeline name, so that lookup would silently fail and
    the step would always fall back to redeploying whatever was already
    running instead of the new model.
    """
    raw_data = data_ingestion_step(file_path=os.path.join("data", "archive.zip"))

    filled_data = handle_missing_values_step(raw_data)

    engineered_data = feature_engineering_step(
        filled_data, strategy="log", features=["Gr Liv Area", "SalePrice"]
    )

    clean_data = outlier_detection_step(engineered_data, column_name="SalePrice")

    X_train, X_test, y_train, y_test = data_splitter_step(clean_data, target_column="SalePrice")

    trained_model = model_building_step(X_train=X_train, y_train=y_train)

    model_evaluator_step(trained_model=trained_model, X_test=X_test, y_test=y_test)

    # model_name must match what run_deployment.py looks up via
    # find_model_server(), otherwise --stop-service can never find it.
    mlflow_model_deployer_step(
        workers=3, deploy_decision=True, model=trained_model, model_name=MODEL_NAME
    )


@pipeline(enable_cache=False)
def inference_pipeline():
    """Run a batch inference job with data loaded from an API."""
    # Load batch data for inference
    batch_data = dynamic_importer()

    # Load the deployed model service
    model_deployment_service = prediction_service_loader(
        pipeline_name="continuous_deployment_pipeline",
        step_name="mlflow_model_deployer_step",
    )

    # Run predictions on the batch data
    predictor(service=model_deployment_service, input_data=batch_data)
