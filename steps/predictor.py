import json

import numpy as np
import pandas as pd
from zenml import step
from zenml.integrations.mlflow.services import MLFlowDeploymentService


@step(enable_cache=False)
def predictor(
    service: MLFlowDeploymentService,
    input_data: str,
) -> np.ndarray:
    """Run an inference request against a prediction service.

    Args:
        service (MLFlowDeploymentService): The deployed MLFlow service for prediction.
        input_data (str): The input data as a JSON string (pandas "split" orient:
            must contain "columns" and "data").

    Returns:
        np.ndarray: The model's prediction.
    """

    # Start the service (should be a NOP if already started)
    service.start(timeout=10)

    # Load the input data from JSON string. Use the columns that come with the
    # payload itself rather than a separately maintained list, so this step
    # can't silently drift out of sync with whatever produced the data.
    data = json.loads(input_data)
    df = pd.DataFrame(data["data"], columns=data["columns"])

    # MLFlowDeploymentService.predict natively accepts a DataFrame.
    prediction = service.predict(df)

    return prediction
