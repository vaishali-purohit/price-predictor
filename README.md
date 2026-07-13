# Price Predictor (ML)

End-to-end machine learning pipeline for house price prediction using the Ames Housing dataset. Built with production-grade MLOps practices including experiment tracking, pipeline orchestration, and model deployment.

## Streamlit Dashboard
<img width="1797" height="918" alt="Screenshot 2026-07-13 at 3 34 47 PM" src="https://github.com/user-attachments/assets/0b13f20f-5436-40e2-943b-0556ca8eaf36" />


## Tech Stack

- **Python** 3.13.2
- **ZenML** — Pipeline orchestration
- **MLflow** — Experiment tracking and model deployment
- **scikit-learn** — Linear Regression model and preprocessing
- **pandas** / **numpy** — Data manipulation
- **matplotlib** / **seaborn** — Visualization
- **Streamlit** — Manual testing dashboard for the deployed model
- **pytest** — Unit tests

## Project Structure

```text
├── config.yaml                 # ZenML and model configuration
├── requirements.txt            # Python dependencies
├── run_pipeline.py             # CLI entry point for training
├── run_deployment.py           # CLI entry point for deployment and serving
├── sample_predict.py           # Sample inference client
├── streamlit_app.py            # Dashboard for manually testing the deployed model
├── data/
│   └── archive.zip             # Ames Housing dataset
├── src/                        # Core ML utility modules
│   ├── ingest_data.py          # Data ingestion (Factory pattern)
│   ├── handle_missing_values.py
│   ├── feature_engineering.py
│   ├── outlier_detection.py
│   ├── data_splitter.py
│   ├── model_building.py       # Model building (Strategy pattern)
│   └── model_evaluator.py      # Model evaluation (Strategy pattern)
├── steps/                      # ZenML pipeline steps
├── pipelines/                  # ZenML pipeline definitions
│   ├── training_pipeline.py
│   └── deployment_pipeline.py
├── tests/                      # Unit tests (pytest)
├── analysis/                   # EDA notebooks and scripts
└── explanations/               # Design pattern documentation
```

## Getting Started

### Prerequisites

- Python 3.13.2
- Virtual environment (`.venv` recommended)

### Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Usage

**Run the training pipeline:**

```bash
python run_pipeline.py
```

**Deploy and serve the model:**

```bash
python run_deployment.py
```

**Run sample prediction:**

```bash
python sample_predict.py
```

**Test the deployed model with a dashboard:**

Once `run_deployment.py` has deployed the model (check its final output for the actual
prediction URL — the port isn't always 8000), launch the Streamlit dashboard to send
requests to it interactively:

```bash
streamlit run streamlit_app.py
```

Fill in the house features in the form, set the endpoint URL if it differs from the
default, and click "Predict price" to see the model's response — this mirrors exactly
what a real frontend would send to the deployed model.

## Testing

Unit tests cover the core `src/` modules (missing values, feature engineering, outlier
detection, data splitting, model evaluation, ingestion, A/B testing).

```bash
pytest tests/
```

## Design Patterns

The project demonstrates common software design patterns for maintainability:

- **Factory Pattern** — `DataIngestorFactory` creates appropriate data ingestors based on file extension
- **Strategy Pattern** — `ModelBuildingStrategy` and `ModelEvaluationStrategy` allow interchangeable algorithms
- **Template Pattern** — Referenced in `explanations/template_design_pattern.py`

## Model

- **Algorithm:** Linear Regression
- **Target:** House sale prices (log-transformed)
- **Metrics:** Mean Squared Error (MSE), R² Score
- **Deployment:** MLflow model server on port 8000

## License

Apache 2.0
