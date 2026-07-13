# Price Predictor (ML)

End-to-end machine learning pipeline for house price prediction using the Ames Housing dataset. Built with production-grade MLOps practices including experiment tracking, pipeline orchestration, and model deployment.

## Tech Stack

- **Python** 3.11.9
- **ZenML** — Pipeline orchestration
- **MLflow** — Experiment tracking and model deployment
- **scikit-learn** — Linear Regression model and preprocessing
- **pandas** / **numpy** — Data manipulation
- **matplotlib** / **seaborn** — Visualization
- **statsmodels** — Statistical modeling

## Project Structure

```
├── config.yaml                 # ZenML and model configuration
├── requirements.txt            # Python dependencies
├── run_pipeline.py             # CLI entry point for training
├── run_deployment.py           # CLI entry point for deployment and serving
├── sample_predict.py           # Sample inference client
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
├── analysis/                   # EDA notebooks and scripts
└── explanations/               # Design pattern documentation
```

## Getting Started

### Prerequisites

- Python 3.11.9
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