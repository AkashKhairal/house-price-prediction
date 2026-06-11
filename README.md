# 🏠 House Price Prediction System

A production-grade machine learning system for predicting residential property sale prices using the **Ames Housing Dataset** (2,930 properties, 82 features). Features 5 regression models with hyperparameter tuning, SHAP explainability, a FastAPI backend, an interactive dashboard, MLflow experiment tracking, and Docker deployment.

---

## Architecture

```mermaid
graph TB
    subgraph "Data Layer"
        A["AmesHousing.csv<br/>(2,930 rows × 82 cols)"] --> B["Ingestion<br/>Schema validation"]
        B --> C["Processing<br/>Missing values, outliers,<br/>encoding, scaling"]
        C --> D["Feature Engineering<br/>13 derived features,<br/>correlation analysis"]
    end

    subgraph "ML Layer"
        D --> E["Model Training<br/>(5 Regressors)"]
        E --> F["Hyperparameter Tuning<br/>Grid Search + Random Search"]
        F --> G["Evaluation<br/>MAE, RMSE, R²"]
        G --> H["SHAP Analysis<br/>Feature importance"]
    end

    subgraph "Serving Layer"
        H --> I["FastAPI Backend<br/>:8000"]
        I --> J["Frontend Dashboard<br/>Glassmorphic UI"]
    end

    subgraph "MLOps"
        E -.-> K["MLflow<br/>:5000"]
        F -.-> K
        G -.-> K
        I -.-> L["Docker<br/>Compose"]
        K -.-> L
    end
```

---

## Quick Start

### Prerequisites

- Python 3.10+
- pip

### 1. Install dependencies

```bash
cd house-price-prediction
pip install -r requirements.txt
```

### 2. Train the model

```bash
# Full training with hyperparameter tuning
python scripts/run_training.py

# Fast run (skip tuning)
python scripts/run_training.py --skip-tuning

# Without MLflow tracking
python scripts/run_training.py --skip-tuning --no-mlflow
```

### 3. Start the API + Dashboard

```bash
uvicorn api.main:app --port 8000 --reload
```

Open [http://localhost:8000](http://localhost:8000) for the prediction dashboard.

### 4. Docker deployment

```bash
docker-compose up --build
```

- **API + Dashboard**: http://localhost:8000
- **MLflow UI**: http://localhost:5000

---

## API Usage

### Health Check

```bash
curl http://localhost:8000/health
```

### Single Prediction

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "overall_qual": 7,
    "gr_liv_area": 1500,
    "garage_cars": 2,
    "total_bsmt_sf": 1000,
    "year_built": 2005,
    "neighborhood": "NridgHt"
  }'
```

### Batch Prediction

```bash
curl -X POST http://localhost:8000/predict/batch \
  -H "Content-Type: application/json" \
  -d '{
    "houses": [
      {"overall_qual": 5, "gr_liv_area": 1200},
      {"overall_qual": 8, "gr_liv_area": 2000, "neighborhood": "StoneBr"}
    ]
  }'
```

### Model Info

```bash
curl http://localhost:8000/model/info
curl http://localhost:8000/model/features
curl http://localhost:8000/model/comparison
```

---

## Models

| Model | Type | Key Hyperparameters |
|-------|------|-------------------|
| Linear Regression | Baseline | — |
| Ridge Regression | L2 regularisation | `alpha` |
| Lasso Regression | L1 regularisation | `alpha` |
| Random Forest | Ensemble (bagging) | `n_estimators`, `max_depth`, `min_samples_split` |
| XGBoost | Ensemble (boosting) | `n_estimators`, `max_depth`, `learning_rate` |

---

## Project Structure

```
house-price-prediction/
├── configs/              # Settings, logging config
├── src/
│   ├── data/             # Ingestion, processing, feature engineering
│   ├── models/           # Training, evaluation, hyperparameter tuning
│   ├── explainability/   # SHAP analysis
│   └── pipelines/        # Training & inference orchestration
├── api/                  # FastAPI backend + routes
├── frontend/             # Dashboard (HTML/CSS/JS)
├── tests/                # Unit + integration tests
├── scripts/              # CLI entry points
├── models/               # Saved model artifacts
├── data/                 # Raw + processed data
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

---

## Testing

```bash
# All tests
python -m pytest tests/ -v

# Unit tests only
python -m pytest tests/unit/ -v

# Integration tests (requires trained model)
python -m pytest tests/integration/ -v
```

---

## Tech Stack

- **ML**: scikit-learn, XGBoost, SHAP
- **Data**: pandas, numpy, matplotlib, seaborn
- **API**: FastAPI, Pydantic, uvicorn
- **Frontend**: HTML5, CSS3 (glassmorphism), Chart.js
- **MLOps**: MLflow, Docker
- **Testing**: pytest, httpx

---

## License

This project uses the [Ames Housing Dataset](http://jse.amstat.org/v19n3/decock.pdf) compiled by Dean De Cock.
