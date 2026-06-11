"""
Model training module.
Trains five regression models (Linear, Ridge, Lasso, Random Forest, XGBoost)
with optional MLflow experiment tracking.
"""

import time
import json
import joblib
import numpy as np
from pathlib import Path
from typing import Dict, Tuple

from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.base import BaseEstimator

from configs.logging_config import get_logger
from configs.settings import DEFAULT_MODEL_PARAMS, MODELS_DIR, RANDOM_SEED

logger = get_logger("models.training")


# ── Model factory ──────────────────────────────────────────────────────────────

_MODEL_CLASSES = {
    "LinearRegression": LinearRegression,
    "Ridge": Ridge,
    "Lasso": Lasso,
    "RandomForest": RandomForestRegressor,
    "XGBoost": XGBRegressor,
}


def _build_model(name: str, params: dict | None = None) -> BaseEstimator:
    """Instantiate a model by name with the given (or default) parameters."""
    cls = _MODEL_CLASSES.get(name)
    if cls is None:
        raise ValueError(f"Unknown model: {name}. Choose from {list(_MODEL_CLASSES)}")
    p = params or DEFAULT_MODEL_PARAMS.get(name, {})
    return cls(**p)


# ── Training ───────────────────────────────────────────────────────────────────

def train_all_models(
    X_train: np.ndarray,
    y_train: np.ndarray,
    use_mlflow: bool = True,
) -> Dict[str, BaseEstimator]:
    """
    Train all five regression models and optionally log each run to MLflow.

    Args:
        X_train: Scaled training features.
        y_train: Log-transformed training target.
        use_mlflow: Whether to track experiments in MLflow.

    Returns:
        Dictionary mapping model name → fitted estimator.
    """
    mlflow = _get_mlflow(use_mlflow)

    models: Dict[str, BaseEstimator] = {}

    for name in _MODEL_CLASSES:
        params = DEFAULT_MODEL_PARAMS.get(name, {})
        model = _build_model(name, params)

        logger.info(f"Training {name}…")
        start = time.time()

        # MLflow tracking (nested run per model)
        if mlflow is not None:
            with mlflow.start_run(run_name=name, nested=True):
                mlflow.set_tag("model_type", name)
                mlflow.log_params(params)

                model.fit(X_train, y_train)
                elapsed = time.time() - start

                mlflow.log_metric("training_time_sec", round(elapsed, 2))

                # Save model artifact locally and log to MLflow
                model_path = MODELS_DIR / f"{name.lower()}.joblib"
                joblib.dump(model, model_path)
                mlflow.log_artifact(str(model_path))
        else:
            model.fit(X_train, y_train)
            elapsed = time.time() - start

            model_path = MODELS_DIR / f"{name.lower()}.joblib"
            joblib.dump(model, model_path)

        models[name] = model
        logger.info(f"  {name} trained in {elapsed:.2f}s → saved {model_path.name}")

    return models


def select_best_model(
    models: Dict[str, BaseEstimator],
    X_test: np.ndarray,
    y_test: np.ndarray,
    feature_names: list,
) -> Tuple[str, BaseEstimator]:
    """
    Pick the model with the lowest RMSE on the test set and persist it.

    Args:
        models: Dict of model name → fitted estimator.
        X_test: Scaled test features.
        y_test: Log-transformed test target.
        feature_names: Ordered list of feature column names.

    Returns:
        (best_name, best_model) tuple.
    """
    from src.models.evaluation import evaluate_model  # avoid circular import

    best_name, best_model, best_rmse = None, None, float("inf")

    for name, model in models.items():
        metrics = evaluate_model(model, X_test, y_test)
        rmse = metrics["rmse"]
        if rmse < best_rmse:
            best_rmse = rmse
            best_name = name
            best_model = model

    # Persist best model + feature list
    joblib.dump(best_model, MODELS_DIR / "best_model.joblib")
    with open(MODELS_DIR / "feature_names.json", "w") as f:
        json.dump(feature_names, f)

    logger.info(f"Best model: {best_name} (RMSE={best_rmse:,.2f})")
    return best_name, best_model


# ── Helpers ────────────────────────────────────────────────────────────────────

def _get_mlflow(enabled: bool):
    """Try to import mlflow; return None if disabled or unavailable."""
    if not enabled:
        return None
    try:
        import mlflow
        mlflow.set_experiment("house-price-prediction")
        return mlflow
    except ImportError:
        logger.warning("mlflow not installed — skipping tracking")
        return None
