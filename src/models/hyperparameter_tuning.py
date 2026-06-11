"""
Hyperparameter tuning module.
Grid Search for Ridge/Lasso, Randomized Search for Random Forest/XGBoost.
Each search uses 5-fold cross-validation and logs results to MLflow when available.
"""

import time
import numpy as np
from typing import Dict

from sklearn.base import BaseEstimator
from sklearn.linear_model import Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV

from configs.logging_config import get_logger
from configs.settings import (
    RIDGE_PARAM_GRID, LASSO_PARAM_GRID,
    RF_PARAM_DISTRIBUTIONS, XGB_PARAM_DISTRIBUTIONS,
    CV_FOLDS, RANDOM_SEED,
)

logger = get_logger("models.hyperparameter_tuning")


# ── Individual tuning functions ────────────────────────────────────────────────

def grid_search_ridge(
    X_train: np.ndarray,
    y_train: np.ndarray,
) -> BaseEstimator:
    """GridSearchCV over Ridge alpha values."""
    logger.info("Tuning Ridge (GridSearch)…")
    gs = GridSearchCV(
        Ridge(random_state=RANDOM_SEED),
        param_grid=RIDGE_PARAM_GRID,
        cv=CV_FOLDS,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
        return_train_score=True,
    )
    gs.fit(X_train, y_train)
    logger.info(f"  Best alpha={gs.best_params_['alpha']}  CV-RMSE={-gs.best_score_:.6f}")
    return gs.best_estimator_


def grid_search_lasso(
    X_train: np.ndarray,
    y_train: np.ndarray,
) -> BaseEstimator:
    """GridSearchCV over Lasso alpha values."""
    logger.info("Tuning Lasso (GridSearch)…")
    gs = GridSearchCV(
        Lasso(random_state=RANDOM_SEED, max_iter=10000),
        param_grid=LASSO_PARAM_GRID,
        cv=CV_FOLDS,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
        return_train_score=True,
    )
    gs.fit(X_train, y_train)
    logger.info(f"  Best alpha={gs.best_params_['alpha']}  CV-RMSE={-gs.best_score_:.6f}")
    return gs.best_estimator_


def random_search_rf(
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_iter: int = 50,
) -> BaseEstimator:
    """RandomizedSearchCV for Random Forest."""
    logger.info(f"Tuning RandomForest (RandomSearch, {n_iter} iters)…")
    rs = RandomizedSearchCV(
        RandomForestRegressor(random_state=RANDOM_SEED, n_jobs=-1),
        param_distributions=RF_PARAM_DISTRIBUTIONS,
        n_iter=n_iter,
        cv=CV_FOLDS,
        scoring="neg_root_mean_squared_error",
        random_state=RANDOM_SEED,
        n_jobs=-1,
        return_train_score=True,
    )
    rs.fit(X_train, y_train)
    logger.info(f"  Best params: {rs.best_params_}  CV-RMSE={-rs.best_score_:.6f}")
    return rs.best_estimator_


def random_search_xgboost(
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_iter: int = 50,
) -> BaseEstimator:
    """RandomizedSearchCV for XGBoost."""
    logger.info(f"Tuning XGBoost (RandomSearch, {n_iter} iters)…")
    rs = RandomizedSearchCV(
        XGBRegressor(random_state=RANDOM_SEED, n_jobs=-1, verbosity=0),
        param_distributions=XGB_PARAM_DISTRIBUTIONS,
        n_iter=n_iter,
        cv=CV_FOLDS,
        scoring="neg_root_mean_squared_error",
        random_state=RANDOM_SEED,
        n_jobs=-1,
        return_train_score=True,
    )
    rs.fit(X_train, y_train)
    logger.info(f"  Best params: {rs.best_params_}  CV-RMSE={-rs.best_score_:.6f}")
    return rs.best_estimator_


# ── Aggregate runner ───────────────────────────────────────────────────────────

def tune_all_models(
    X_train: np.ndarray,
    y_train: np.ndarray,
    use_mlflow: bool = True,
) -> Dict[str, BaseEstimator]:
    """
    Run hyperparameter tuning for all tuneable models.

    Linear Regression has no hyperparameters, so it is trained directly.
    Results (best params, best CV score) are logged to MLflow when available.

    Args:
        X_train: Scaled training features.
        y_train: Log-transformed training target.
        use_mlflow: Whether to log to MLflow.

    Returns:
        Dict of model name → tuned estimator.
    """
    from sklearn.linear_model import LinearRegression

    mlflow = _get_mlflow(use_mlflow)

    tuners = {
        "Ridge": grid_search_ridge,
        "Lasso": grid_search_lasso,
        "RandomForest": random_search_rf,
        "XGBoost": random_search_xgboost,
    }

    tuned: Dict[str, BaseEstimator] = {}

    # Linear Regression — nothing to tune
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    tuned["LinearRegression"] = lr
    logger.info("LinearRegression fitted (no hyperparameters to tune)")

    for name, tune_fn in tuners.items():
        start = time.time()
        best_model = tune_fn(X_train, y_train)
        elapsed = time.time() - start

        tuned[name] = best_model

        if mlflow is not None:
            with mlflow.start_run(run_name=f"{name}_tuned", nested=True):
                mlflow.set_tag("model_type", name)
                mlflow.set_tag("stage", "hyperparameter_tuning")
                mlflow.log_params(best_model.get_params())
                mlflow.log_metric("tuning_time_sec", round(elapsed, 2))

        logger.info(f"  {name} tuning completed in {elapsed:.1f}s")

    return tuned


def _get_mlflow(enabled: bool):
    if not enabled:
        return None
    try:
        import mlflow
        mlflow.set_experiment("house-price-prediction")
        return mlflow
    except ImportError:
        logger.warning("mlflow not installed — skipping tracking")
        return None
