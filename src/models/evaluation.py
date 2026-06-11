"""
Model evaluation module.
Computes regression metrics (MAE, RMSE, R², MAPE), cross-validation scores,
and generates diagnostic plots.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List
from pathlib import Path

from sklearn.base import BaseEstimator
from sklearn.model_selection import cross_val_score
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from configs.logging_config import get_logger
from configs.settings import DATA_ARTIFACTS_DIR, CV_FOLDS

logger = get_logger("models.evaluation")


def evaluate_model(
    model: BaseEstimator,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> Dict[str, float]:
    """
    Compute evaluation metrics in real-dollar space.

    Predictions and actuals are inverse log-transformed (expm1)
    before computing MAE, RMSE, R², and MAPE.

    Args:
        model: Fitted estimator.
        X_test: Scaled test features.
        y_test: Log-transformed test target.

    Returns:
        Dict with keys mae, rmse, r2, mape.
    """
    y_pred_log = model.predict(X_test)
    y_pred = np.expm1(y_pred_log)
    y_actual = np.expm1(y_test)

    mae = mean_absolute_error(y_actual, y_pred)
    rmse = np.sqrt(mean_squared_error(y_actual, y_pred))
    r2 = r2_score(y_actual, y_pred)

    # MAPE — guard against zero actuals
    nonzero = y_actual != 0
    mape = np.mean(np.abs((y_actual[nonzero] - y_pred[nonzero]) / y_actual[nonzero])) * 100

    return {"mae": mae, "rmse": rmse, "r2": r2, "mape": mape}


def compare_models(
    models: Dict[str, BaseEstimator],
    X_test: np.ndarray,
    y_test: np.ndarray,
    X_train: np.ndarray = None,
    y_train: np.ndarray = None,
) -> pd.DataFrame:
    """
    Build a comparison table of all models sorted by RMSE.

    If training data is provided, 5-fold cross-validation scores are included.

    Args:
        models: Dict of name → fitted estimator.
        X_test: Scaled test features.
        y_test: Log-transformed test target.
        X_train: (optional) Training features for cross-validation.
        y_train: (optional) Training target for cross-validation.

    Returns:
        DataFrame with columns [Model, MAE, RMSE, R2, MAPE, CV_RMSE_Mean, CV_RMSE_Std].
    """
    rows: List[dict] = []

    for name, model in models.items():
        metrics = evaluate_model(model, X_test, y_test)
        row = {"Model": name, **metrics}

        # Cross-validation (negative RMSE → flip sign)
        if X_train is not None and y_train is not None:
            cv_scores = cross_val_score(
                model, X_train, y_train,
                cv=CV_FOLDS,
                scoring="neg_root_mean_squared_error",
                n_jobs=-1,
            )
            row["cv_rmse_mean"] = -cv_scores.mean()
            row["cv_rmse_std"] = cv_scores.std()
        else:
            row["cv_rmse_mean"] = np.nan
            row["cv_rmse_std"] = np.nan

        rows.append(row)
        logger.info(
            f"{name:20s}  MAE={metrics['mae']:>10,.0f}  "
            f"RMSE={metrics['rmse']:>10,.0f}  R²={metrics['r2']:.4f}"
        )

    comparison = pd.DataFrame(rows).sort_values("rmse")
    return comparison


def generate_evaluation_plots(
    model: BaseEstimator,
    X_test: np.ndarray,
    y_test: np.ndarray,
    model_name: str,
    save_dir: Path = DATA_ARTIFACTS_DIR,
) -> None:
    """
    Create three diagnostic plots for the given model:
      1. Actual vs Predicted scatter
      2. Residual distribution (histogram + KDE)
      3. Residuals vs Predicted

    All figures are saved as PNG to ``save_dir``.
    """
    save_dir.mkdir(parents=True, exist_ok=True)

    y_pred_log = model.predict(X_test)
    y_pred = np.expm1(y_pred_log)
    y_actual = np.expm1(y_test)
    residuals = y_actual - y_pred

    # ── 1. Actual vs Predicted ──────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.scatter(y_actual, y_pred, alpha=0.35, s=18, edgecolors="none")
    limits = [min(y_actual.min(), y_pred.min()), max(y_actual.max(), y_pred.max())]
    ax.plot(limits, limits, "r--", linewidth=1.5, label="Perfect prediction")
    ax.set_xlabel("Actual Sale Price ($)")
    ax.set_ylabel("Predicted Sale Price ($)")
    ax.set_title(f"{model_name} — Actual vs Predicted")
    ax.legend()
    plt.tight_layout()
    fig.savefig(save_dir / f"{model_name.lower()}_actual_vs_pred.png", dpi=150)
    plt.close(fig)

    # ── 2. Residual distribution ────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(residuals, kde=True, ax=ax, bins=40, color="#3b82f6")
    ax.axvline(0, color="red", linestyle="--", linewidth=1)
    ax.set_xlabel("Residual ($)")
    ax.set_title(f"{model_name} — Residual Distribution")
    plt.tight_layout()
    fig.savefig(save_dir / f"{model_name.lower()}_residual_dist.png", dpi=150)
    plt.close(fig)

    # ── 3. Residuals vs Predicted ───────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(y_pred, residuals, alpha=0.35, s=18, edgecolors="none")
    ax.axhline(0, color="red", linestyle="--", linewidth=1)
    ax.set_xlabel("Predicted Sale Price ($)")
    ax.set_ylabel("Residual ($)")
    ax.set_title(f"{model_name} — Residuals vs Predicted")
    plt.tight_layout()
    fig.savefig(save_dir / f"{model_name.lower()}_residuals_vs_pred.png", dpi=150)
    plt.close(fig)

    logger.info(f"Evaluation plots saved for {model_name} → {save_dir}")
