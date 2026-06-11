"""
SHAP analysis and feature importance module.
Computes SHAP values for model explanations, generates summary/bar/dependence
plots, and provides per-prediction explanations for the API.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, List

from sklearn.base import BaseEstimator

from configs.logging_config import get_logger
from configs.settings import DATA_ARTIFACTS_DIR, MODELS_DIR

logger = get_logger("explainability.shap_analysis")


def _import_shap():
    """Lazy import so startup stays fast when SHAP isn't needed."""
    import shap
    return shap


# ── SHAP value computation ─────────────────────────────────────────────────────

def compute_shap_values(
    model: BaseEstimator,
    X_test: np.ndarray,
    model_type: str,
    feature_names: List[str] = None,
) -> np.ndarray:
    """
    Compute SHAP values using the appropriate explainer for the model family.

    - TreeExplainer  → Random Forest, XGBoost
    - LinearExplainer → Linear, Ridge, Lasso

    Args:
        model: Fitted estimator.
        X_test: Scaled test features (ndarray or DataFrame).
        model_type: One of LinearRegression, Ridge, Lasso, RandomForest, XGBoost.
        feature_names: Optional column names for nicer plots.

    Returns:
        SHAP values array of shape (n_samples, n_features).
    """
    shap = _import_shap()

    tree_models = {"RandomForest", "XGBoost"}
    linear_models = {"LinearRegression", "Ridge", "Lasso"}

    if model_type in tree_models:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_test)
    elif model_type in linear_models:
        # LinearExplainer needs a background dataset; use the test data itself
        explainer = shap.LinearExplainer(model, X_test)
        shap_values = explainer.shap_values(X_test)
    else:
        logger.warning(f"Unknown model type '{model_type}' — falling back to KernelExplainer (slow)")
        explainer = shap.KernelExplainer(model.predict, X_test[:100])
        shap_values = explainer.shap_values(X_test)

    # Cache for later use
    cache_path = MODELS_DIR / f"shap_values_{model_type.lower()}.npy"
    np.save(cache_path, shap_values)
    logger.info(f"SHAP values computed ({shap_values.shape}) → cached at {cache_path.name}")

    return shap_values


# ── Plot generation ────────────────────────────────────────────────────────────

def generate_shap_plots(
    shap_values: np.ndarray,
    X_test: np.ndarray,
    feature_names: List[str],
    save_dir: Path = DATA_ARTIFACTS_DIR,
) -> None:
    """
    Generate and save SHAP summary, bar, and dependence plots.

    Args:
        shap_values: Array from compute_shap_values.
        X_test: Corresponding test features.
        feature_names: Column names matching X_test columns.
        save_dir: Where to write PNGs.
    """
    shap = _import_shap()
    save_dir.mkdir(parents=True, exist_ok=True)

    # Wrap X_test as DataFrame for nicer axis labels
    if isinstance(X_test, np.ndarray):
        X_df = pd.DataFrame(X_test, columns=feature_names)
    else:
        X_df = X_test

    # ── 1. Summary (beeswarm) plot ──────────────────────────────────────────
    fig = plt.figure(figsize=(12, 8))
    shap.summary_plot(shap_values, X_df, show=False, max_display=20)
    plt.title("SHAP Summary — Feature Impact on Prediction", fontsize=13)
    plt.tight_layout()
    fig.savefig(save_dir / "shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ── 2. Bar plot (mean |SHAP|) ───────────────────────────────────────────
    fig = plt.figure(figsize=(10, 7))
    shap.summary_plot(shap_values, X_df, plot_type="bar", show=False, max_display=20)
    plt.title("Mean |SHAP| — Feature Importance", fontsize=13)
    plt.tight_layout()
    fig.savefig(save_dir / "shap_bar.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ── 3. Dependence plots for top-5 features ─────────────────────────────
    mean_abs = np.abs(shap_values).mean(axis=0)
    top_indices = np.argsort(mean_abs)[-5:][::-1]

    for idx in top_indices:
        fname = feature_names[idx] if idx < len(feature_names) else f"feature_{idx}"
        fig = plt.figure(figsize=(8, 5))
        shap.dependence_plot(idx, shap_values, X_df, show=False)
        plt.title(f"SHAP Dependence — {fname}", fontsize=12)
        plt.tight_layout()
        safe_name = fname.replace(" ", "_").replace("/", "_").lower()
        fig.savefig(save_dir / f"shap_dep_{safe_name}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    logger.info(f"SHAP plots saved → {save_dir}")


# ── Feature importance extraction ──────────────────────────────────────────────

def get_feature_importance(
    model: BaseEstimator,
    feature_names: List[str],
) -> pd.DataFrame:
    """
    Extract feature importances from the model.

    - Tree models → ``feature_importances_``
    - Linear models → absolute ``coef_``

    Args:
        model: Fitted estimator.
        feature_names: Matching column names.

    Returns:
        DataFrame with columns [feature_name, importance, rank].
    """
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        importances = np.abs(model.coef_)
    else:
        logger.warning("Model has neither feature_importances_ nor coef_")
        return pd.DataFrame(columns=["feature_name", "importance", "rank"])

    df = pd.DataFrame({
        "feature_name": feature_names,
        "importance": importances,
    }).sort_values("importance", ascending=False).reset_index(drop=True)
    df["rank"] = range(1, len(df) + 1)

    # Save to CSV
    csv_path = DATA_ARTIFACTS_DIR / "feature_importance.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)
    logger.info(f"Feature importance table saved → {csv_path.name}")

    return df


# ── Single-prediction explanation (used by the API) ────────────────────────────

def explain_single_prediction(
    model: BaseEstimator,
    X_single: np.ndarray,
    feature_names: List[str],
    model_type: str,
) -> Dict:
    """
    Explain one prediction by computing per-feature SHAP contributions.

    Args:
        model: Fitted estimator.
        X_single: Feature vector (1, n_features).
        feature_names: Column names.
        model_type: Model family string.

    Returns:
        Dict with prediction, base_value, and top positive/negative contributors.
    """
    shap = _import_shap()

    tree_models = {"RandomForest", "XGBoost"}
    if model_type in tree_models:
        explainer = shap.TreeExplainer(model)
    else:
        explainer = shap.LinearExplainer(model, X_single)

    sv = explainer.shap_values(X_single)

    if sv.ndim == 1:
        sv = sv.reshape(1, -1)

    contributions = list(zip(feature_names, sv[0].tolist()))
    contributions.sort(key=lambda x: abs(x[1]), reverse=True)

    positive = [(f, v) for f, v in contributions if v > 0][:10]
    negative = [(f, v) for f, v in contributions if v < 0][:10]

    base_value = float(explainer.expected_value) if np.isscalar(explainer.expected_value) else float(explainer.expected_value[0])

    return {
        "base_value": base_value,
        "top_positive": [{"feature": f, "contribution": round(v, 4)} for f, v in positive],
        "top_negative": [{"feature": f, "contribution": round(v, 4)} for f, v in negative],
    }
