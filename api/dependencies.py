"""
Shared FastAPI dependencies.
Singletons for the inference pipeline, SHAP explainer, and model metadata
that are loaded once at startup and injected into route handlers.
"""

import json
from pathlib import Path
from functools import lru_cache

from configs.logging_config import get_logger
from configs.settings import MODELS_DIR, DATA_ARTIFACTS_DIR

logger = get_logger("api.dependencies")

# Module-level singleton — initialized by lifespan event
_pipeline = None
_model_metrics = None


def init_pipeline() -> None:
    """Load the inference pipeline (called during app startup)."""
    global _pipeline, _model_metrics

    from src.pipelines.inference_pipeline import InferencePipeline

    _pipeline = InferencePipeline()
    _pipeline.load(MODELS_DIR)

    # Load cached metrics if available
    metrics_path = DATA_ARTIFACTS_DIR / "model_comparison.csv"
    if metrics_path.exists():
        import pandas as pd
        df = pd.read_csv(metrics_path)
        # Find the row matching the loaded model type
        model_type = _pipeline.model_type
        match = df[df["Model"].str.contains(model_type, case=False, na=False)]
        if not match.empty:
            row = match.iloc[0]
            _model_metrics = {
                "mae": round(float(row.get("mae", 0)), 2),
                "rmse": round(float(row.get("rmse", 0)), 2),
                "r2": round(float(row.get("r2", 0)), 4),
                "mape": round(float(row.get("mape", 0)), 2),
            }
        else:
            _model_metrics = {}
    else:
        _model_metrics = {}

    logger.info("Inference pipeline and metrics initialized")


def get_pipeline():
    """Return the loaded inference pipeline singleton."""
    if _pipeline is None or not _pipeline.is_loaded:
        raise RuntimeError("Inference pipeline not loaded — run training first")
    return _pipeline


def get_model_metrics() -> dict:
    """Return cached model metrics."""
    return _model_metrics or {}


def get_feature_importance() -> list:
    """Load feature importance from CSV artifact."""
    csv_path = DATA_ARTIFACTS_DIR / "feature_importance.csv"
    if not csv_path.exists():
        return []
    import pandas as pd
    df = pd.read_csv(csv_path)
    return df.head(30).to_dict(orient="records")


def get_model_comparison() -> list:
    """Load model comparison table."""
    csv_path = DATA_ARTIFACTS_DIR / "model_comparison.csv"
    if not csv_path.exists():
        return []
    import pandas as pd
    df = pd.read_csv(csv_path)
    return df.to_dict(orient="records")
