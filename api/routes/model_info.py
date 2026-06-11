"""
Model information and health-check routes.
"""

import base64
from pathlib import Path
from fastapi import APIRouter
from fastapi.responses import JSONResponse

from api.schemas import ModelInfoResponse, HealthResponse
from api.dependencies import (
    get_pipeline,
    get_model_metrics,
    get_feature_importance,
    get_model_comparison,
)
from configs.settings import DATA_ARTIFACTS_DIR

router = APIRouter(tags=["Model Info"])


@router.get("/model/info", response_model=ModelInfoResponse)
async def model_info():
    """Return metadata about the currently loaded model."""
    pipeline = get_pipeline()
    metrics = get_model_metrics()

    return ModelInfoResponse(
        model_name=pipeline.model_type,
        metrics=metrics,
        feature_count=len(pipeline.feature_names),
    )


@router.get("/model/features")
async def model_features():
    """Return ranked feature importance data as JSON (for frontend charts)."""
    importance = get_feature_importance()
    return JSONResponse(content={"features": importance})


@router.get("/model/comparison")
async def model_comparison():
    """Return comparison table of all trained models."""
    comparison = get_model_comparison()
    return JSONResponse(content={"models": comparison})


@router.get("/model/shap-summary")
async def shap_summary():
    """Return the SHAP summary plot as a base64-encoded PNG."""
    plot_path = DATA_ARTIFACTS_DIR / "shap_summary.png"
    if not plot_path.exists():
        return JSONResponse(
            status_code=404,
            content={"detail": "SHAP summary plot not found. Run training first."},
        )

    with open(plot_path, "rb") as f:
        encoded = base64.b64encode(f.read()).decode("utf-8")

    return JSONResponse(content={"image": f"data:image/png;base64,{encoded}"})


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    try:
        pipeline = get_pipeline()
        return HealthResponse(
            status="healthy",
            model_loaded=pipeline.is_loaded,
            model_type=pipeline.model_type,
        )
    except RuntimeError:
        return HealthResponse(
            status="degraded",
            model_loaded=False,
            model_type=None,
        )
