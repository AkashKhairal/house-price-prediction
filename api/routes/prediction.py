"""
Prediction routes — single and batch house price predictions.
"""

import numpy as np
from fastapi import APIRouter, HTTPException

from api.schemas import (
    HouseFeatures,
    PredictionResponse,
    BatchPredictionRequest,
    BatchPredictionResponse,
    FeatureContribution,
)
from api.dependencies import get_pipeline

router = APIRouter(tags=["Prediction"])


@router.post("/predict", response_model=PredictionResponse)
async def predict_single(house: HouseFeatures):
    """
    Predict the sale price for a single house.

    Returns the predicted price in USD, a ±10 % confidence range,
    and the top SHAP-based feature contributions.
    """
    pipeline = get_pipeline()

    try:
        raw_input = house.model_dump()
        # Convert enum values to their string representation
        for key, val in raw_input.items():
            if hasattr(val, "value"):
                raw_input[key] = val.value

        features = pipeline.preprocess(raw_input)
        price = pipeline.predict(features)

        # Simple confidence interval (±10 %)
        lower = price * 0.90
        upper = price * 1.10

        # SHAP explanation
        try:
            explanation = pipeline.explain(features)
            top_features = [
                FeatureContribution(feature=f["feature"], contribution=f["contribution"])
                for f in explanation.get("top_positive", [])[:5]
            ] + [
                FeatureContribution(feature=f["feature"], contribution=f["contribution"])
                for f in explanation.get("top_negative", [])[:3]
            ]
        except Exception:
            top_features = []

        return PredictionResponse(
            predicted_price=round(price, 2),
            confidence_lower=round(lower, 2),
            confidence_upper=round(upper, 2),
            top_features=top_features,
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@router.post("/predict/batch", response_model=BatchPredictionResponse)
async def predict_batch(request: BatchPredictionRequest):
    """
    Predict sale prices for up to 100 houses in a single request.
    """
    pipeline = get_pipeline()

    predictions = []
    for house in request.houses:
        raw_input = house.model_dump()
        for key, val in raw_input.items():
            if hasattr(val, "value"):
                raw_input[key] = val.value

        features = pipeline.preprocess(raw_input)
        price = pipeline.predict(features)

        predictions.append(PredictionResponse(
            predicted_price=round(price, 2),
            confidence_lower=round(price * 0.90, 2),
            confidence_upper=round(price * 1.10, 2),
            top_features=[],
        ))

    return BatchPredictionResponse(predictions=predictions)
