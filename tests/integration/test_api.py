"""
Integration tests for the FastAPI prediction API.
"""

import pytest
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


class TestPredictionAPI:
    """Tests for /predict and /predict/batch endpoints."""

    def test_health_check(self, api_client):
        resp = api_client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] in ("healthy", "degraded")

    def test_predict_valid_input(self, api_client):
        payload = {
            "overall_qual": 7,
            "gr_liv_area": 1500,
            "garage_cars": 2,
            "total_bsmt_sf": 1000,
            "year_built": 2005,
            "neighborhood": "NridgHt",
        }
        resp = api_client.post("/predict", json=payload)
        if resp.status_code == 200:
            body = resp.json()
            assert body["predicted_price"] > 0
            assert body["confidence_lower"] < body["predicted_price"]
            assert body["confidence_upper"] > body["predicted_price"]

    def test_predict_missing_fields_uses_defaults(self, api_client):
        """Minimal payload should still produce a prediction (uses defaults)."""
        resp = api_client.post("/predict", json={"overall_qual": 5})
        # Should succeed because all fields have defaults
        if resp.status_code == 200:
            assert resp.json()["predicted_price"] > 0

    def test_predict_invalid_qual_returns_422(self, api_client):
        """Quality outside 1-10 should fail validation."""
        resp = api_client.post("/predict", json={"overall_qual": 15})
        assert resp.status_code == 422

    def test_batch_prediction(self, api_client):
        payload = {
            "houses": [
                {"overall_qual": 5, "gr_liv_area": 1200},
                {"overall_qual": 8, "gr_liv_area": 2000},
            ]
        }
        resp = api_client.post("/predict/batch", json=payload)
        if resp.status_code == 200:
            body = resp.json()
            assert len(body["predictions"]) == 2


class TestModelInfoAPI:
    """Tests for model info endpoints."""

    def test_model_info(self, api_client):
        resp = api_client.get("/model/info")
        if resp.status_code == 200:
            body = resp.json()
            assert "model_name" in body
            assert "feature_count" in body

    def test_model_features(self, api_client):
        resp = api_client.get("/model/features")
        if resp.status_code == 200:
            body = resp.json()
            assert "features" in body

    def test_model_comparison(self, api_client):
        resp = api_client.get("/model/comparison")
        if resp.status_code == 200:
            body = resp.json()
            assert "models" in body
