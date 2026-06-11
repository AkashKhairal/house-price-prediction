"""
Unit tests for model training and evaluation.
"""

import pytest
import numpy as np
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor


class TestModelTraining:
    """Tests that each model type trains without error."""

    def test_linear_regression_trains(self, trained_model):
        model, X, y = trained_model
        assert model is not None
        preds = model.predict(X)
        assert len(preds) == len(y)

    @pytest.mark.parametrize("model_cls,kwargs", [
        (LinearRegression, {}),
        (Ridge, {"alpha": 1.0}),
        (Lasso, {"alpha": 0.001, "max_iter": 10000}),
        (RandomForestRegressor, {"n_estimators": 10, "random_state": 42}),
        (XGBRegressor, {"n_estimators": 10, "random_state": 42, "verbosity": 0}),
    ])
    def test_model_trains_and_predicts(self, trained_model, model_cls, kwargs):
        _, X, y = trained_model
        m = model_cls(**kwargs)
        m.fit(X, y)
        preds = m.predict(X)
        assert len(preds) == len(y)

    def test_predictions_positive(self, trained_model):
        """Inverse-transformed predictions should be positive (house prices)."""
        model, X, y = trained_model
        preds_log = model.predict(X)
        preds_dollar = np.expm1(preds_log)
        assert (preds_dollar > 0).all()

    def test_r2_above_zero(self, trained_model):
        """R² should be better than predicting the mean."""
        from sklearn.metrics import r2_score
        model, X, y = trained_model
        preds = model.predict(X)
        r2 = r2_score(y, preds)
        assert r2 > 0


class TestEvaluation:
    """Tests for the evaluation module."""

    def test_evaluate_model_keys(self, trained_model):
        from src.models.evaluation import evaluate_model
        model, X, y = trained_model
        metrics = evaluate_model(model, X, y)
        for key in ["mae", "rmse", "r2", "mape"]:
            assert key in metrics

    def test_rmse_positive(self, trained_model):
        from src.models.evaluation import evaluate_model
        model, X, y = trained_model
        metrics = evaluate_model(model, X, y)
        assert metrics["rmse"] > 0
