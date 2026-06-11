"""
Unit tests for the feature engineering module.
"""

import pytest
import pandas as pd
import numpy as np


class TestDerivedFeatures:
    """Tests for create_derived_features."""

    def test_total_sf_computed(self, processed_df):
        from src.data.feature_engineering import create_derived_features
        df = create_derived_features(processed_df.copy())
        assert "TotalSF" in df.columns
        # Spot check: TotalSF should equal sum of three floor areas
        row = df.iloc[0]
        expected = row.get("Total Bsmt SF", 0) + row.get("1st Flr SF", 0) + row.get("2nd Flr SF", 0)
        assert row["TotalSF"] == pytest.approx(expected)

    def test_house_age_computed(self, processed_df):
        from src.data.feature_engineering import create_derived_features
        df = create_derived_features(processed_df.copy())
        assert "HouseAge" in df.columns
        row = df.iloc[0]
        expected = row.get("Yr Sold", 0) - row.get("Year Built", 0)
        assert row["HouseAge"] == pytest.approx(expected)

    def test_total_bathrooms(self, processed_df):
        from src.data.feature_engineering import create_derived_features
        df = create_derived_features(processed_df.copy())
        assert "TotalBathrooms" in df.columns
        row = df.iloc[0]
        expected = (
            row.get("Full Bath", 0)
            + 0.5 * row.get("Half Bath", 0)
            + row.get("Bsmt Full Bath", 0)
            + 0.5 * row.get("Bsmt Half Bath", 0)
        )
        assert row["TotalBathrooms"] == pytest.approx(expected)


class TestLowVarianceRemoval:
    """Tests for remove_low_variance_features."""

    def test_drops_near_constant_column(self):
        from src.data.feature_engineering import remove_low_variance_features
        df = pd.DataFrame({
            "constant": ["A"] * 100,
            "varying": list(range(100)),
            "SalePrice": list(range(100)),
        })
        result = remove_low_variance_features(df, threshold=0.01)
        assert "constant" not in result.columns
        assert "varying" in result.columns
