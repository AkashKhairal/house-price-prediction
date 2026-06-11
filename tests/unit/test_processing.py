"""
Unit tests for the data processing module.
"""

import pytest
import numpy as np
import pandas as pd
from configs.settings import TARGET_COLUMN


class TestMissingValues:
    """Tests for missing value handling."""

    def test_no_nan_after_handling(self, processed_df):
        """Processed data should have zero NaN cells."""
        assert processed_df.isnull().sum().sum() == 0

    def test_lot_frontage_filled(self, sample_df):
        """Lot Frontage should be filled (it has known missing values)."""
        from src.data.processing import handle_missing_values
        df = handle_missing_values(sample_df.copy())
        assert df["Lot Frontage"].isnull().sum() == 0


class TestOutlierRemoval:
    """Tests for outlier removal."""

    def test_row_count_reduced(self, sample_df):
        """Outlier removal should reduce (or keep) the row count."""
        from src.data.processing import handle_missing_values, remove_outliers
        df = handle_missing_values(sample_df.copy())
        cleaned = remove_outliers(df)
        assert len(cleaned) <= len(df)


class TestEncoding:
    """Tests for feature encoding."""

    def test_ordinal_encoding_maps_quality(self, processed_df):
        """'Exter Qual' should be numeric after encoding."""
        from src.data.processing import encode_features
        df = encode_features(processed_df.copy())
        if "Exter Qual" in df.columns:
            assert df["Exter Qual"].dtype in [np.int64, np.int32, int]

    def test_one_hot_increases_columns(self, processed_df):
        """One-hot encoding should increase the total column count."""
        from src.data.processing import encode_features
        before = len(processed_df.columns)
        df = encode_features(processed_df.copy())
        assert len(df.columns) >= before


class TestTargetTransform:
    """Tests for target log-transformation."""

    def test_log_transform_produces_valid_output(self, processed_df):
        from src.data.processing import prepare_target
        y = processed_df[TARGET_COLUMN]
        y_log = prepare_target(y)
        # Log transform should produce finite values with changed distribution
        assert y_log.notna().all()
        assert (y_log > 0).all()  # log1p of positive prices is positive
        assert y_log.mean() != y.mean()  # values should be different

    def test_inverse_transform_roundtrips(self, processed_df):
        from src.data.processing import prepare_target, inverse_transform_target
        y = processed_df[TARGET_COLUMN].values
        y_log = np.log1p(y)
        y_back = inverse_transform_target(y_log)
        np.testing.assert_array_almost_equal(y, y_back, decimal=2)
