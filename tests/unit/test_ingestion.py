"""
Unit tests for the data ingestion module.
"""

import pytest
import pandas as pd
from pathlib import Path
from configs.settings import DATASET_PATH, TARGET_COLUMN


class TestLoadDataset:
    """Tests for loading and validating the Ames dataset."""

    def test_csv_loads_with_correct_shape(self, raw_dataframe):
        """The raw CSV should have 82 columns."""
        assert raw_dataframe.shape[1] == 82

    def test_id_columns_dropped(self, sample_df):
        """Order and PID should not be present after loading."""
        assert "Order" not in sample_df.columns
        assert "PID" not in sample_df.columns

    def test_target_column_exists(self, sample_df):
        """SalePrice must survive the loading step."""
        assert TARGET_COLUMN in sample_df.columns

    def test_schema_validation_catches_missing_target(self):
        """Validation should raise if the target column is missing."""
        from src.data.ingestion import validate_schema
        df = pd.DataFrame({"A": [1, 2, 3]})
        with pytest.raises(ValueError, match="SalePrice"):
            validate_schema(df)


class TestProfileDataset:
    """Tests for the profiling utility."""

    def test_profiling_returns_expected_keys(self, sample_df):
        from src.data.ingestion import profile_dataset
        profile = profile_dataset(sample_df)
        for key in ["rows", "columns", "numeric_columns", "categorical_columns", "missing_values", "target_stats"]:
            assert key in profile

    def test_profiling_target_stats(self, sample_df):
        from src.data.ingestion import profile_dataset
        profile = profile_dataset(sample_df)
        stats = profile["target_stats"]
        assert stats["mean"] > 0
        assert stats["median"] > 0
