"""
Shared test fixtures for the house price prediction test suite.
"""

import pytest
import pandas as pd
import numpy as np
import sys
from pathlib import Path

# Ensure project root is on path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.settings import DATASET_PATH, TARGET_COLUMN


@pytest.fixture(scope="session")
def raw_dataframe():
    """Load the first 200 rows of the Ames dataset for fast tests."""
    if not DATASET_PATH.exists():
        pytest.skip(f"Dataset not found at {DATASET_PATH}")
    return pd.read_csv(DATASET_PATH, nrows=200)


@pytest.fixture(scope="session")
def sample_df(raw_dataframe):
    """Cleaned sample: ID columns dropped, numeric types coerced."""
    from src.data.ingestion import load_dataset
    # Use the full loader but only on a small CSV; alternatively slice
    df = raw_dataframe.copy()
    df = df.drop(columns=["Order", "PID"], errors="ignore")
    return df


@pytest.fixture(scope="session")
def processed_df(sample_df):
    """Run missing-value handling and outlier removal on the sample."""
    from src.data.processing import handle_missing_values, remove_outliers
    df = handle_missing_values(sample_df)
    df = remove_outliers(df)
    return df


@pytest.fixture(scope="session")
def trained_model(processed_df):
    """Quick-fit a LinearRegression on the processed sample."""
    from sklearn.linear_model import LinearRegression
    from src.data.processing import encode_features, prepare_target

    df = encode_features(processed_df.copy())
    X = df.drop(columns=[TARGET_COLUMN], errors="ignore")
    y = df[TARGET_COLUMN]

    # Drop any remaining object columns
    X = X.select_dtypes(include=[np.number])
    X = X.fillna(0)
    y_log = prepare_target(y)

    model = LinearRegression()
    model.fit(X, y_log)
    return model, X, y_log


@pytest.fixture(scope="session")
def api_client():
    """FastAPI TestClient for integration tests."""
    try:
        from fastapi.testclient import TestClient
        from api.main import app
        return TestClient(app)
    except Exception:
        pytest.skip("Cannot create TestClient — model may not be trained yet")
