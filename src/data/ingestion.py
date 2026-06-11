"""
Data ingestion module.
Handles loading the Ames Housing dataset, schema validation, and basic profiling.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Any

from configs.logging_config import get_logger
from configs.settings import DROP_COLUMNS, TARGET_COLUMN

logger = get_logger("data.ingestion")


# Expected columns in the Ames Housing dataset (all 82)
EXPECTED_COLUMNS = [
    "Order", "PID", "MS SubClass", "MS Zoning", "Lot Frontage", "Lot Area",
    "Street", "Alley", "Lot Shape", "Land Contour", "Utilities", "Lot Config",
    "Land Slope", "Neighborhood", "Condition 1", "Condition 2", "Bldg Type",
    "House Style", "Overall Qual", "Overall Cond", "Year Built", "Year Remod/Add",
    "Roof Style", "Roof Matl", "Exterior 1st", "Exterior 2nd", "Mas Vnr Type",
    "Mas Vnr Area", "Exter Qual", "Exter Cond", "Foundation", "Bsmt Qual",
    "Bsmt Cond", "Bsmt Exposure", "BsmtFin Type 1", "BsmtFin SF 1",
    "BsmtFin Type 2", "BsmtFin SF 2", "Bsmt Unf SF", "Total Bsmt SF",
    "Heating", "Heating QC", "Central Air", "Electrical", "1st Flr SF",
    "2nd Flr SF", "Low Qual Fin SF", "Gr Liv Area", "Bsmt Full Bath",
    "Bsmt Half Bath", "Full Bath", "Half Bath", "Bedroom AbvGr",
    "Kitchen AbvGr", "Kitchen Qual", "TotRms AbvGrd", "Functional",
    "Fireplaces", "Fireplace Qu", "Garage Type", "Garage Yr Blt",
    "Garage Finish", "Garage Cars", "Garage Area", "Garage Qual",
    "Garage Cond", "Paved Drive", "Wood Deck SF", "Open Porch SF",
    "Enclosed Porch", "3Ssn Porch", "Screen Porch", "Pool Area", "Pool QC",
    "Fence", "Misc Feature", "Misc Val", "Mo Sold", "Yr Sold", "Sale Type",
    "Sale Condition", "SalePrice",
]


def load_dataset(path: Path) -> pd.DataFrame:
    """
    Load the Ames Housing dataset from CSV.

    Args:
        path: Path to the AmesHousing.csv file.

    Returns:
        Raw DataFrame with ID columns dropped.

    Raises:
        FileNotFoundError: If the dataset file doesn't exist.
        ValueError: If schema validation fails.
    """
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path}")

    logger.info(f"Loading dataset from {path}")
    df = pd.read_csv(path)

    # Validate schema
    validate_schema(df)

    # Drop ID columns that aren't features
    df = df.drop(columns=DROP_COLUMNS, errors="ignore")
    logger.info(f"Dropped ID columns: {DROP_COLUMNS}")

    # Force numeric types where appropriate
    df = _coerce_numeric_types(df)

    logger.info(f"Dataset loaded: {df.shape[0]} rows × {df.shape[1]} columns")
    return df


def validate_schema(df: pd.DataFrame) -> None:
    """
    Validate that the loaded DataFrame has the expected columns.

    Args:
        df: Raw DataFrame to validate.

    Raises:
        ValueError: If critical columns are missing.
    """
    missing_cols = set(EXPECTED_COLUMNS) - set(df.columns)
    if missing_cols:
        logger.warning(f"Missing columns in dataset: {missing_cols}")
        # Only raise if target is missing
        if TARGET_COLUMN in missing_cols:
            raise ValueError(f"Target column '{TARGET_COLUMN}' is missing from the dataset")

    extra_cols = set(df.columns) - set(EXPECTED_COLUMNS)
    if extra_cols:
        logger.info(f"Extra columns found (will be kept): {extra_cols}")

    logger.info("Schema validation passed")


def _coerce_numeric_types(df: pd.DataFrame) -> pd.DataFrame:
    """
    Ensure numeric columns are properly typed.
    Some numeric columns may have been read as strings due to missing values.
    """
    numeric_cols_to_check = [
        "Lot Frontage", "Mas Vnr Area", "Garage Yr Blt",
        "BsmtFin SF 1", "BsmtFin SF 2", "Bsmt Unf SF",
        "Total Bsmt SF", "Bsmt Full Bath", "Bsmt Half Bath",
        "Garage Cars", "Garage Area",
    ]

    for col in numeric_cols_to_check:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def profile_dataset(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Generate a profiling report for the dataset.

    Args:
        df: DataFrame to profile.

    Returns:
        Dictionary with profiling statistics.
    """
    # Missing value summary
    missing = df.isnull().sum()
    missing_pct = (missing / len(df) * 100).round(2)
    missing_report = missing[missing > 0].to_dict()
    missing_pct_report = missing_pct[missing_pct > 0].to_dict()

    # Target statistics
    target_stats = {}
    if TARGET_COLUMN in df.columns:
        target = df[TARGET_COLUMN]
        target_stats = {
            "mean": round(target.mean(), 2),
            "median": round(target.median(), 2),
            "std": round(target.std(), 2),
            "min": round(target.min(), 2),
            "max": round(target.max(), 2),
            "skewness": round(target.skew(), 4),
        }

    profile = {
        "rows": df.shape[0],
        "columns": df.shape[1],
        "numeric_columns": len(df.select_dtypes(include=[np.number]).columns),
        "categorical_columns": len(df.select_dtypes(include=["object"]).columns),
        "missing_values": missing_report,
        "missing_pct": missing_pct_report,
        "total_missing_cells": int(missing.sum()),
        "target_stats": target_stats,
    }

    # Log profiling summary
    logger.info(f"Dataset shape: {profile['rows']} rows × {profile['columns']} columns")
    logger.info(f"Numeric: {profile['numeric_columns']}, Categorical: {profile['categorical_columns']}")
    logger.info(f"Total missing cells: {profile['total_missing_cells']}")

    if missing_report:
        logger.info("Columns with missing values:")
        for col, count in sorted(missing_report.items(), key=lambda x: x[1], reverse=True)[:10]:
            logger.info(f"  {col}: {count} ({missing_pct_report[col]}%)")

    if target_stats:
        logger.info(f"Target ({TARGET_COLUMN}): mean=${target_stats['mean']:,.0f}, "
                     f"median=${target_stats['median']:,.0f}, skewness={target_stats['skewness']}")

    return profile
