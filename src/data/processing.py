"""
Data processing module.
Handles missing values, outlier removal, feature encoding, scaling, and train/test splitting.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from typing import Tuple

from configs.logging_config import get_logger
from configs.settings import (
    QUALITY_MAP, QUALITY_COLUMNS, ORDINAL_MAPS,
    NA_MEANS_NONE, NA_MEANS_ZERO, NOMINAL_COLUMNS,
    TARGET_COLUMN, RANDOM_SEED, TEST_SIZE,
)

logger = get_logger("data.processing")


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Handle missing values based on domain knowledge of the Ames dataset.
    Different strategies for different types of missingness.

    Args:
        df: Raw DataFrame with missing values.

    Returns:
        DataFrame with all missing values handled.
    """
    df = df.copy()
    initial_missing = df.isnull().sum().sum()
    logger.info(f"Handling missing values (total: {initial_missing})")

    # 1. Categorical columns where NA means the feature is absent
    for col in NA_MEANS_NONE:
        if col in df.columns:
            df[col] = df[col].fillna("None")

    # 2. Numerical columns where NA means zero
    for col in NA_MEANS_ZERO:
        if col in df.columns:
            df[col] = df[col].fillna(0)

    # 3. Lot Frontage: impute with median grouped by Neighborhood
    if "Lot Frontage" in df.columns:
        df["Lot Frontage"] = df.groupby("Neighborhood")["Lot Frontage"].transform(
            lambda x: x.fillna(x.median())
        )
        # If any neighborhood has all NaN, fill with global median
        df["Lot Frontage"] = df["Lot Frontage"].fillna(df["Lot Frontage"].median())

    # 4. Garage Yr Blt: fill with Year Built as proxy
    if "Garage Yr Blt" in df.columns and "Year Built" in df.columns:
        df["Garage Yr Blt"] = df["Garage Yr Blt"].fillna(df["Year Built"])

    # 5. Remaining categorical: fill with mode
    cat_cols = df.select_dtypes(include=["object"]).columns
    for col in cat_cols:
        if df[col].isnull().any():
            mode_val = df[col].mode()[0] if not df[col].mode().empty else "Unknown"
            df[col] = df[col].fillna(mode_val)
            logger.debug(f"Filled {col} with mode: {mode_val}")

    # 6. Remaining numerical: fill with median
    num_cols = df.select_dtypes(include=[np.number]).columns
    for col in num_cols:
        if df[col].isnull().any():
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val)
            logger.debug(f"Filled {col} with median: {median_val}")

    final_missing = df.isnull().sum().sum()
    logger.info(f"Missing values handled: {initial_missing} → {final_missing}")

    return df


def remove_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove outliers based on domain knowledge and statistical methods.

    Args:
        df: DataFrame to clean.

    Returns:
        DataFrame with outliers removed.
    """
    initial_rows = len(df)
    df = df.copy()

    # Known Ames dataset outliers: very large houses sold cheaply
    if "Gr Liv Area" in df.columns and TARGET_COLUMN in df.columns:
        mask = (df["Gr Liv Area"] > 4000) & (df[TARGET_COLUMN] < 300000)
        outlier_count = mask.sum()
        if outlier_count > 0:
            df = df[~mask]
            logger.info(f"Removed {outlier_count} known outliers (GrLivArea > 4000 & low price)")

    # IQR-based filtering on Lot Area
    if "Lot Area" in df.columns:
        Q1 = df["Lot Area"].quantile(0.25)
        Q3 = df["Lot Area"].quantile(0.75)
        IQR = Q3 - Q1
        upper_bound = Q3 + 3 * IQR  # Using 3x IQR for less aggressive filtering
        mask = df["Lot Area"] > upper_bound
        outlier_count = mask.sum()
        if outlier_count > 0:
            df = df[~mask]
            logger.info(f"Removed {outlier_count} Lot Area outliers (>{upper_bound:,.0f})")

    # Z-score filtering on SalePrice
    if TARGET_COLUMN in df.columns:
        z_scores = np.abs((df[TARGET_COLUMN] - df[TARGET_COLUMN].mean()) / df[TARGET_COLUMN].std())
        mask = z_scores > 3
        outlier_count = mask.sum()
        if outlier_count > 0:
            df = df[~mask]
            logger.info(f"Removed {outlier_count} SalePrice outliers (|z| > 3)")

    final_rows = len(df)
    logger.info(f"Outlier removal: {initial_rows} → {final_rows} rows ({initial_rows - final_rows} removed)")

    return df.reset_index(drop=True)


def encode_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Encode categorical features using ordinal and one-hot encoding.

    Args:
        df: DataFrame with categorical features.

    Returns:
        DataFrame with encoded features.
    """
    df = df.copy()
    initial_cols = len(df.columns)

    # 1. Quality/Condition ordinal encoding
    for col in QUALITY_COLUMNS:
        if col in df.columns:
            df[col] = df[col].map(QUALITY_MAP).fillna(0).astype(int)

    # 2. Other ordinal encodings
    for col, mapping in ORDINAL_MAPS.items():
        if col in df.columns:
            df[col] = df[col].map(mapping).fillna(0).astype(int)

    # 3. MS SubClass: treat as categorical (it's a code, not numeric)
    if "MS SubClass" in df.columns:
        df["MS SubClass"] = df["MS SubClass"].astype(str)

    # 4. One-hot encoding for nominal features
    nominal_present = [col for col in NOMINAL_COLUMNS if col in df.columns]
    # Also include MS SubClass in one-hot encoding
    if "MS SubClass" in df.columns:
        nominal_present.append("MS SubClass")

    df = pd.get_dummies(df, columns=nominal_present, drop_first=True, dtype=int)

    final_cols = len(df.columns)
    logger.info(f"Feature encoding: {initial_cols} → {final_cols} columns")

    return df


def scale_features(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
) -> Tuple[np.ndarray, np.ndarray, StandardScaler, list]:
    """
    Scale numerical features using StandardScaler.
    Fitted on training data only to prevent data leakage.

    Args:
        X_train: Training features.
        X_test: Test features.

    Returns:
        Tuple of (scaled_X_train, scaled_X_test, fitted_scaler, feature_names).
    """
    feature_names = list(X_train.columns)
    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    logger.info(f"Features scaled: {len(feature_names)} features")

    return X_train_scaled, X_test_scaled, scaler, feature_names


def prepare_target(y: pd.Series) -> pd.Series:
    """
    Log-transform the target variable to normalize the right-skewed distribution.

    Args:
        y: Raw SalePrice values.

    Returns:
        Log-transformed target.
    """
    skewness_before = y.skew()
    y_transformed = np.log1p(y)
    skewness_after = y_transformed.skew()

    logger.info(f"Target log-transform: skewness {skewness_before:.4f} → {skewness_after:.4f}")

    return y_transformed


def inverse_transform_target(y_log: np.ndarray) -> np.ndarray:
    """
    Inverse log-transform predictions back to dollar values.

    Args:
        y_log: Log-transformed predictions.

    Returns:
        Dollar-value predictions.
    """
    return np.expm1(y_log)


def split_data(
    df: pd.DataFrame,
    target_col: str = TARGET_COLUMN,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_SEED,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Split data into train and test sets with stratification.

    Args:
        df: Full DataFrame with features and target.
        target_col: Name of the target column.
        test_size: Proportion for the test set.
        random_state: Random seed.

    Returns:
        Tuple of (X_train, X_test, y_train, y_test).
    """
    X = df.drop(columns=[target_col])
    y = df[target_col]

    # Stratify on binned Overall Qual to maintain quality distribution
    strat_col = None
    if "Overall Qual" in X.columns:
        strat_col = pd.qcut(df["Overall Qual"], q=5, duplicates="drop", labels=False)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=strat_col,
    )

    logger.info(f"Train/test split: {len(X_train)} train, {len(X_test)} test")

    return X_train, X_test, y_train, y_test
