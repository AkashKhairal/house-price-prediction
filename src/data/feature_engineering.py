"""
Feature engineering module.
Creates derived features from the Ames Housing dataset, runs correlation
analysis, and removes near-zero-variance columns.
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from configs.logging_config import get_logger
from configs.settings import TARGET_COLUMN, DATA_ARTIFACTS_DIR

logger = get_logger("data.feature_engineering")


def create_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Engineer new features from existing columns.

    Combines related measurements into higher-signal predictors
    and adds binary indicators for key amenities.

    Args:
        df: DataFrame after missing-value handling.

    Returns:
        DataFrame with new feature columns appended.
    """
    df = df.copy()
    n_before = len(df.columns)

    # Total living square footage (basement + both floors)
    if all(c in df.columns for c in ["Total Bsmt SF", "1st Flr SF", "2nd Flr SF"]):
        df["TotalSF"] = df["Total Bsmt SF"] + df["1st Flr SF"] + df["2nd Flr SF"]

    # Aggregate bathroom count (half baths weighted at 0.5)
    bath_cols = ["Full Bath", "Half Bath", "Bsmt Full Bath", "Bsmt Half Bath"]
    if all(c in df.columns for c in bath_cols):
        df["TotalBathrooms"] = (
            df["Full Bath"]
            + 0.5 * df["Half Bath"]
            + df["Bsmt Full Bath"]
            + 0.5 * df["Bsmt Half Bath"]
        )

    # Combined porch area
    porch_cols = ["Open Porch SF", "Enclosed Porch", "3Ssn Porch", "Screen Porch"]
    if all(c in df.columns for c in porch_cols):
        df["TotalPorchSF"] = (
            df["Open Porch SF"]
            + df["Enclosed Porch"]
            + df["3Ssn Porch"]
            + df["Screen Porch"]
        )

    # Age-related features
    if "Year Built" in df.columns and "Yr Sold" in df.columns:
        df["HouseAge"] = df["Yr Sold"] - df["Year Built"]
    if "Year Remod/Add" in df.columns and "Yr Sold" in df.columns:
        df["RemodAge"] = df["Yr Sold"] - df["Year Remod/Add"]
    if "Year Remod/Add" in df.columns and "Year Built" in df.columns:
        df["IsRemodeled"] = (df["Year Remod/Add"] != df["Year Built"]).astype(int)

    # Binary indicators for presence of amenities
    if "Garage Area" in df.columns:
        df["HasGarage"] = (df["Garage Area"] > 0).astype(int)
    if "Pool Area" in df.columns:
        df["HasPool"] = (df["Pool Area"] > 0).astype(int)
    if "Fireplaces" in df.columns:
        df["HasFireplace"] = (df["Fireplaces"] > 0).astype(int)
    if "Total Bsmt SF" in df.columns:
        df["HasBasement"] = (df["Total Bsmt SF"] > 0).astype(int)
    if "2nd Flr SF" in df.columns:
        df["Has2ndFloor"] = (df["2nd Flr SF"] > 0).astype(int)

    # Interaction features
    if "Overall Qual" in df.columns and "Overall Cond" in df.columns:
        df["QualCondProduct"] = df["Overall Qual"] * df["Overall Cond"]
    if "Gr Liv Area" in df.columns and "Overall Qual" in df.columns:
        df["LivAreaQual"] = df["Gr Liv Area"] * df["Overall Qual"]

    n_new = len(df.columns) - n_before
    logger.info(f"Created {n_new} derived features ({n_before} → {len(df.columns)} columns)")

    return df


def correlation_analysis(
    df: pd.DataFrame,
    target: str = TARGET_COLUMN,
    save_dir: Path = DATA_ARTIFACTS_DIR,
) -> pd.DataFrame:
    """
    Compute Pearson correlation matrix, log top features, and save a heatmap.

    Also identifies pairs of features with inter-correlation > 0.95 and
    drops the one less correlated with the target.

    Args:
        df: DataFrame with numerical features + target.
        target: Name of the target column.
        save_dir: Where to save the heatmap image.

    Returns:
        DataFrame with highly inter-correlated features removed.
    """
    df = df.copy()
    numeric_df = df.select_dtypes(include=[np.number])

    if target not in numeric_df.columns:
        logger.warning(f"Target '{target}' not in numeric columns — skipping correlation analysis")
        return df

    corr_matrix = numeric_df.corr()

    # Log top-20 correlations with target
    target_corr = corr_matrix[target].drop(target).abs().sort_values(ascending=False)
    logger.info(f"Top-20 features by |correlation| with {target}:")
    for feat, val in target_corr.head(20).items():
        logger.info(f"  {feat}: {val:.4f}")

    # Save heatmap of the top-25 features for readability
    save_dir.mkdir(parents=True, exist_ok=True)
    top_features = target_corr.head(25).index.tolist() + [target]
    fig, ax = plt.subplots(figsize=(14, 12))
    sns.heatmap(
        numeric_df[top_features].corr(),
        annot=True, fmt=".2f", cmap="coolwarm",
        square=True, linewidths=0.5, ax=ax,
        annot_kws={"size": 7},
    )
    ax.set_title("Correlation Heatmap — Top 25 Features", fontsize=14)
    plt.tight_layout()
    fig.savefig(save_dir / "correlation_heatmap.png", dpi=150)
    plt.close(fig)
    logger.info(f"Saved correlation heatmap → {save_dir / 'correlation_heatmap.png'}")

    # Drop one of any pair with inter-correlation > 0.95
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape, dtype=bool), k=1))
    to_drop = set()
    for col in upper.columns:
        high_corr = upper.index[upper[col].abs() > 0.95].tolist()
        for hc in high_corr:
            # Keep whichever is more correlated with target
            if col == target or hc == target:
                continue
            if abs(corr_matrix.loc[col, target]) >= abs(corr_matrix.loc[hc, target]):
                to_drop.add(hc)
            else:
                to_drop.add(col)

    if to_drop:
        logger.info(f"Dropping {len(to_drop)} features with inter-correlation > 0.95: {to_drop}")
        df = df.drop(columns=list(to_drop), errors="ignore")
    else:
        logger.info("No feature pairs with inter-correlation > 0.95 found")

    return df


def remove_low_variance_features(
    df: pd.DataFrame,
    threshold: float = 0.01,
) -> pd.DataFrame:
    """
    Remove near-zero-variance features.

    A feature is dropped when a single value dominates more than
    (1 - threshold) of the rows (e.g., `Utilities` is nearly all "AllPub").

    Args:
        df: DataFrame to filter.
        threshold: Minimum ratio of the *second-most-common* value.

    Returns:
        Filtered DataFrame.
    """
    df = df.copy()
    dropped = []

    for col in df.columns:
        if col == TARGET_COLUMN:
            continue
        # For numeric columns use variance; for others use value counts
        if df[col].dtype in [np.float64, np.int64, float, int]:
            if df[col].var() == 0:
                dropped.append(col)
                continue
        freq = df[col].value_counts(normalize=True)
        if freq.iloc[0] >= (1 - threshold):
            dropped.append(col)

    if dropped:
        logger.info(f"Removed {len(dropped)} low-variance features: {dropped}")
        df = df.drop(columns=dropped)
    else:
        logger.info("No low-variance features found")

    return df
