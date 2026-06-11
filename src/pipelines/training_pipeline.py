"""
End-to-end training pipeline.
Orchestrates data loading → profiling → cleaning → feature engineering →
train/test split → model training → hyperparameter tuning → evaluation →
SHAP analysis → artifact persistence.
"""

import time
import json
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Any

from configs.logging_config import setup_logging, get_logger
from configs.settings import (
    DATASET_PATH, TARGET_COLUMN, MODELS_DIR,
    DATA_PROCESSED_DIR, DATA_ARTIFACTS_DIR,
)

logger = get_logger("pipelines.training")


def run_training_pipeline(
    data_path: Path = DATASET_PATH,
    skip_tuning: bool = False,
    use_mlflow: bool = True,
) -> Dict[str, Any]:
    """
    Execute the full training workflow.

    Args:
        data_path: Path to AmesHousing.csv.
        skip_tuning: If True, skip the (slow) hyperparameter search step.
        use_mlflow: Whether to log experiments to MLflow.

    Returns:
        Summary dict with best model name, metrics, and artifact paths.
    """
    setup_logging()
    pipeline_start = time.time()
    logger.info("=" * 70)
    logger.info("  House Price Prediction — Training Pipeline")
    logger.info("=" * 70)

    # ── 1. Data Ingestion ───────────────────────────────────────────────────
    from src.data.ingestion import load_dataset, profile_dataset

    logger.info("\n▸ Stage 1/7: Loading dataset")
    df = load_dataset(data_path)
    profile = profile_dataset(df)

    # ── 2. Missing Values ───────────────────────────────────────────────────
    from src.data.processing import handle_missing_values

    logger.info("\n▸ Stage 2/7: Handling missing values")
    df = handle_missing_values(df)

    # ── 3. Outlier Removal ──────────────────────────────────────────────────
    from src.data.processing import remove_outliers

    logger.info("\n▸ Stage 3/7: Removing outliers")
    df = remove_outliers(df)

    # ── 4. Feature Engineering ──────────────────────────────────────────────
    from src.data.feature_engineering import (
        create_derived_features,
        correlation_analysis,
        remove_low_variance_features,
    )

    logger.info("\n▸ Stage 4/7: Feature engineering")
    df = create_derived_features(df)
    df = correlation_analysis(df, target=TARGET_COLUMN)
    df = remove_low_variance_features(df)

    # ── 5. Encoding + Split ─────────────────────────────────────────────────
    from src.data.processing import (
        encode_features, split_data, scale_features, prepare_target,
    )

    logger.info("\n▸ Stage 5/7: Encoding, splitting, and scaling")
    df = encode_features(df)

    X_train, X_test, y_train_raw, y_test_raw = split_data(df, target_col=TARGET_COLUMN)
    y_train = prepare_target(y_train_raw)
    y_test = prepare_target(y_test_raw)

    X_train_scaled, X_test_scaled, scaler, feature_names = scale_features(X_train, X_test)

    # Persist preprocessor and feature list
    joblib.dump(scaler, MODELS_DIR / "preprocessor.joblib")
    with open(MODELS_DIR / "feature_names.json", "w") as f:
        json.dump(feature_names, f)
    logger.info(f"Preprocessor saved → {MODELS_DIR / 'preprocessor.joblib'}")

    # Save processed data for reproducibility
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(X_train_scaled, columns=feature_names).to_csv(
        DATA_PROCESSED_DIR / "X_train.csv", index=False,
    )
    pd.DataFrame(X_test_scaled, columns=feature_names).to_csv(
        DATA_PROCESSED_DIR / "X_test.csv", index=False,
    )

    # ── 6. Model Training (+ optional tuning) ──────────────────────────────
    from src.models.training import train_all_models, select_best_model

    if skip_tuning:
        logger.info("\n▸ Stage 6/7: Training default models (tuning skipped)")
        models = train_all_models(X_train_scaled, y_train, use_mlflow=use_mlflow)
    else:
        logger.info("\n▸ Stage 6/7: Training default models, then tuning")
        # Train defaults first for a baseline
        default_models = train_all_models(X_train_scaled, y_train, use_mlflow=use_mlflow)

        # Tune hyperparameters
        from src.models.hyperparameter_tuning import tune_all_models
        models = tune_all_models(X_train_scaled, y_train, use_mlflow=use_mlflow)

    # ── 7. Evaluation + SHAP ───────────────────────────────────────────────
    from src.models.evaluation import compare_models, generate_evaluation_plots

    logger.info("\n▸ Stage 7/7: Evaluation and explainability")
    comparison = compare_models(
        models, X_test_scaled, y_test,
        X_train=X_train_scaled, y_train=y_train,
    )

    # Save comparison table
    comparison.to_csv(DATA_ARTIFACTS_DIR / "model_comparison.csv", index=False)

    # Select and persist the best model
    best_name, best_model = select_best_model(
        models, X_test_scaled, y_test, feature_names,
    )

    # Diagnostic plots for the best model
    generate_evaluation_plots(best_model, X_test_scaled, y_test, best_name)

    # SHAP analysis on the best model
    try:
        from src.explainability.shap_analysis import (
            compute_shap_values, generate_shap_plots, get_feature_importance,
        )

        shap_values = compute_shap_values(
            best_model, X_test_scaled, best_name, feature_names,
        )
        generate_shap_plots(shap_values, X_test_scaled, feature_names)
        importance_df = get_feature_importance(best_model, feature_names)
    except Exception as e:
        logger.warning(f"SHAP analysis failed (non-critical): {e}")

    # ── Summary ─────────────────────────────────────────────────────────────
    elapsed = time.time() - pipeline_start
    best_metrics = comparison[comparison["Model"] == best_name].iloc[0].to_dict()

    logger.info("\n" + "=" * 70)
    logger.info("  Pipeline Complete")
    logger.info(f"  Best model : {best_name}")
    logger.info(f"  RMSE       : ${best_metrics['rmse']:,.0f}")
    logger.info(f"  MAE        : ${best_metrics['mae']:,.0f}")
    logger.info(f"  R²         : {best_metrics['r2']:.4f}")
    logger.info(f"  Duration   : {elapsed:.1f}s")
    logger.info("=" * 70)

    print("\n📊 Model Comparison:\n")
    print(comparison.to_string(index=False))

    return {
        "best_model": best_name,
        "metrics": best_metrics,
        "feature_count": len(feature_names),
        "training_rows": len(X_train_scaled),
        "test_rows": len(X_test_scaled),
        "elapsed_seconds": round(elapsed, 1),
    }


if __name__ == "__main__":
    run_training_pipeline()
