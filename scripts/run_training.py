#!/usr/bin/env python3
"""
CLI entry point for running the training pipeline.

Usage:
    python scripts/run_training.py
    python scripts/run_training.py --data-path data/raw/AmesHousing.csv
    python scripts/run_training.py --skip-tuning          # fast run without hyperparameter search
    python scripts/run_training.py --no-mlflow            # disable MLflow tracking
"""

import argparse
import sys
from pathlib import Path

# Make sure the project root is on sys.path so absolute imports work
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def main():
    parser = argparse.ArgumentParser(
        description="Train the house price prediction model pipeline."
    )
    parser.add_argument(
        "--data-path",
        type=str,
        default=None,
        help="Path to AmesHousing.csv. Defaults to data/raw/AmesHousing.csv.",
    )
    parser.add_argument(
        "--experiment-name",
        type=str,
        default="house-price-prediction",
        help="MLflow experiment name.",
    )
    parser.add_argument(
        "--skip-tuning",
        action="store_true",
        help="Skip hyperparameter tuning (faster).",
    )
    parser.add_argument(
        "--no-mlflow",
        action="store_true",
        help="Disable MLflow experiment tracking.",
    )
    args = parser.parse_args()

    from configs.settings import DATASET_PATH
    data_path = Path(args.data_path) if args.data_path else DATASET_PATH

    from src.pipelines.training_pipeline import run_training_pipeline

    summary = run_training_pipeline(
        data_path=data_path,
        skip_tuning=args.skip_tuning,
        use_mlflow=not args.no_mlflow,
    )

    print(f"\n✅ Training complete — best model: {summary['best_model']}")


if __name__ == "__main__":
    main()
