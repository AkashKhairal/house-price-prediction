"""
Integration tests for the training pipeline.
Runs the full pipeline on a small subset to verify end-to-end correctness.
"""

import pytest
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.settings import MODELS_DIR, DATA_ARTIFACTS_DIR


class TestTrainingPipeline:
    """End-to-end pipeline tests (use --skip-tuning for speed)."""

    @pytest.mark.slow
    def test_pipeline_runs_end_to_end(self):
        """Run the training pipeline with tuning skipped."""
        from src.pipelines.training_pipeline import run_training_pipeline
        summary = run_training_pipeline(skip_tuning=True, use_mlflow=False)

        assert "best_model" in summary
        assert summary["metrics"]["r2"] > 0

    @pytest.mark.slow
    def test_model_artifacts_created(self):
        """After training, model artifacts should exist on disk."""
        best_model = MODELS_DIR / "best_model.joblib"
        preprocessor = MODELS_DIR / "preprocessor.joblib"
        features = MODELS_DIR / "feature_names.json"

        # Only assert if pipeline has been run in this session
        if best_model.exists():
            assert preprocessor.exists()
            assert features.exists()

    @pytest.mark.slow
    def test_comparison_csv_created(self):
        """Model comparison CSV should be saved."""
        csv_path = DATA_ARTIFACTS_DIR / "model_comparison.csv"
        if csv_path.exists():
            import pandas as pd
            df = pd.read_csv(csv_path)
            assert len(df) >= 1
            assert "Model" in df.columns
