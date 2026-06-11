"""
Inference pipeline.
Loads the trained model, preprocessor, and feature definitions so the FastAPI
backend can accept raw user input and return dollar-value predictions.
"""

import json
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Any, List, Optional

from configs.logging_config import get_logger
from configs.settings import (
    MODELS_DIR, QUALITY_MAP, ORDINAL_MAPS,
    QUALITY_COLUMNS, NOMINAL_COLUMNS, TARGET_COLUMN,
)

logger = get_logger("pipelines.inference")


class InferencePipeline:
    """
    Stateful pipeline that mirrors training-time preprocessing and predicts
    on new data. Designed to be instantiated once at API startup.
    """

    def __init__(self) -> None:
        self.model = None
        self.scaler = None
        self.feature_names: List[str] = []
        self.model_type: str = ""
        self._loaded = False

    # ── Loading ─────────────────────────────────────────────────────────────

    def load(self, models_dir: Path = MODELS_DIR) -> None:
        """Load model, scaler, and feature list from disk."""
        model_path = models_dir / "best_model.joblib"
        scaler_path = models_dir / "preprocessor.joblib"
        features_path = models_dir / "feature_names.json"

        if not model_path.exists():
            raise FileNotFoundError(f"No model found at {model_path}")

        self.model = joblib.load(model_path)
        self.model_type = type(self.model).__name__

        if scaler_path.exists():
            self.scaler = joblib.load(scaler_path)

        if features_path.exists():
            with open(features_path) as f:
                self.feature_names = json.load(f)

        self._loaded = True
        logger.info(
            f"Inference pipeline loaded: {self.model_type}, "
            f"{len(self.feature_names)} features"
        )

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    # ── Preprocessing ───────────────────────────────────────────────────────

    def preprocess(self, raw_input: Dict[str, Any]) -> np.ndarray:
        """
        Transform a raw feature dict (from API request) into the scaled
        numpy array expected by the model.

        The keys in ``raw_input`` use snake_case (API convention).  They are
        mapped back to the space-separated names used during training before
        encoding.
        """
        # Map API snake_case keys → original Ames column names
        col_map = {
            "overall_qual": "Overall Qual",
            "overall_cond": "Overall Cond",
            "gr_liv_area": "Gr Liv Area",
            "garage_cars": "Garage Cars",
            "garage_area": "Garage Area",
            "total_bsmt_sf": "Total Bsmt SF",
            "first_flr_sf": "1st Flr SF",
            "second_flr_sf": "2nd Flr SF",
            "full_bath": "Full Bath",
            "half_bath": "Half Bath",
            "bsmt_full_bath": "Bsmt Full Bath",
            "bsmt_half_bath": "Bsmt Half Bath",
            "year_built": "Year Built",
            "year_remod_add": "Year Remod/Add",
            "mas_vnr_area": "Mas Vnr Area",
            "fireplaces": "Fireplaces",
            "bsmt_fin_sf_1": "BsmtFin SF 1",
            "wood_deck_sf": "Wood Deck SF",
            "open_porch_sf": "Open Porch SF",
            "lot_area": "Lot Area",
            "lot_frontage": "Lot Frontage",
            "neighborhood": "Neighborhood",
            "exter_qual": "Exter Qual",
            "kitchen_qual": "Kitchen Qual",
            "bsmt_qual": "Bsmt Qual",
            "ms_zoning": "MS Zoning",
            "bldg_type": "Bldg Type",
            "house_style": "House Style",
            "central_air": "Central Air",
            "yr_sold": "Yr Sold",
            "bedroom_abvgr": "Bedroom AbvGr",
            "totrms_abvgrd": "TotRms AbvGrd",
            "garage_finish": "Garage Finish",
            "fireplace_qu": "Fireplace Qu",
            "garage_type": "Garage Type",
            "pool_area": "Pool Area",
        }

        # Build row with Ames-style column names, using sensible defaults
        defaults = self._sensible_defaults()
        row: Dict[str, Any] = dict(defaults)

        for api_key, value in raw_input.items():
            ames_key = col_map.get(api_key)
            if ames_key:
                row[ames_key] = value

        df = pd.DataFrame([row])

        # Apply same ordinal + one-hot encoding used during training
        for col in QUALITY_COLUMNS:
            if col in df.columns:
                df[col] = df[col].map(QUALITY_MAP).fillna(0).astype(int)
        for col, mapping in ORDINAL_MAPS.items():
            if col in df.columns:
                df[col] = df[col].map(mapping).fillna(0).astype(int)

        # Derived features (mirrors feature_engineering.py)
        if all(c in df.columns for c in ["Total Bsmt SF", "1st Flr SF", "2nd Flr SF"]):
            df["TotalSF"] = df["Total Bsmt SF"] + df["1st Flr SF"] + df["2nd Flr SF"]
        bath_cols = ["Full Bath", "Half Bath", "Bsmt Full Bath", "Bsmt Half Bath"]
        if all(c in df.columns for c in bath_cols):
            df["TotalBathrooms"] = df["Full Bath"] + 0.5 * df["Half Bath"] + df["Bsmt Full Bath"] + 0.5 * df["Bsmt Half Bath"]
        porch_cols = ["Open Porch SF", "Enclosed Porch", "3Ssn Porch", "Screen Porch"]
        if all(c in df.columns for c in porch_cols):
            df["TotalPorchSF"] = df["Open Porch SF"] + df["Enclosed Porch"] + df["3Ssn Porch"] + df["Screen Porch"]
        if "Year Built" in df.columns and "Yr Sold" in df.columns:
            df["HouseAge"] = df["Yr Sold"] - df["Year Built"]
        if "Year Remod/Add" in df.columns and "Yr Sold" in df.columns:
            df["RemodAge"] = df["Yr Sold"] - df["Year Remod/Add"]
        if "Year Remod/Add" in df.columns and "Year Built" in df.columns:
            df["IsRemodeled"] = (df["Year Remod/Add"] != df["Year Built"]).astype(int)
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
        if "Overall Qual" in df.columns and "Overall Cond" in df.columns:
            df["QualCondProduct"] = df["Overall Qual"] * df["Overall Cond"]
        if "Gr Liv Area" in df.columns and "Overall Qual" in df.columns:
            df["LivAreaQual"] = df["Gr Liv Area"] * df["Overall Qual"]

        # One-hot encode nominal columns
        nominal_present = [c for c in NOMINAL_COLUMNS if c in df.columns]
        if "MS SubClass" in df.columns:
            df["MS SubClass"] = df["MS SubClass"].astype(str)
            nominal_present.append("MS SubClass")
        df = pd.get_dummies(df, columns=nominal_present, drop_first=True, dtype=int)

        # Align columns to the training feature set (single concat, avoids fragmentation)
        missing_cols = [col for col in self.feature_names if col not in df.columns]
        if missing_cols:
            zeros = pd.DataFrame(0, index=df.index, columns=missing_cols)
            df = pd.concat([df, zeros], axis=1)
        df = df.reindex(columns=self.feature_names, fill_value=0)

        # Scale
        if self.scaler is not None:
            return self.scaler.transform(df)
        return df.values

    # ── Prediction ──────────────────────────────────────────────────────────

    def predict(self, features: np.ndarray) -> float:
        """Predict and inverse-log-transform back to USD."""
        log_pred = self.model.predict(features)[0]
        return float(np.expm1(log_pred))

    def predict_batch(self, features: np.ndarray) -> List[float]:
        """Batch predict."""
        log_preds = self.model.predict(features)
        return [float(np.expm1(p)) for p in log_preds]

    # ── Explanation ─────────────────────────────────────────────────────────

    def explain(self, features: np.ndarray) -> Dict:
        """Return SHAP-based explanation for a single prediction."""
        from src.explainability.shap_analysis import explain_single_prediction
        return explain_single_prediction(
            self.model, features, self.feature_names, self.model_type,
        )

    # ── Defaults ────────────────────────────────────────────────────────────

    @staticmethod
    def _sensible_defaults() -> Dict[str, Any]:
        """Median / mode values from the training set used as fill-ins."""
        return {
            "MS SubClass": 20,
            "MS Zoning": "RL",
            "Lot Frontage": 69.0,
            "Lot Area": 10084,
            "Street": "Pave",
            "Alley": "None",
            "Lot Shape": "Reg",
            "Land Contour": "Lvl",
            "Utilities": "AllPub",
            "Lot Config": "Inside",
            "Land Slope": "Gtl",
            "Neighborhood": "NAmes",
            "Condition 1": "Norm",
            "Condition 2": "Norm",
            "Bldg Type": "1Fam",
            "House Style": "1Story",
            "Overall Qual": 6,
            "Overall Cond": 5,
            "Year Built": 1973,
            "Year Remod/Add": 1994,
            "Roof Style": "Gable",
            "Roof Matl": "CompShg",
            "Exterior 1st": "VinylSd",
            "Exterior 2nd": "VinylSd",
            "Mas Vnr Type": "None",
            "Mas Vnr Area": 0.0,
            "Exter Qual": "TA",
            "Exter Cond": "TA",
            "Foundation": "PConc",
            "Bsmt Qual": "TA",
            "Bsmt Cond": "TA",
            "Bsmt Exposure": "No",
            "BsmtFin Type 1": "Unf",
            "BsmtFin SF 1": 0,
            "BsmtFin Type 2": "Unf",
            "BsmtFin SF 2": 0,
            "Bsmt Unf SF": 0,
            "Total Bsmt SF": 992,
            "Heating": "GasA",
            "Heating QC": "TA",
            "Central Air": "Y",
            "Electrical": "SBrkr",
            "1st Flr SF": 1087,
            "2nd Flr SF": 0,
            "Low Qual Fin SF": 0,
            "Gr Liv Area": 1464,
            "Bsmt Full Bath": 0,
            "Bsmt Half Bath": 0,
            "Full Bath": 2,
            "Half Bath": 0,
            "Bedroom AbvGr": 3,
            "Kitchen AbvGr": 1,
            "Kitchen Qual": "TA",
            "TotRms AbvGrd": 6,
            "Functional": "Typ",
            "Fireplaces": 0,
            "Fireplace Qu": "None",
            "Garage Type": "Attchd",
            "Garage Yr Blt": 1973,
            "Garage Finish": "Unf",
            "Garage Cars": 2,
            "Garage Area": 472,
            "Garage Qual": "TA",
            "Garage Cond": "TA",
            "Paved Drive": "Y",
            "Wood Deck SF": 0,
            "Open Porch SF": 28,
            "Enclosed Porch": 0,
            "3Ssn Porch": 0,
            "Screen Porch": 0,
            "Pool Area": 0,
            "Pool QC": "None",
            "Fence": "None",
            "Misc Feature": "None",
            "Misc Val": 0,
            "Mo Sold": 6,
            "Yr Sold": 2010,
            "Sale Type": "WD ",
            "Sale Condition": "Normal",
        }
