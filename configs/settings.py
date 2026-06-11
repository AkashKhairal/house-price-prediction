"""
Central configuration for the House Price Prediction system.
All paths, constants, feature lists, and hyperparameter grids are defined here.
"""

from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, List, Any


# ── Project Paths ──────────────────────────────────────────────────────────────

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DATA_RAW_DIR = DATA_DIR / "raw"
DATA_PROCESSED_DIR = DATA_DIR / "processed"
DATA_ARTIFACTS_DIR = DATA_DIR / "artifacts"
MODELS_DIR = PROJECT_ROOT / "models"
MLRUNS_DIR = PROJECT_ROOT / "mlruns"

# Ensure directories exist
for d in [DATA_PROCESSED_DIR, DATA_ARTIFACTS_DIR, MODELS_DIR]:
    d.mkdir(parents=True, exist_ok=True)


# ── Dataset Configuration ──────────────────────────────────────────────────────

DATASET_FILENAME = "AmesHousing.csv"
DATASET_PATH = DATA_RAW_DIR / DATASET_FILENAME
TARGET_COLUMN = "SalePrice"
DROP_COLUMNS = ["Order", "PID"]


# ── ML Constants ───────────────────────────────────────────────────────────────

RANDOM_SEED = 42
TEST_SIZE = 0.2
CV_FOLDS = 5


# ── Feature Definitions ───────────────────────────────────────────────────────

# Quality/Condition ordinal mapping (shared across many columns)
QUALITY_MAP = {"Ex": 5, "Gd": 4, "TA": 3, "Fa": 2, "Po": 1, "None": 0}

# Columns that use the quality mapping
QUALITY_COLUMNS = [
    "Exter Qual", "Exter Cond", "Bsmt Qual", "Bsmt Cond",
    "Heating QC", "Kitchen Qual", "Fireplace Qu",
    "Garage Qual", "Garage Cond", "Pool QC",
]

# Other ordinal mappings
ORDINAL_MAPS = {
    "Lot Shape": {"Reg": 3, "IR1": 2, "IR2": 1, "IR3": 0},
    "Land Slope": {"Gtl": 2, "Mod": 1, "Sev": 0},
    "Bsmt Exposure": {"Gd": 4, "Av": 3, "Mn": 2, "No": 1, "None": 0},
    "BsmtFin Type 1": {"GLQ": 6, "ALQ": 5, "BLQ": 4, "Rec": 3, "LwQ": 2, "Unf": 1, "None": 0},
    "BsmtFin Type 2": {"GLQ": 6, "ALQ": 5, "BLQ": 4, "Rec": 3, "LwQ": 2, "Unf": 1, "None": 0},
    "Garage Finish": {"Fin": 3, "RFn": 2, "Unf": 1, "None": 0},
    "Paved Drive": {"Y": 2, "P": 1, "N": 0},
    "Central Air": {"Y": 1, "N": 0},
    "Street": {"Pave": 1, "Grvl": 0},
    "Functional": {
        "Typ": 7, "Min1": 6, "Min2": 5, "Mod": 4,
        "Maj1": 3, "Maj2": 2, "Sev": 1, "Sal": 0,
    },
}

# Categorical columns where NA genuinely means "None" or "absent"
NA_MEANS_NONE = [
    "Alley", "Bsmt Qual", "Bsmt Cond", "Bsmt Exposure",
    "BsmtFin Type 1", "BsmtFin Type 2",
    "Fireplace Qu", "Garage Type", "Garage Finish",
    "Garage Qual", "Garage Cond",
    "Pool QC", "Fence", "Misc Feature", "Mas Vnr Type",
]

# Numerical columns where NA means zero
NA_MEANS_ZERO = [
    "Mas Vnr Area", "BsmtFin SF 1", "BsmtFin SF 2",
    "Bsmt Unf SF", "Total Bsmt SF", "Bsmt Full Bath",
    "Bsmt Half Bath", "Garage Cars", "Garage Area",
]

# Nominal columns to one-hot encode
NOMINAL_COLUMNS = [
    "MS Zoning", "Alley", "Land Contour", "Lot Config",
    "Neighborhood", "Condition 1", "Condition 2",
    "Bldg Type", "House Style", "Roof Style", "Roof Matl",
    "Exterior 1st", "Exterior 2nd", "Mas Vnr Type",
    "Foundation", "Heating", "Electrical",
    "Garage Type", "Misc Feature", "Sale Type", "Sale Condition",
    "Fence",
]


# ── Hyperparameter Grids ──────────────────────────────────────────────────────

RIDGE_PARAM_GRID = {
    "alpha": [0.01, 0.1, 0.5, 1.0, 5.0, 10.0, 50.0, 100.0],
}

LASSO_PARAM_GRID = {
    "alpha": [0.00001, 0.0001, 0.001, 0.005, 0.01, 0.05, 0.1, 1.0],
}

RF_PARAM_DISTRIBUTIONS = {
    "n_estimators": [100, 200, 300, 400, 500],
    "max_depth": [5, 10, 15, 20, 25, 30, None],
    "min_samples_split": [2, 5, 10, 15, 20],
    "min_samples_leaf": [1, 2, 4, 6, 8, 10],
    "max_features": ["sqrt", "log2", 0.3, 0.5, 0.7],
}

XGB_PARAM_DISTRIBUTIONS = {
    "n_estimators": [100, 200, 300, 400, 500],
    "max_depth": [3, 4, 5, 6, 7, 8, 10, 12],
    "learning_rate": [0.01, 0.03, 0.05, 0.1, 0.15, 0.2, 0.3],
    "subsample": [0.6, 0.7, 0.8, 0.9, 1.0],
    "colsample_bytree": [0.6, 0.7, 0.8, 0.9, 1.0],
    "reg_alpha": [0, 0.1, 0.5, 1.0],
    "reg_lambda": [0, 0.5, 1.0, 1.5, 2.0],
    "min_child_weight": [1, 3, 5, 7],
}


# ── Model Defaults ─────────────────────────────────────────────────────────────

DEFAULT_MODEL_PARAMS = {
    "LinearRegression": {},
    "Ridge": {"alpha": 1.0, "random_state": RANDOM_SEED},
    "Lasso": {"alpha": 0.001, "random_state": RANDOM_SEED, "max_iter": 10000},
    "RandomForest": {
        "n_estimators": 200,
        "max_depth": 15,
        "min_samples_split": 5,
        "random_state": RANDOM_SEED,
        "n_jobs": -1,
    },
    "XGBoost": {
        "n_estimators": 200,
        "max_depth": 5,
        "learning_rate": 0.1,
        "random_state": RANDOM_SEED,
        "n_jobs": -1,
    },
}
