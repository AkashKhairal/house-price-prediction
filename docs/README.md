# Technical Documentation

## Data Dictionary — Ames Housing Dataset

The dataset contains **2,930 observations** describing residential properties in Ames, Iowa, sold between 2006 and 2010. It includes **82 columns** (80 features + 2 identifiers).

### Identifier Columns (dropped during ingestion)

| Column | Description |
|--------|-------------|
| `Order` | Observation number |
| `PID` | Parcel identification number |

### Target Variable

| Column | Type | Description |
|--------|------|-------------|
| `SalePrice` | Continuous | Sale price in USD |

### Numerical Features (38 columns)

| Column | Description | Typical Range |
|--------|-------------|---------------|
| `MS SubClass` | Building class (treated as categorical) | 20–190 |
| `Lot Frontage` | Linear feet of street connected to property | 21–313 |
| `Lot Area` | Lot size in square feet | 1,300–215,245 |
| `Overall Qual` | Overall material and finish quality | 1–10 |
| `Overall Cond` | Overall condition rating | 1–9 |
| `Year Built` | Original construction date | 1872–2010 |
| `Year Remod/Add` | Remodel date (= Year Built if none) | 1950–2010 |
| `Mas Vnr Area` | Masonry veneer area (sq ft) | 0–1,600 |
| `BsmtFin SF 1` | Type 1 finished basement (sq ft) | 0–5,644 |
| `BsmtFin SF 2` | Type 2 finished basement (sq ft) | 0–1,526 |
| `Bsmt Unf SF` | Unfinished basement area (sq ft) | 0–2,336 |
| `Total Bsmt SF` | Total basement area (sq ft) | 0–6,110 |
| `1st Flr SF` | First floor area | 334–5,095 |
| `2nd Flr SF` | Second floor area | 0–2,065 |
| `Low Qual Fin SF` | Low quality finished area | 0–1,064 |
| `Gr Liv Area` | Above grade living area | 334–5,642 |
| `Bsmt Full Bath` | Basement full bathrooms | 0–3 |
| `Bsmt Half Bath` | Basement half bathrooms | 0–2 |
| `Full Bath` | Full bathrooms above grade | 0–4 |
| `Half Bath` | Half bathrooms above grade | 0–2 |
| `Bedroom AbvGr` | Bedrooms above grade | 0–8 |
| `Kitchen AbvGr` | Kitchens above grade | 0–3 |
| `TotRms AbvGrd` | Total rooms above grade | 2–15 |
| `Fireplaces` | Number of fireplaces | 0–4 |
| `Garage Yr Blt` | Year garage was built | 1895–2207 |
| `Garage Cars` | Garage car capacity | 0–5 |
| `Garage Area` | Garage area (sq ft) | 0–1,418 |
| `Wood Deck SF` | Wood deck area | 0–1,424 |
| `Open Porch SF` | Open porch area | 0–742 |
| `Enclosed Porch` | Enclosed porch area | 0–1,012 |
| `3Ssn Porch` | Three-season porch area | 0–508 |
| `Screen Porch` | Screen porch area | 0–576 |
| `Pool Area` | Pool area (sq ft) | 0–800 |
| `Misc Val` | Value of miscellaneous feature | 0–17,000 |
| `Mo Sold` | Month sold | 1–12 |
| `Yr Sold` | Year sold | 2006–2010 |

### Categorical Features (43 columns)

Quality/condition features use an ordinal scale: **Ex** (Excellent) > **Gd** (Good) > **TA** (Typical/Average) > **Fa** (Fair) > **Po** (Poor).

---

## Model Selection Rationale

| Model | Why selected |
|-------|-------------|
| **Linear Regression** | Baseline — interpretable, fast, establishes a performance floor |
| **Ridge (L2)** | Handles multicollinearity from one-hot-encoded features |
| **Lasso (L1)** | Automatic feature selection via coefficient shrinkage |
| **Random Forest** | Captures non-linear relationships, robust to outliers |
| **XGBoost** | State-of-the-art gradient boosting, typically best performer on tabular data |

---

## Hyperparameter Tuning Methodology

- **Grid Search** (Ridge, Lasso) — exhaustive search over alpha values since the search space is small (8 values each).
- **Randomized Search** (Random Forest, XGBoost) — 50 iterations sampling from parameter distributions since the combined grid would be too large for exhaustive search.
- All searches use **5-fold cross-validation** with `neg_root_mean_squared_error` scoring.
- Results are logged to MLflow for reproducibility.

---

## SHAP Interpretation Guide

**SHAP (SHapley Additive exPlanations)** assigns each feature an importance value for a particular prediction.

- **Summary plot** (beeswarm): Each dot is one data point. Horizontal position = SHAP value (impact on prediction). Color = feature value (red = high, blue = low).
- **Bar plot**: Mean absolute SHAP value per feature — global importance ranking.
- **Dependence plots**: How a single feature's value affects predictions, coloured by the most interacting feature.
- **Single prediction**: The API returns per-feature SHAP contributions for each prediction, showing which features pushed the price up or down.

### Key insights from the Ames dataset (typical):

1. **Overall Qual** — strongest predictor; each quality point adds ~$15-20k
2. **Gr Liv Area** — more living area = higher price (diminishing returns above ~3,000 sq ft)
3. **Garage Cars** — proxy for house size and neighborhood quality
4. **Year Built** — newer houses command a premium
5. **Neighborhood** — location matters; NridgHt and StoneBr are premium areas
