"""
Pydantic request / response schemas for the prediction API.
"""

from pydantic import BaseModel, Field
from typing import List, Optional
from enum import Enum


# ── Enums for constrained string fields ────────────────────────────────────────

class ExterQualEnum(str, Enum):
    Ex = "Ex"
    Gd = "Gd"
    TA = "TA"
    Fa = "Fa"
    Po = "Po"


class BsmtQualEnum(str, Enum):
    Ex = "Ex"
    Gd = "Gd"
    TA = "TA"
    Fa = "Fa"
    Po = "Po"
    none = "None"


class KitchenQualEnum(str, Enum):
    Ex = "Ex"
    Gd = "Gd"
    TA = "TA"
    Fa = "Fa"
    Po = "Po"


class CentralAirEnum(str, Enum):
    Y = "Y"
    N = "N"


# ── Request schemas ────────────────────────────────────────────────────────────

class HouseFeatures(BaseModel):
    """Simplified input schema exposing the ~25 most impactful features."""

    overall_qual: int = Field(6, ge=1, le=10, description="Overall material and finish quality (1-10)")
    gr_liv_area: int = Field(1464, ge=300, le=6000, description="Above grade living area (sq ft)")
    garage_cars: int = Field(2, ge=0, le=5, description="Size of garage in car capacity")
    garage_area: int = Field(472, ge=0, le=1500, description="Garage area (sq ft)")
    total_bsmt_sf: int = Field(992, ge=0, le=6000, description="Total basement area (sq ft)")
    first_flr_sf: int = Field(1087, ge=300, le=5000, description="First floor area (sq ft)")
    second_flr_sf: int = Field(0, ge=0, le=3000, description="Second floor area (sq ft)")
    full_bath: int = Field(2, ge=0, le=5, description="Full bathrooms above grade")
    half_bath: int = Field(0, ge=0, le=3, description="Half bathrooms above grade")
    year_built: int = Field(1973, ge=1870, le=2026, description="Year built")
    year_remod_add: int = Field(1994, ge=1870, le=2026, description="Year remodeled (same as built if never remodeled)")
    mas_vnr_area: float = Field(0, ge=0, le=2000, description="Masonry veneer area (sq ft)")
    fireplaces: int = Field(0, ge=0, le=4, description="Number of fireplaces")
    bsmt_fin_sf_1: int = Field(0, ge=0, le=6000, description="Type 1 finished basement (sq ft)")
    wood_deck_sf: int = Field(0, ge=0, le=1500, description="Wood deck area (sq ft)")
    open_porch_sf: int = Field(28, ge=0, le=750, description="Open porch area (sq ft)")
    lot_area: int = Field(10084, ge=1000, le=200000, description="Lot size (sq ft)")
    lot_frontage: float = Field(69.0, ge=20, le=400, description="Linear feet of street connected to property")
    bedroom_abvgr: int = Field(3, ge=0, le=10, description="Bedrooms above grade")
    neighborhood: str = Field("NAmes", description="Physical location within Ames city")
    exter_qual: ExterQualEnum = Field(ExterQualEnum.TA, description="Exterior material quality")
    kitchen_qual: KitchenQualEnum = Field(KitchenQualEnum.TA, description="Kitchen quality")
    bsmt_qual: BsmtQualEnum = Field(BsmtQualEnum.TA, description="Basement height quality")
    ms_zoning: str = Field("RL", description="General zoning classification")
    bldg_type: str = Field("1Fam", description="Type of dwelling")
    house_style: str = Field("1Story", description="Style of dwelling")
    central_air: CentralAirEnum = Field(CentralAirEnum.Y, description="Central air conditioning")

    model_config = {"json_schema_extra": {
        "examples": [{
            "overall_qual": 7,
            "gr_liv_area": 1500,
            "garage_cars": 2,
            "total_bsmt_sf": 1000,
            "year_built": 2005,
            "neighborhood": "NridgHt",
        }]
    }}


class BatchPredictionRequest(BaseModel):
    houses: List[HouseFeatures] = Field(..., max_length=100)


# ── Response schemas ───────────────────────────────────────────────────────────

class FeatureContribution(BaseModel):
    feature: str
    contribution: float


class PredictionResponse(BaseModel):
    predicted_price: float
    confidence_lower: float
    confidence_upper: float
    top_features: List[FeatureContribution]


class BatchPredictionResponse(BaseModel):
    predictions: List[PredictionResponse]


class ModelInfoResponse(BaseModel):
    model_name: str
    metrics: dict
    feature_count: int
    training_rows: Optional[int] = None


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_type: Optional[str] = None
