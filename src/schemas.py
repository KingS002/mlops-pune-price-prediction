from pydantic import BaseModel, Field
from typing import Optional

class PropertyInput(BaseModel):
    property_type: int = Field(..., description="Number of bedrooms (e.g., 1, 2, 3)")
    area: float = Field(..., description="Area in square feet")
    sub_area: str = Field(..., description="Location sub-area (e.g., 'kothrud', 'baner')")
    description: Optional[str] = Field(default="", description="Text description of the property")
    clubhouse: int = Field(..., description="1 if present, 0 otherwise")
    school: int = Field(..., description="1 if present, 0 otherwise")
    hospital: int = Field(..., description="1 if present, 0 otherwise")
    mall: int = Field(..., description="1 if present, 0 otherwise")
    park: int = Field(..., description="1 if present, 0 otherwise")
    pool: int = Field(..., description="1 if present, 0 otherwise")
    gym: int = Field(..., description="1 if present, 0 otherwise")

class PriceResponse(BaseModel):
    predicted_price: float
    lower_bound: float
    upper_bound: float
    features_used: int

class HealthResponse(BaseModel):
    status: str

class ModelInfoResponse(BaseModel):
    model_type: str
    vectorizer_vocab_size: int
    interval_margin: float

# UCI Real Estate Valuation API schemas

class UCIPropertyInput(BaseModel):
    transaction_date: float = Field(
        ..., description="Transaction date expressed as a decimal year"
    )
    house_age: float = Field(
        ..., ge=0, description="Age of the house in years"
    )
    distance_to_mrt: float = Field(
        ..., ge=0, description="Distance to nearest MRT station"
    )
    convenience_stores: int = Field(
        ..., ge=0, description="Number of nearby convenience stores"
    )
    latitude: float = Field(
        ..., ge=0, le=90, description="Property latitude"
    )
    longitude: float = Field(
        ..., ge=0, le=180, description="Property longitude"
    )


class UCIPredictionResponse(BaseModel):
    predicted_price: float
    unit: str
    features_used: int


class UCIModelInfoResponse(BaseModel):
    model_type: str
    dataset: str
    features: list[str]
    training_samples: int | None
    testing_samples: int | None
    mae: float | None
    rmse: float | None
    r2: float | None
