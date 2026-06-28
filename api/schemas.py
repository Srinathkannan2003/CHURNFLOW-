"""
Pydantic schemas for the prediction API.
Validated on every request — bad inputs are rejected before reaching the model.
"""

from pydantic import BaseModel, Field, field_validator, model_validator
from typing import Optional, List
from enum import Enum


class ContractType(str, Enum):
    month_to_month = "Month-to-month"
    one_year       = "One year"
    two_year       = "Two year"


class InternetService(str, Enum):
    fiber = "Fiber optic"
    dsl   = "DSL"
    none  = "No"


class PaymentMethod(str, Enum):
    electronic = "Electronic check"
    mailed     = "Mailed check"
    bank       = "Bank transfer (automatic)"
    credit     = "Credit card (automatic)"


class CustomerFeatures(BaseModel):
    """Single customer feature vector for churn prediction."""
    # Demographics
    gender:         str   = Field(..., pattern="^(Male|Female)$")
    SeniorCitizen:  int   = Field(..., ge=0, le=1)
    Partner:        str   = Field(..., pattern="^(Yes|No)$")
    Dependents:     str   = Field(..., pattern="^(Yes|No)$")

    # Account info
    tenure:         int   = Field(..., ge=0, le=72,    description="Months with company")
    Contract:       ContractType
    PaperlessBilling: str = Field(..., pattern="^(Yes|No)$")
    PaymentMethod:  PaymentMethod

    # Charges
    MonthlyCharges: float = Field(..., gt=0, le=200,   description="Monthly bill in USD")
    TotalCharges:   float = Field(..., ge=0,            description="Total billed to date")

    # Services
    PhoneService:   str   = Field(..., pattern="^(Yes|No)$")
    MultipleLines:  str   = Field(..., pattern="^(Yes|No|No phone service)$")
    InternetService: InternetService
    OnlineSecurity:  str  = Field(..., pattern="^(Yes|No|No internet service)$")
    OnlineBackup:    str  = Field(..., pattern="^(Yes|No|No internet service)$")
    DeviceProtection:str  = Field(..., pattern="^(Yes|No|No internet service)$")
    TechSupport:     str  = Field(..., pattern="^(Yes|No|No internet service)$")
    StreamingTV:     str  = Field(..., pattern="^(Yes|No|No internet service)$")
    StreamingMovies: str  = Field(..., pattern="^(Yes|No|No internet service)$")

    @field_validator("TotalCharges")
    @classmethod
    def total_gte_monthly(cls, v, info):
        if "MonthlyCharges" in info.data and v > 0:
            if v < info.data["MonthlyCharges"] * 0.8:
                raise ValueError(
                    "TotalCharges should be >= MonthlyCharges for existing customers"
                )
        return v

    model_config = {"use_enum_values": True}


class PredictionRequest(BaseModel):
    customer: CustomerFeatures
    customer_id: Optional[str] = Field(None, description="Optional client-side ID for logging")


class PredictionResponse(BaseModel):
    customer_id:      Optional[str]
    churn_prediction: int          = Field(..., description="1 = will churn, 0 = will not churn")
    churn_probability:float        = Field(..., ge=0.0, le=1.0)
    retention_probability: float   = Field(..., ge=0.0, le=1.0)
    risk_tier:        str          = Field(..., description="low | medium | high")
    model_version:    str
    model_name:       str


class BatchPredictionRequest(BaseModel):
    customers: List[CustomerFeatures] = Field(..., min_length=1, max_length=1000)
    request_id: Optional[str] = None


class BatchPredictionResponse(BaseModel):
    request_id:  Optional[str]
    predictions: List[PredictionResponse]
    total:       int
    churn_count: int
    churn_rate:  float


class HealthResponse(BaseModel):
    status:        str
    model_loaded:  bool
    model_name:    str
    model_version: str
    roc_auc:       float
    uptime_seconds:float


class DriftStatusResponse(BaseModel):
    overall_drift:    bool
    drift_score:      float
    drifted_features: List[str]
    target_shift:     float
    retrain_triggered:bool
    last_checked:     str
