
from datetime import date
from typing import Literal

from pydantic import BaseModel, Field


# ============================================================
# SALES PREDICTION REQUEST
# ============================================================

class PredictionRequest(BaseModel):

    store_id: int = Field(
        ...,
        ge=1,
        description="Rossmann store ID"
    )

    prediction_date: date = Field(
        ...,
        description="Date for sales prediction"
    )

    promo: int = Field(
        ...,
        ge=0,
        le=1,
        description="Promotion status: 0 or 1"
    )

    school_holiday: int = Field(
        ...,
        ge=0,
        le=1,
        description="School holiday status: 0 or 1"
    )

    state_holiday: Literal[
        "None",
        "Public Holiday",
        "Easter Holiday",
        "Christmas Holiday"
    ] = "None"


# ============================================================
# SALES PREDICTION RESPONSE
# ============================================================

class PredictionResponse(BaseModel):

    store_id: int

    prediction_date: date

    predicted_sales: float

    model_name: str

    currency_note: str = (
        "Sales are reported in the original Rossmann dataset units."
    )


# ============================================================
# API HEALTH RESPONSE
# ============================================================

class HealthResponse(BaseModel):

    status: str

    message: str
