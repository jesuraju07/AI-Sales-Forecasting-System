
from fastapi import FastAPI, HTTPException, Query

from backend.app.schemas import (
    PredictionRequest,
    PredictionResponse,
    HealthResponse
)

from backend.app.prediction import predict_sales

from backend.app.analytics import (
    get_sales_summary,
    get_sales_trend,
    get_top_stores,
    get_store_analysis,
    get_promotion_analysis,
    get_store_type_analysis,
    get_weekday_analysis
)


# ============================================================
# FASTAPI APPLICATION
# ============================================================

app = FastAPI(
    title="AI Sales Forecasting System API",
    description=(
        "Backend API for sales prediction, "
        "store analytics and sales intelligence."
    ),
    version="1.0.0"
)


# ============================================================
# ROOT ENDPOINT
# ============================================================

@app.get("/")
def home():

    return {
        "message": "AI Sales Forecasting System API",
        "status": "Running",
        "documentation": "/docs"
    }


# ============================================================
# HEALTH CHECK
# ============================================================

@app.get(
    "/health",
    response_model=HealthResponse
)
def health_check():

    return HealthResponse(
        status="Healthy",
        message="AI Sales Forecasting API is running."
    )


# ============================================================
# SALES PREDICTION
# ============================================================

@app.post(
    "/api/v1/predict",
    response_model=PredictionResponse
)
def sales_prediction(request: PredictionRequest):

    try:

        result = predict_sales(request)

        return result

    except ValueError as error:

        raise HTTPException(
            status_code=404,
            detail=str(error)
        )

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(error)}"
        )


# ============================================================
# SALES SUMMARY
# ============================================================

@app.get("/api/v1/analytics/summary")
def sales_summary():

    try:

        return get_sales_summary()

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )


# ============================================================
# SALES TREND
# ============================================================

@app.get("/api/v1/analytics/trend")
def sales_trend():

    try:

        return get_sales_trend()

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )


# ============================================================
# TOP STORES
# ============================================================

@app.get("/api/v1/analytics/top-stores")
def top_stores(
    limit: int = Query(default=10, ge=1, le=100)
):

    try:

        return get_top_stores(limit)

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )


# ============================================================
# INDIVIDUAL STORE ANALYSIS
# ============================================================

@app.get("/api/v1/analytics/store/{store_id}")
def store_analysis(store_id: int):

    try:

        return get_store_analysis(store_id)

    except ValueError as error:

        raise HTTPException(
            status_code=404,
            detail=str(error)
        )

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )


# ============================================================
# PROMOTION ANALYSIS
# ============================================================

@app.get("/api/v1/analytics/promotions")
def promotion_analysis():

    try:

        return get_promotion_analysis()

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )


# ============================================================
# STORE TYPE ANALYSIS
# ============================================================

@app.get("/api/v1/analytics/store-types")
def store_type_analysis():

    try:

        return get_store_type_analysis()

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )


# ============================================================
# WEEKDAY ANALYSIS
# ============================================================

@app.get("/api/v1/analytics/weekdays")
def weekday_analysis():

    try:

        return get_weekday_analysis()

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )
