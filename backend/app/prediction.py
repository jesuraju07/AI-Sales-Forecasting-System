
from datetime import date
from functools import lru_cache

import pandas as pd

from backend.app.data_loader import (
    load_store_data,
    load_model_files
)

from backend.app.schemas import (
    PredictionRequest,
    PredictionResponse
)


# ============================================================
# LOAD MODEL AND STORE DATA
# ============================================================

@lru_cache(maxsize=1)
def load_prediction_resources():

    store_data = load_store_data()

    trained_model, feature_columns = load_model_files()

    return store_data, trained_model, feature_columns


# ============================================================
# SAFE NUMBER CONVERSION
# ============================================================

def safe_number(value, default=0):

    try:

        if pd.isna(value):
            return default

        return float(value)

    except (TypeError, ValueError):

        return default


# ============================================================
# GET STORE INFORMATION
# ============================================================

def get_store_record(store_id):

    store_data, _, _ = load_prediction_resources()

    selected_store = store_data[
        store_data["Store"] == store_id
    ]

    if selected_store.empty:

        raise ValueError(
            f"Store ID {store_id} was not found."
        )

    return selected_store.iloc[0]


# ============================================================
# PREPARE MODEL FEATURES
# ============================================================

def prepare_prediction_features(request: PredictionRequest):

    store = get_store_record(request.store_id)

    # Convert Python date into Pandas Timestamp
    prediction_date = pd.Timestamp(
        request.prediction_date
    )

    # Date information
    year = prediction_date.year
    month = prediction_date.month
    day = prediction_date.day

    # Rossmann weekday: Monday=1, Sunday=7
    day_of_week = prediction_date.weekday() + 1

    week_of_year = int(
        prediction_date.isocalendar().week
    )

    # Store information
    competition_distance = safe_number(
        store.get("CompetitionDistance", 0)
    )

    competition_month = safe_number(
        store.get("CompetitionOpenSinceMonth", 0)
    )

    competition_year = safe_number(
        store.get("CompetitionOpenSinceYear", 0)
    )

    promo2 = safe_number(
        store.get("Promo2", 0)
    )

    promo2_week = safe_number(
        store.get("Promo2SinceWeek", 0)
    )

    promo2_year = safe_number(
        store.get("Promo2SinceYear", 0)
    )

    # ========================================================
    # COMPETITION DURATION
    # ========================================================

    competition_open_months = 0

    if competition_year > 0 and competition_month > 0:

        competition_open_months = max(
            0,
            (year - int(competition_year)) * 12
            + month - int(competition_month)
        )

    # ========================================================
    # PROMO2 ACTIVE MONTH
    # ========================================================

    promo_interval = store.get(
        "PromoInterval", ""
    )

    if pd.isna(promo_interval):
        promo_interval = ""

    promo_months = [
        item.strip()
        for item in str(promo_interval).split(",")
        if item.strip()
    ]

    # Compare year and week chronologically.
    # This avoids incorrect activation around year boundaries.

    promo2_started = (
        int(promo2) == 1
        and promo2_year > 0
        and promo2_week > 0
        and (
            year > int(promo2_year)
            or (
                year == int(promo2_year)
                and week_of_year >= int(promo2_week)
            )
        )
    )

    promo2_active = (
        promo2_started
        and prediction_date.strftime("%b") in promo_months
    )

    # ========================================================
    # STORE CATEGORY INFORMATION
    # ========================================================

    store_type = str(
        store.get("StoreType", "a")
    )

    assortment = str(
        store.get("Assortment", "a")
    )

    # ========================================================
    # STATE HOLIDAY MAPPING
    # ========================================================

    holiday_mapping = {
        "None": "0",
        "Public Holiday": "a",
        "Easter Holiday": "b",
        "Christmas Holiday": "c"
    }

    holiday_code = holiday_mapping[
        request.state_holiday
    ]

    # ========================================================
    # BUILD EXACT 30 MODEL FEATURES
    # ========================================================

    values = {

        "Store": request.store_id,

        "DayOfWeek": day_of_week,

        "Open": 1,

        "Promo": request.promo,

        "SchoolHoliday": request.school_holiday,

        "CompetitionDistance": competition_distance,

        "CompetitionOpenSinceMonth": competition_month,

        "CompetitionOpenSinceYear": competition_year,

        "Promo2": promo2,

        "Promo2SinceWeek": promo2_week,

        "Promo2SinceYear": promo2_year,

        "Year": year,

        "Month": month,

        "Day": day,

        "WeekOfYear": week_of_year,

        "Quarter": prediction_date.quarter,

        "DayOfYear": prediction_date.dayofyear,

        "IsWeekend": int(day_of_week >= 6),

        "IsMonthStart": int(prediction_date.is_month_start),

        "IsMonthEnd": int(prediction_date.is_month_end),

        "IsPromo2Month": int(promo2_active),

        "CompetitionOpenMonths": competition_open_months,

        "StateHoliday_a": int(holiday_code == "a"),

        "StateHoliday_b": int(holiday_code == "b"),

        "StateHoliday_c": int(holiday_code == "c"),

        "StoreType_b": int(store_type == "b"),

        "StoreType_c": int(store_type == "c"),

        "StoreType_d": int(store_type == "d"),

        "Assortment_b": int(assortment == "b"),

        "Assortment_c": int(assortment == "c")
    }

    # ========================================================
    # MATCH EXACT TRAINING FEATURE ORDER
    # ========================================================

    _, _, feature_columns = load_prediction_resources()

    input_df = pd.DataFrame(
        [[values.get(column, 0) for column in feature_columns]],
        columns=feature_columns
    )

    input_df = input_df.apply(
        pd.to_numeric,
        errors="coerce"
    ).fillna(0)

    return input_df


# ============================================================
# GENERATE SALES PREDICTION
# ============================================================

def predict_sales(request: PredictionRequest):

    _, trained_model, _ = load_prediction_resources()

    input_features = prepare_prediction_features(
        request
    )

    prediction = trained_model.predict(
        input_features
    )

    predicted_sales = max(
        0.0,
        float(prediction[0])
    )

    return PredictionResponse(
        store_id=request.store_id,
        prediction_date=request.prediction_date,
        predicted_sales=round(predicted_sales, 2),
        model_name="Decision Tree Regressor"
    )
