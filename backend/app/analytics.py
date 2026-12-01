
import pandas as pd
from functools import lru_cache

from backend.app.data_loader import load_clean_data


# ============================================================
# LOAD ANALYTICS DATA
# ============================================================

@lru_cache(maxsize=1)
def get_analytics_data():

    data = load_clean_data()

    data["Date"] = pd.to_datetime(
        data["Date"],
        errors="coerce"
    )

    data["Sales"] = pd.to_numeric(
        data["Sales"],
        errors="coerce"
    ).fillna(0)

    data["Customers"] = pd.to_numeric(
        data["Customers"],
        errors="coerce"
    ).fillna(0)

    return data.dropna(subset=["Date"])


# ============================================================
# OVERALL SALES SUMMARY
# ============================================================

def get_sales_summary():

    df = get_analytics_data()

    return {
        "total_sales": round(float(df["Sales"].sum()), 2),

        "average_sales": round(float(df["Sales"].mean()), 2),

        "total_customers": int(df["Customers"].sum()),

        "average_customers": round(
            float(df["Customers"].mean()), 2
        ),

        "total_stores": int(df["Store"].nunique()),

        "total_records": int(len(df)),

        "open_days": int((df["Open"] == 1).sum()),

        "closed_days": int((df["Open"] == 0).sum()),

        "start_date": df["Date"].min().strftime("%Y-%m-%d"),

        "end_date": df["Date"].max().strftime("%Y-%m-%d")
    }


# ============================================================
# SALES TREND
# ============================================================

def get_sales_trend():

    df = get_analytics_data()

    trend = (
        df.groupby("Date", as_index=False)
        .agg(
            total_sales=("Sales", "sum"),
            total_customers=("Customers", "sum")
        )
        .sort_values("Date")
    )

    trend["Date"] = trend["Date"].dt.strftime("%Y-%m-%d")

    return trend.to_dict(orient="records")


# ============================================================
# TOP PERFORMING STORES
# ============================================================

def get_top_stores(limit=10):

    df = get_analytics_data()

    limit = max(1, min(int(limit), 100))

    top_stores = (
        df.groupby("Store", as_index=False)
        .agg(
            total_sales=("Sales", "sum"),
            average_sales=("Sales", "mean"),
            total_customers=("Customers", "sum")
        )
        .sort_values(
            "total_sales",
            ascending=False
        )
        .head(limit)
    )

    return top_stores.to_dict(orient="records")


# ============================================================
# INDIVIDUAL STORE ANALYSIS
# ============================================================

def get_store_analysis(store_id):

    df = get_analytics_data()

    store_df = df[df["Store"] == store_id].copy()

    if store_df.empty:
        raise ValueError(
            f"Store ID {store_id} was not found."
        )

    return {
        "store_id": int(store_id),

        "total_sales": round(
            float(store_df["Sales"].sum()), 2
        ),

        "average_sales": round(
            float(store_df["Sales"].mean()), 2
        ),

        "total_customers": int(
            store_df["Customers"].sum()
        ),

        "average_customers": round(
            float(store_df["Customers"].mean()), 2
        ),

        "open_days": int(
            (store_df["Open"] == 1).sum()
        ),

        "closed_days": int(
            (store_df["Open"] == 0).sum()
        ),

        "total_records": int(len(store_df))
    }


# ============================================================
# PROMOTION ANALYSIS
# ============================================================

def get_promotion_analysis():

    df = get_analytics_data()

    promotion = (
        df.groupby("Promo", as_index=False)
        .agg(
            total_sales=("Sales", "sum"),
            average_sales=("Sales", "mean"),
            total_customers=("Customers", "sum"),
            record_count=("Sales", "count")
        )
    )

    results = []

    for _, row in promotion.iterrows():

        results.append({
            "promotion": int(row["Promo"]),

            "promotion_status": (
                "Promotion Active"
                if int(row["Promo"]) == 1
                else "No Promotion"
            ),

            "total_sales": round(
                float(row["total_sales"]), 2
            ),

            "average_sales": round(
                float(row["average_sales"]), 2
            ),

            "total_customers": int(
                row["total_customers"]
            ),

            "record_count": int(
                row["record_count"]
            )
        })

    return results


# ============================================================
# SALES BY STORE TYPE
# ============================================================

def get_store_type_analysis():

    df = get_analytics_data()

    result = (
        df.groupby("StoreType", as_index=False)
        .agg(
            total_sales=("Sales", "sum"),
            average_sales=("Sales", "mean"),
            total_customers=("Customers", "sum"),
            store_count=("Store", "nunique")
        )
        .sort_values("total_sales", ascending=False)
    )

    return result.to_dict(orient="records")


# ============================================================
# SALES BY DAY OF WEEK
# ============================================================

def get_weekday_analysis():

    df = get_analytics_data()

    result = (
        df.groupby("DayOfWeek", as_index=False)
        .agg(
            total_sales=("Sales", "sum"),
            average_sales=("Sales", "mean"),
            total_customers=("Customers", "sum")
        )
        .sort_values("DayOfWeek")
    )

    return result.to_dict(orient="records")
