
# ============================================================
# AI SALES FORECASTING SYSTEM
# Complete Streamlit Application
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go

from pathlib import Path
from datetime import timedelta

# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="AI Sales Forecasting System",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# 2. PROJECT PATHS
# ============================================================

PROJECT_PATH = Path(__file__).resolve().parent

DATA_PATH = PROJECT_PATH / "data" / "processed"
MODEL_PATH = PROJECT_PATH / "models"

CLEAN_DATA = DATA_PATH / "sales_cleaned.csv"
FEATURE_DATA = DATA_PATH / "sales_features.csv"

BEST_MODEL = MODEL_PATH / "best_sales_model.pkl"
FEATURE_COLUMNS = MODEL_PATH / "feature_columns.pkl"

MODEL_COMPARISON = (
    MODEL_PATH / "mlflow_four_model_comparison.csv"
)

# ============================================================
# 3. CUSTOM DESIGN
# ============================================================

st.markdown("""
<style>

.stApp {
    background-color: #f4f7fb;
}

[data-testid="stSidebar"] {
    background-color: #14213d;
}

[data-testid="stSidebar"] * {
    color: white !important;
}

.main-title {
    font-size: 35px;
    font-weight: 800;
    color: #17365D;
}

.subtitle {
    font-size: 16px;
    color: #64748b;
}

[data-testid="stMetric"] {
    background-color: white;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #e2e8f0;
    box-shadow: 0 3px 10px rgba(0,0,0,0.04);
}

[data-testid="stMetricValue"] {
    color: #17365D;
    font-weight: bold;
}

div.stButton > button {
    background-color: #2563eb;
    color: white;
    border-radius: 8px;
    border: none;
    padding: 10px 20px;
    font-weight: bold;
}

div.stButton > button:hover {
    background-color: #1d4ed8;
    color: white;
}

</style>
""", unsafe_allow_html=True)

# ============================================================
# 4. LOAD PROJECT DATA
# ============================================================

@st.cache_data
def load_clean_data():

    if not CLEAN_DATA.exists():
        raise FileNotFoundError(
            f"Missing file: {CLEAN_DATA}"
        )

    data = pd.read_csv(CLEAN_DATA)

    data["Date"] = pd.to_datetime(
        data["Date"],
        errors="coerce"
    )

    return data


@st.cache_data
def load_feature_data():

    if not FEATURE_DATA.exists():
        raise FileNotFoundError(
            f"Missing file: {FEATURE_DATA}"
        )

    return pd.read_csv(FEATURE_DATA)


@st.cache_resource
def load_model_files():

    if not BEST_MODEL.exists():
        raise FileNotFoundError(
            f"Missing model: {BEST_MODEL}"
        )

    if not FEATURE_COLUMNS.exists():
        raise FileNotFoundError(
            f"Missing feature file: {FEATURE_COLUMNS}"
        )

    trained_model = joblib.load(BEST_MODEL)

    features = joblib.load(FEATURE_COLUMNS)

    return trained_model, features


@st.cache_data
def load_model_comparison():

    if not MODEL_COMPARISON.exists():
        return pd.DataFrame()

    return pd.read_csv(MODEL_COMPARISON)


# Handle missing files and loading errors

try:

    df = load_clean_data()

    feature_df = load_feature_data()

    model, feature_columns = load_model_files()

    comparison_df = load_model_comparison()

except Exception as error:

    st.error("Unable to load the application files.")

    st.exception(error)

    st.info(
        "Check that your data and model files are saved "
        "inside the correct project folders."
    )

    st.stop()


# ============================================================
# 5. DATA PREPARATION
# ============================================================

df = df.dropna(subset=["Date", "Sales"])

df["Store"] = pd.to_numeric(
    df["Store"], errors="coerce"
)

df = df.dropna(subset=["Store"])

df["Store"] = df["Store"].astype(int)

df["Sales"] = pd.to_numeric(
    df["Sales"], errors="coerce"
)

df = df.dropna(subset=["Sales"])

if df.empty:
    st.error("No valid sales records were found.")
    st.stop()

if "Open" not in df.columns:
    st.error("The cleaned dataset is missing the Open column.")
    st.stop()

# ============================================================
# 6. HELPER FUNCTIONS
# ============================================================

def safe_number(value, default=0):

    try:

        if pd.isna(value):
            return default

        return float(value)

    except (TypeError, ValueError):

        return default


def get_store_record(store_id):

    store_data = df[df["Store"] == store_id]

    if store_data.empty:
        raise ValueError("Selected store was not found.")

    return store_data.sort_values("Date").iloc[-1]


def prepare_prediction_features(
    store_id,
    prediction_date,
    promo,
    school_holiday,
    state_holiday
):

    store = get_store_record(store_id)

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

    # Competition duration
    competition_open_months = 0

    if competition_year > 0 and competition_month > 0:

        competition_open_months = max(
            0,
            (year - int(competition_year)) * 12
            + month - int(competition_month)
        )

    # Promo2 active month
    promo_interval = store.get(
        "PromoInterval", ""
    )

    if pd.isna(promo_interval):
        promo_interval = ""

    promo_months = [
        item.strip()
        for item in str(promo_interval).split(",")
    ]

    promo2_active = (
        int(promo2) == 1
        and year >= int(promo2_year)
        and week_of_year >= int(promo2_week)
        and prediction_date.strftime("%b") in promo_months
    )

    # Store category information
    store_type = str(
        store.get("StoreType", "a")
    )

    assortment = str(
        store.get("Assortment", "a")
    )

    # State holiday mapping
    holiday_code = {
        "None": "0",
        "Public Holiday": "a",
        "Easter Holiday": "b",
        "Christmas Holiday": "c"
    }[state_holiday]

    # Build the exact 30 model features
    values = {

        "Store": store_id,

        "DayOfWeek": day_of_week,

        "Open": 1,

        "Promo": promo,

        "SchoolHoliday": school_holiday,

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

    # Use exact training feature order
    input_df = pd.DataFrame(
        [[values.get(col, 0) for col in feature_columns]],
        columns=feature_columns
    )

    input_df = input_df.apply(
        pd.to_numeric,
        errors="coerce"
    ).fillna(0)

    return input_df


# ============================================================
# 7. SIDEBAR NAVIGATION
# ============================================================

st.sidebar.markdown("# 📊 AI SALES")
st.sidebar.markdown("### Forecasting Intelligence")

st.sidebar.divider()

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "🏠 Dashboard Overview",
        "📈 Sales Analysis",
        "🏬 Store Analysis",
        "🤖 Model Performance",
        "🔮 Sales Prediction",
        "📂 Dataset Explorer"
    ]
)

st.sidebar.divider()

st.sidebar.markdown(
    "**Machine Learning Model**"
)

st.sidebar.success(
    "Decision Tree Regressor"
)

st.sidebar.caption(
    "Developed using Python, Scikit-learn, "
    "MLflow and Streamlit"
)


# ============================================================
# 8. DASHBOARD OVERVIEW
# ============================================================

if page == "🏠 Dashboard Overview":

    st.markdown(
        '<div class="main-title">'
        '📊 AI Sales Forecasting System'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Intelligent Business Analytics and Sales Insights'
        '</div>',
        unsafe_allow_html=True
    )

    st.divider()

    total_sales = df["Sales"].sum()

    average_sales = df["Sales"].mean()

    total_stores = df["Store"].nunique()

    total_records = len(df)

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "💰 Total Sales",
        f"{total_sales:,.0f}"
    )

    col2.metric(
        "📊 Average Sales",
        f"{average_sales:,.0f}"
    )

    col3.metric(
        "🏬 Total Stores",
        f"{total_stores:,}"
    )

    col4.metric(
        "📁 Total Records",
        f"{total_records:,}"
    )

    st.divider()

    st.subheader("📈 Historical Sales Trend")

    daily_sales = (
        df.groupby("Date", as_index=False)["Sales"]
        .sum()
    )

    fig = px.line(
        daily_sales,
        x="Date",
        y="Sales",
        title="Daily Total Sales",
        template="plotly_white"
    )

    fig.update_layout(
        hovermode="x unified"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("🏆 Top 10 Stores")

        top_stores = (
            df.groupby("Store")["Sales"]
            .sum()
            .nlargest(10)
            .reset_index()
        )

        fig = px.bar(
            top_stores,
            x="Store",
            y="Sales",
            color="Sales",
            title="Top Performing Stores",
            template="plotly_white"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with col2:

        st.subheader("📅 Sales by Weekday")

        weekday_sales = (
            df.groupby("DayOfWeek", as_index=False)["Sales"]
            .mean()
        )

        fig = px.bar(
            weekday_sales,
            x="DayOfWeek",
            y="Sales",
            title="Average Sales by Weekday",
            template="plotly_white"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )


# ============================================================
# 9. SALES ANALYSIS
# ============================================================

elif page == "📈 Sales Analysis":

    st.title("📈 Sales Analysis")

    st.write(
        "Explore sales trends and patterns over time."
    )

    col1, col2 = st.columns(2)

    min_date = df["Date"].min().date()
    max_date = df["Date"].max().date()

    with col1:

        start_date = st.date_input(
            "Start Date",
            value=min_date,
            min_value=min_date,
            max_value=max_date
        )

    with col2:

        end_date = st.date_input(
            "End Date",
            value=max_date,
            min_value=min_date,
            max_value=max_date
        )

    if start_date > end_date:

        st.error("Start date must be before end date.")

    else:

        filtered = df[
            (df["Date"] >= pd.Timestamp(start_date))
            & (df["Date"] <= pd.Timestamp(end_date))
        ]

        if filtered.empty:

            st.warning("No records found for this date range.")

        else:

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Total Sales",
                f"{filtered['Sales'].sum():,.0f}"
            )

            col2.metric(
                "Average Sales",
                f"{filtered['Sales'].mean():,.0f}"
            )

            col3.metric(
                "Records",
                f"{len(filtered):,}"
            )

            monthly = (
                filtered.assign(
                    Month=filtered["Date"].dt.to_period("M").astype(str)
                )
                .groupby("Month", as_index=False)["Sales"]
                .sum()
            )

            fig = px.bar(
                monthly,
                x="Month",
                y="Sales",
                title="Monthly Sales",
                template="plotly_white"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            weekly = (
                filtered.groupby("DayOfWeek", as_index=False)["Sales"]
                .mean()
            )

            fig = px.bar(
                weekly,
                x="DayOfWeek",
                y="Sales",
                title="Average Sales by Weekday",
                template="plotly_white"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )


# ============================================================
# 10. STORE ANALYSIS
# ============================================================

elif page == "🏬 Store Analysis":

    st.title("🏬 Store Performance Analysis")

    store_sales = (
        df.groupby("Store", as_index=False)["Sales"]
        .sum()
        .sort_values("Sales", ascending=False)
    )

    fig = px.bar(
        store_sales.head(20),
        x="Store",
        y="Sales",
        color="Sales",
        title="Top 20 Stores by Total Sales",
        template="plotly_white"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    selected_store = st.selectbox(
        "Select a Store",
        sorted(df["Store"].unique())
    )

    store_data = df[
        df["Store"] == selected_store
    ].sort_values("Date")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Sales",
        f"{store_data['Sales'].sum():,.0f}"
    )

    col2.metric(
        "Average Sales",
        f"{store_data['Sales'].mean():,.0f}"
    )

    col3.metric(
        "Sales Records",
        f"{len(store_data):,}"
    )

    fig = px.line(
        store_data,
        x="Date",
        y="Sales",
        title=f"Historical Sales - Store {selected_store}",
        template="plotly_white"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


# ============================================================
# 11. MODEL PERFORMANCE
# ============================================================

elif page == "🤖 Model Performance":

    st.title("🤖 Machine Learning Model Performance")

    st.write(
        "Comparison of the four trained regression models."
    )

    if comparison_df.empty:

        st.warning(
            "Model comparison file was not found."
        )

    else:

        comparison_df = comparison_df.sort_values(
            "RMSE"
        )

        best = comparison_df.iloc[0]

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Best Model",
            best["Model"]
        )

        col2.metric(
            "Best RMSE",
            f"{best['RMSE']:,.2f}"
        )

        col3.metric(
            "Best R²",
            f"{best['R2']:.4f}"
        )

        st.subheader("Model Comparison Table")

        st.dataframe(
            comparison_df.style.format({
                "MAE": "{:,.2f}",
                "RMSE": "{:,.2f}",
                "MAPE": "{:.2f}%",
                "R2": "{:.4f}"
            }),
            use_container_width=True
        )

        col1, col2 = st.columns(2)

        with col1:

            fig = px.bar(
                comparison_df,
                x="Model",
                y="RMSE",
                color="Model",
                title="RMSE Comparison (Lower is Better)",
                template="plotly_white"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        with col2:

            fig = px.bar(
                comparison_df,
                x="Model",
                y="R2",
                color="Model",
                title="R² Comparison (Higher is Better)",
                template="plotly_white"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        st.success(
            f"Best model based on RMSE: {best['Model']}"
        )

        st.info(
            "Model metrics were calculated using a sampled "
            "test dataset. Compare models using the same "
            "validation data when making final decisions."
        )


# ============================================================
# 12. SALES PREDICTION
# ============================================================

elif page == "🔮 Sales Prediction":

    st.title("🔮 Daily Sales Prediction")

    st.write(
        "Select store and business conditions to estimate daily sales."
    )

    st.info(
        "The model uses store information, calendar features, "
        "promotions and holiday information."
    )

    store_ids = sorted(
        df["Store"].unique()
    )

    col1, col2 = st.columns(2)

    # Default date: one day after the last training date
    default_date = (
        df["Date"].max().date() + timedelta(days=1)
    )

    with col1:

        selected_store = st.selectbox(
            "🏬 Select Store",
            store_ids
        )

        selected_date = st.date_input(
            "📅 Select Prediction Date",
            value=default_date
        )

        promo_choice = st.selectbox(
            "🎯 Is Promotion Active?",
            ["No", "Yes"]
        )

    with col2:

        school_choice = st.selectbox(
            "🏫 Is School Holiday?",
            ["No", "Yes"]
        )

        holiday_choice = st.selectbox(
            "🎉 State Holiday",
            [
                "None",
                "Public Holiday",
                "Easter Holiday",
                "Christmas Holiday"
            ]
        )

        open_choice = st.selectbox(
            "🏪 Store Status",
            ["Open", "Closed"]
        )

    st.divider()

    if st.button(
        "🚀 Predict Daily Sales",
        type="primary",
        use_container_width=True
    ):

        try:

            if open_choice == "Closed":

                prediction = 0.0

            else:

                prediction_input = prepare_prediction_features(
                    store_id=selected_store,
                    prediction_date=pd.Timestamp(selected_date),
                    promo=int(promo_choice == "Yes"),
                    school_holiday=int(school_choice == "Yes"),
                    state_holiday=holiday_choice
                )

                # Run trained model
                prediction = float(
                    model.predict(prediction_input)[0]
                )

                prediction = max(0.0, prediction)

            st.divider()

            st.subheader("Prediction Result")

            result_col1, result_col2 = st.columns(2)

            with result_col1:

                st.metric(
                    "Estimated Daily Sales",
                    f"{prediction:,.2f}"
                )

            with result_col2:

                st.metric(
                    "Selected Store",
                    str(selected_store)
                )

            st.success(
                "Sales prediction completed successfully!"
            )

            result_details = pd.DataFrame({
                "Parameter": [
                    "Store",
                    "Prediction Date",
                    "Store Status",
                    "Promotion",
                    "School Holiday",
                    "State Holiday",
                    "Predicted Sales"
                ],

                "Value": [
                    selected_store,
                    str(selected_date),
                    open_choice,
                    promo_choice,
                    school_choice,
                    holiday_choice,
                    round(prediction, 2)
                ]
            })

            st.subheader("Prediction Details")

            st.dataframe(
                result_details,
                use_container_width=True,
                hide_index=True
            )

            st.caption(
                "This is a model-based estimate, not a guaranteed "
                "future sales result. Future dates beyond the "
                "training period involve extrapolation."
            )

        except Exception as error:

            st.error(
                "Unable to generate prediction."
            )

            st.exception(error)


# ============================================================
# 13. DATASET EXPLORER
# ============================================================

elif page == "📂 Dataset Explorer":

    st.title("📂 Dataset Explorer")

    st.write(
        "Explore the cleaned sales dataset used in this project."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Rows",
        f"{len(df):,}"
    )

    col2.metric(
        "Columns",
        f"{len(df.columns):,}"
    )

    col3.metric(
        "Missing Values",
        f"{df.isnull().sum().sum():,}"
    )

    st.subheader("Dataset Preview")

    st.dataframe(
        df.head(100),
        use_container_width=True
    )

    st.subheader("Dataset Information")

    information = pd.DataFrame({
        "Column": df.columns,
        "Data Type": df.dtypes.astype(str).values,
        "Missing Values": df.isnull().sum().values
    })

    st.dataframe(
        information,
        use_container_width=True
    )

    csv_data = df.to_csv(index=False).encode("utf-8")

    st.download_button(
        "⬇️ Download Cleaned Dataset",
        data=csv_data,
        file_name="sales_cleaned.csv",
        mime="text/csv"
    )


# ============================================================
# 14. FOOTER
# ============================================================

st.divider()

st.markdown(
    """
    <div style="text-align:center; color:#64748b;">
        <b>AI Sales Forecasting System</b><br>
        Machine Learning | Business Intelligence | Data Analytics<br>
        Developed using Python, Scikit-learn, MLflow and Streamlit
    </div>
    """,
    unsafe_allow_html=True
)
