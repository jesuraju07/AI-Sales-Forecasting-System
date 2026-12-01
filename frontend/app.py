
import streamlit as st
import pandas as pd
import requests
import plotly.express as px
import os

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="AI Sales Forecasting System",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

# ==========================================
# CUSTOM DESIGN
# ==========================================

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
    font-size: 36px;
    font-weight: 800;
    color: #14213d;
}

.subtitle {
    color: #64748b;
    font-size: 16px;
}

.metric-card {
    background: white;
    padding: 20px;
    border-radius: 12px;
    border-left: 5px solid #2563eb;
    box-shadow: 0 3px 12px rgba(0,0,0,0.06);
}

div[data-testid="stMetric"] {
    background: white;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #e5eaf2;
}

.stButton button {
    background-color: #2563eb;
    color: white;
    border-radius: 8px;
    border: none;
    font-weight: 600;
}

.stButton button:hover {
    background-color: #14213d;
    color: white;
}
</style>
""", unsafe_allow_html=True)


# ==========================================
# API CONNECTION
# ==========================================

def api_get(endpoint, params=None):

    try:
        response = requests.get(
            f"{API_URL}{endpoint}",
            params=params,
            timeout=60
        )

        response.raise_for_status()

        return response.json()

    except requests.exceptions.RequestException as error:

        st.error(f"Backend connection error: {error}")
        return None


def api_post(endpoint, payload):

    try:
        response = requests.post(
            f"{API_URL}{endpoint}",
            json=payload,
            timeout=60
        )

        response.raise_for_status()

        return response.json()

    except requests.exceptions.HTTPError:

        try:
            st.error(response.json().get("detail", "API request failed."))
        except Exception:
            st.error("API request failed.")

        return None

    except requests.exceptions.RequestException as error:

        st.error(f"Backend connection error: {error}")
        return None


# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.title("📊 SALES INTELLIGENCE")

st.sidebar.markdown("---")

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Dashboard",
        "Sales Analysis",
        "Store Analysis",
        "Promotion Analysis",
        "Sales Prediction"
    ]
)

st.sidebar.markdown("---")
st.sidebar.caption("AI Sales Forecasting System")
st.sidebar.caption("Powered by FastAPI + Streamlit")


# ==========================================
# DASHBOARD
# ==========================================

if page == "Dashboard":

    st.markdown(
        '<p class="main-title">📈 AI Sales Forecasting Dashboard</p>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<p class="subtitle">Real-time sales intelligence and business analytics</p>',
        unsafe_allow_html=True
    )

    summary = api_get("/api/v1/analytics/summary")

    if summary:

        st.subheader("Business Overview")

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Total Sales",
            f"{summary['total_sales']:,.0f}"
        )

        col2.metric(
            "Average Sales",
            f"{summary['average_sales']:,.2f}"
        )

        col3.metric(
            "Total Customers",
            f"{summary['total_customers']:,}"
        )

        col4.metric(
            "Total Stores",
            f"{summary['total_stores']:,}"
        )

        st.markdown("---")

        col1, col2, col3 = st.columns(3)

        col1.metric("Total Records", f"{summary['total_records']:,}")
        col2.metric("Dataset Start", summary["start_date"])
        col3.metric("Dataset End", summary["end_date"])

        st.markdown("---")

        st.subheader("Daily Sales Trend")

        trend = api_get("/api/v1/analytics/trend")

        if trend:

            trend_df = pd.DataFrame(trend)

            trend_df["Date"] = pd.to_datetime(trend_df["Date"])

            fig = px.line(
                trend_df,
                x="Date",
                y="total_sales",
                title="Daily Sales Performance",
                template="plotly_white"
            )

            fig.update_traces(line=dict(width=2))

            st.plotly_chart(fig, use_container_width=True)

        st.markdown("---")

        st.subheader("Top 10 Performing Stores")

        top_stores = api_get(
            "/api/v1/analytics/top-stores",
            params={"limit": 10}
        )

        if top_stores:

            top_df = pd.DataFrame(top_stores)

            fig = px.bar(
                top_df,
                x="Store",
                y="total_sales",
                color="total_sales",
                title="Top Stores by Total Sales",
                template="plotly_white"
            )

            st.plotly_chart(fig, use_container_width=True)

            st.dataframe(top_df, use_container_width=True)


# ==========================================
# SALES ANALYSIS
# ==========================================

elif page == "Sales Analysis":

    st.title("📊 Sales Analysis")

    trend = api_get("/api/v1/analytics/trend")

    if trend:

        df = pd.DataFrame(trend)

        df["Date"] = pd.to_datetime(df["Date"])

        col1, col2 = st.columns(2)

        with col1:

            fig = px.line(
                df,
                x="Date",
                y="total_sales",
                title="Sales Trend",
                template="plotly_white"
            )

            st.plotly_chart(fig, use_container_width=True)

        with col2:

            fig = px.area(
                df,
                x="Date",
                y="total_customers",
                title="Customer Trend",
                template="plotly_white"
            )

            st.plotly_chart(fig, use_container_width=True)

        st.subheader("Sales Trend Data")

        st.dataframe(df, use_container_width=True)


# ==========================================
# STORE ANALYSIS
# ==========================================

elif page == "Store Analysis":

    st.title("🏬 Store Performance Analysis")

    store_id = st.number_input(
        "Enter Store ID",
        min_value=1,
        max_value=1115,
        value=1,
        step=1
    )

    if st.button("Analyze Store"):

        result = api_get(
            f"/api/v1/analytics/store/{store_id}"
        )

        if result:

            st.subheader(f"Store {store_id} Performance")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Total Sales",
                f"{result['total_sales']:,.0f}"
            )

            col2.metric(
                "Average Sales",
                f"{result['average_sales']:,.2f}"
            )

            col3.metric(
                "Total Customers",
                f"{result['total_customers']:,}"
            )

            col1, col2, col3 = st.columns(3)

            col1.metric("Average Customers", f"{result['average_customers']:,.2f}")
            col2.metric("Open-Day Records", result["open_days"])
            col3.metric("Total Records", result["total_records"])

            st.json(result)


# ==========================================
# PROMOTION ANALYSIS
# ==========================================

elif page == "Promotion Analysis":

    st.title("🎯 Promotion Analysis")

    promotion = api_get("/api/v1/analytics/promotions")

    if promotion:

        df = pd.DataFrame(promotion)

        st.subheader("Promotion vs Non-Promotion Sales")

        fig = px.bar(
            df,
            x="promotion_status",
            y="average_sales",
            color="promotion_status",
            text_auto=".2f",
            title="Average Sales by Promotion Status",
            template="plotly_white"
        )

        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Promotion Analysis Data")

        st.dataframe(df, use_container_width=True)


# ==========================================
# SALES PREDICTION
# ==========================================

elif page == "Sales Prediction":

    st.title("🤖 AI Sales Prediction")

    st.markdown(
        "Predict sales using the trained Decision Tree Regression model."
    )

    with st.form("prediction_form"):

        col1, col2 = st.columns(2)

        with col1:

            store_id = st.number_input(
                "Store ID",
                min_value=1,
                max_value=1115,
                value=1,
                step=1
            )

            prediction_date = st.date_input(
                "Prediction Date",
                value=pd.Timestamp("2015-07-31").date()
            )

        with col2:

            promo = st.selectbox(
                "Promotion",
                [0, 1],
                format_func=lambda x: "Active" if x == 1 else "Inactive"
            )

            school_holiday = st.selectbox(
                "School Holiday",
                [0, 1],
                format_func=lambda x: "Yes" if x == 1 else "No"
            )

        state_holiday = st.selectbox(
            "State Holiday",
            [
                "None",
                "Public Holiday",
                "Easter Holiday",
                "Christmas Holiday"
            ]
        )

        submitted = st.form_submit_button(
            "🚀 Predict Sales",
            use_container_width=True
        )

    if submitted:

        payload = {
            "store_id": int(store_id),
            "prediction_date": prediction_date.isoformat(),
            "promo": int(promo),
            "school_holiday": int(school_holiday),
            "state_holiday": state_holiday
        }

        result = api_post(
            "/api/v1/predict",
            payload
        )

        if result:

            st.success("Sales prediction completed successfully!")

            st.metric(
                "Predicted Sales",
                f"{result['predicted_sales']:,.2f}"
            )

            st.write("Store ID:", result["store_id"])
            st.write("Prediction Date:", result["prediction_date"])
            st.write("Model:", result["model_name"])
            st.info(result["currency_note"])


# ==========================================
# FOOTER
# ==========================================

st.markdown("---")

st.caption(
    "AI Sales Forecasting System | "
    "Separate Streamlit Frontend and FastAPI Backend"
)
