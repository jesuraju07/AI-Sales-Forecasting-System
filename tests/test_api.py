
from fastapi.testclient import TestClient

from backend.app.main import app

client = TestClient(app)


def test_home_endpoint():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["status"] == "Running"


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "Healthy"


def test_sales_summary_endpoint():
    response = client.get("/api/v1/analytics/summary")
    assert response.status_code == 200
    data = response.json()
    assert "total_sales" in data
    assert "average_sales" in data
    assert "total_stores" in data


def test_top_stores_endpoint():
    response = client.get("/api/v1/analytics/top-stores?limit=5")
    assert response.status_code == 200
    assert len(response.json()) == 5


def test_store_analysis_endpoint():
    response = client.get("/api/v1/analytics/store/1")
    assert response.status_code == 200
    assert response.json()["store_id"] == 1


def test_invalid_store_endpoint():
    response = client.get("/api/v1/analytics/store/999999")
    assert response.status_code == 404


def test_promotion_analysis_endpoint():
    response = client.get("/api/v1/analytics/promotions")
    assert response.status_code == 200
    assert isinstance(response.json(), list)


def test_store_type_analysis_endpoint():
    response = client.get("/api/v1/analytics/store-types")
    assert response.status_code == 200
    assert isinstance(response.json(), list)


def test_weekday_analysis_endpoint():
    response = client.get("/api/v1/analytics/weekdays")
    assert response.status_code == 200
    assert isinstance(response.json(), list)


def test_sales_prediction_endpoint():
    payload = {
        "store_id": 1,
        "prediction_date": "2015-07-31",
        "promo": 1,
        "school_holiday": 0,
        "state_holiday": "None"
    }

    response = client.post("/api/v1/predict", json=payload)

    assert response.status_code == 200
    data = response.json()
    assert data["store_id"] == 1
    assert data["predicted_sales"] > 0
    assert data["model_name"] == "Decision Tree Regressor"


def test_invalid_prediction_input():
    payload = {
        "store_id": -1,
        "prediction_date": "2015-07-31",
        "promo": 1,
        "school_holiday": 0,
        "state_holiday": "None"
    }

    response = client.post("/api/v1/predict", json=payload)

    assert response.status_code == 422
