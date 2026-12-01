
# AI Sales Forecasting System

An end-to-end machine learning application for predicting daily retail sales using historical sales data, store information, promotions and holiday features.

## Project Overview

The AI Sales Forecasting System uses a trained Decision Tree Regression model to predict daily sales for individual Rossmann stores.

The application includes an interactive Streamlit frontend, a FastAPI backend, machine learning predictions, sales analytics and Docker-based deployment.

## Key Features

- Daily sales prediction
- Interactive sales dashboard
- Sales trend analysis
- Individual store performance analysis
- Promotion analysis
- Store type analysis
- REST API using FastAPI
- Interactive frontend using Streamlit
- Docker containerization
- MLflow experiment tracking

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Visualization | Plotly, Matplotlib, Seaborn |
| Experiment Tracking | MLflow |
| Backend | FastAPI, Uvicorn |
| Frontend | Streamlit |
| Model Storage | Joblib |
| Deployment | Docker, Docker Compose |
| Development | VS Code |

## Project Architecture

```text
AI_Sales_Forecasting_System/
|
|-- backend/
|   |-- app/
|   |   |-- main.py
|   |   |-- schemas.py
|   |   |-- prediction.py
|   |   |-- analytics.py
|   |   |-- data_loader.py
|   |
|   |-- Dockerfile
|   |-- requirements.txt
|
|-- frontend/
|   |-- app.py
|   |-- Dockerfile
|   |-- requirements.txt
|
|-- data/
|   |-- raw/
|   |-- processed/
|
|-- models/
|   |-- best_sales_model.pkl
|   |-- feature_columns.pkl
|
|-- docker-compose.yml
|-- requirements.txt
|-- README.md
|-- app.py
```

## Dataset

This project uses the Rossmann Store Sales dataset.

Dataset files:
- train.csv
- store.csv

The data contains historical daily sales, customer counts, store information, promotions and holiday information.

## Machine Learning Model

The selected model is:

**Decision Tree Regressor**

Model evaluation results:

| Metric | Result |
|---|---:|
| MAE | 1054.64 |
| RMSE | 1587.90 |
| MAPE | 15.04% |
| R² Score | 0.74037 |

These metrics are based on the project's held-out evaluation sample.

## Running with Docker

Make sure Docker Desktop is running.

Clone or download this project and open its root folder in PowerShell.

Build and start the containers:

```powershell
docker compose up -d --build
```

Check running containers:

```powershell
docker compose ps
```

## Application URLs

| Component | URL |
|---|---|
| Streamlit Frontend | http://localhost:8502 |
| FastAPI Backend | http://localhost:8001 |
| API Documentation | http://localhost:8001/docs |
| Backend Health | http://localhost:8001/health |

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | / | API information |
| GET | /health | Backend health |
| POST | /api/v1/predict | Predict sales |
| GET | /api/v1/analytics/summary | Sales summary |
| GET | /api/v1/analytics/trend | Sales trends |
| GET | /api/v1/analytics/top-stores | Top stores |
| GET | /api/v1/analytics/store/{store_id} | Store analysis |
| GET | /api/v1/analytics/promotions | Promotion analysis |
| GET | /api/v1/analytics/store-types | Store type analysis |
| GET | /api/v1/analytics/weekdays | Weekday analysis |

## Prediction Example

Request:

```json
{
  "store_id": 1,
  "prediction_date": "2015-07-31",
  "promo": 1,
  "school_holiday": 0,
  "state_holiday": "None"
}
```

Example response:

```json
{
  "store_id": 1,
  "prediction_date": "2015-07-31",
  "predicted_sales": 7782.26,
  "model_name": "Decision Tree Regressor",
  "currency_note": "Sales are reported in the original Rossmann dataset units."
}
```

## Important Notes

- Predictions are expressed in the original Rossmann dataset sales units, not INR.
- The training dataset covers January 2013 to July 2015.
- Predictions beyond the training period are extrapolations.
- The model does not currently use lag-based features for robust multi-step forecasting.
- The cleaned analytics dataset contains open-day records only.

## Future Improvements

- Time-series forecasting models
- Lag and rolling-window features
- Model retraining pipeline
- Automated model monitoring
- Cloud deployment
- Authentication and authorization
- Automated testing and CI/CD

## Author

Developed as an end-to-end AI and Data Science project.

