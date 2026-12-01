
from pathlib import Path

import joblib
import pandas as pd


# ============================================================
# PROJECT PATHS
# ============================================================

# backend/app/data_loader.py
# parents[0] = backend/app
# parents[1] = backend
# parents[2] = project root

PROJECT_PATH = Path(__file__).resolve().parents[2]

DATA_PATH = PROJECT_PATH / "data"
PROCESSED_PATH = DATA_PATH / "processed"
RAW_PATH = DATA_PATH / "raw"

MODEL_PATH = PROJECT_PATH / "models"


# Dataset paths
STORE_DATA = RAW_PATH / "store.csv"
CLEAN_DATA = PROCESSED_PATH / "sales_cleaned.csv"
FEATURE_DATA = PROCESSED_PATH / "sales_features.csv"

# Model paths
BEST_MODEL = MODEL_PATH / "best_sales_model.pkl"
FEATURE_COLUMNS = MODEL_PATH / "feature_columns.pkl"

MODEL_COMPARISON = MODEL_PATH / "mlflow_four_model_comparison.csv"


# ============================================================
# FILE VALIDATION
# ============================================================

def check_file_exists(file_path):

    if not file_path.exists():
        raise FileNotFoundError(
            f"Required file not found: {file_path}"
        )

    return file_path


# ============================================================
# LOAD STORE DATA
# ============================================================

def load_store_data():

    check_file_exists(STORE_DATA)

    data = pd.read_csv(STORE_DATA)

    if "Store" not in data.columns:
        raise ValueError(
            "Store column is missing from store.csv"
        )

    return data


# ============================================================
# LOAD CLEANED SALES DATA
# ============================================================

def load_clean_data():

    check_file_exists(CLEAN_DATA)

    data = pd.read_csv(CLEAN_DATA)

    if "Date" in data.columns:
        data["Date"] = pd.to_datetime(
            data["Date"],
            errors="coerce"
        )

    return data


# ============================================================
# LOAD FEATURE DATA
# ============================================================

def load_feature_data():

    check_file_exists(FEATURE_DATA)

    return pd.read_csv(FEATURE_DATA)


# ============================================================
# LOAD TRAINED MODEL
# ============================================================

def load_model_files():

    check_file_exists(BEST_MODEL)
    check_file_exists(FEATURE_COLUMNS)

    trained_model = joblib.load(BEST_MODEL)

    feature_columns = joblib.load(FEATURE_COLUMNS)

    if len(feature_columns) != 30:
        raise ValueError(
            f"Expected 30 model features, "
            f"but found {len(feature_columns)}"
        )

    return trained_model, feature_columns


# ============================================================
# LOAD MODEL COMPARISON
# ============================================================

def load_model_comparison():

    if not MODEL_COMPARISON.exists():
        return pd.DataFrame()

    return pd.read_csv(MODEL_COMPARISON)
