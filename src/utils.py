
import pandas as pd
from pathlib import Path


def load_processed_data():
    """Load the cleaned sales dataset."""
    file_path = Path("data/processed/sales_cleaned.csv")

    if not file_path.exists():
        raise FileNotFoundError(
            "Cleaned dataset not found. Run src/preprocess.py first."
        )

    return pd.read_csv(
    file_path,
    parse_dates=["Date"],
    keep_default_na=False
)


def dataset_summary(df):
    """Display basic dataset information."""
    print("\n========== DATASET SUMMARY ==========")
    print("Rows:", df.shape[0])
    print("Columns:", df.shape[1])

    print("\nColumn names:")
    print(df.columns.tolist())

    print("\nFirst 5 records:")
    print(df.head())

    print("\nStatistical summary:")
    print(df.describe())


def sales_summary(df):
    """Display important sales statistics."""
    print("\n========== SALES SUMMARY ==========")
    print("Total Sales:", df["Sales"].sum())
    print("Average Sales:", df["Sales"].mean())
    print("Maximum Sales:", df["Sales"].max())
    print("Minimum Sales:", df["Sales"].min())
    print("Total Stores:", df["Store"].nunique())
    print("Date Range:", df["Date"].min(), "to", df["Date"].max())


if __name__ == "__main__":
    data = load_processed_data()
    dataset_summary(data)
    sales_summary(data)
