
import pandas as pd
from pathlib import Path

# Project paths
RAW_PATH = Path("data/raw")
PROCESSED_PATH = Path("data/processed")

PROCESSED_PATH.mkdir(parents=True, exist_ok=True)


def load_data():

    print("Loading datasets...")

    train = pd.read_csv(
        RAW_PATH / "train.csv",
        low_memory=False
    )

    store = pd.read_csv(
        RAW_PATH / "store.csv"
    )

    print("Train shape:", train.shape)
    print("Store shape:", store.shape)

    return train, store


def preprocess_data():

    train, store = load_data()

    print("\nCleaning training data...")

    # Remove closed stores and records with zero sales
    train = train[
        (train["Open"] == 1) &
        (train["Sales"] > 0)
    ].copy()

    # Convert date column
    train["Date"] = pd.to_datetime(train["Date"])

    # Merge sales and store information
    df = pd.merge(
        train,
        store,
        on="Store",
        how="left"
    )

    # Sort records chronologically
    df = df.sort_values(
        ["Store", "Date"]
    ).reset_index(drop=True)

    # Handle missing values
    df["CompetitionDistance"] = (
        df["CompetitionDistance"].fillna(
            df["CompetitionDistance"].median()
        )
    )

    df["CompetitionOpenSinceMonth"] = (
        df["CompetitionOpenSinceMonth"].fillna(0)
    )

    df["CompetitionOpenSinceYear"] = (
        df["CompetitionOpenSinceYear"].fillna(0)
    )

    df["Promo2SinceWeek"] = (
        df["Promo2SinceWeek"].fillna(0)
    )

    df["Promo2SinceYear"] = (
        df["Promo2SinceYear"].fillna(0)
    )

    df["PromoInterval"] = (
        df["PromoInterval"].fillna("None")
    )

    # Save processed dataset
    output_file = PROCESSED_PATH / "sales_cleaned.csv"

    df.to_csv(output_file, index=False)

    print("\nPREPROCESSING COMPLETED!")
    print("Final shape:", df.shape)
    print("Saved:", output_file)

    print("\nMissing values:")
    print(df.isnull().sum().sum())

    return df


if __name__ == "__main__":

    preprocess_data()
