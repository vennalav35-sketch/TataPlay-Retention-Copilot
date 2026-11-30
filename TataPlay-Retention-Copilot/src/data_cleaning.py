
from pathlib import Path

import pandas as pd


# -----------------------------------------
# PROJECT PATHS
# -----------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
CLEAN_DIR = BASE_DIR / "data" / "clean"

CLEAN_DIR.mkdir(parents=True, exist_ok=True)


# -----------------------------------------
# CLEAN SUBSCRIBER DATA
# -----------------------------------------

def clean_subscribers():

    df = pd.read_csv(RAW_DIR / "subscribers.csv")

    print("\nCleaning subscribers...")
    print("Original rows:", len(df))

    # Remove duplicate records
    df = df.drop_duplicates()

    # Standardize city names
    df["city"] = df["city"].str.strip().str.title()

    # Standardize city aliases
    df["city"] = df["city"].replace({
        "Bangalore": "Bengaluru",
        "Bombay": "Mumbai",
        "Calcutta": "Kolkata",
        "Madras": "Chennai",
        "Hyd": "Hyderabad",
        "New Delhi": "Delhi"
    })

    # Standardize payment modes
    df["payment_mode"] = (
        df["payment_mode"]
        .str.strip()
        .str.lower()
        .replace({
            "upi": "UPI",
            "card": "Card",
            "cash": "Cash",
            "wallet": "Wallet"
        })
    )

    # Fill missing payment modes with most common value
    df["payment_mode"] = df["payment_mode"].fillna(
        df["payment_mode"].mode()[0]
    )

    # Standardize auto-renew values
    df["auto_renew"] = (
        df["auto_renew"]
        .astype(str)
        .str.strip()
        .str.lower()
        .replace({
            "yes": "Yes",
            "y": "Yes",
            "true": "Yes",
            "no": "No",
            "n": "No",
            "false": "No"
        })
    )

    # Fill missing age with median
    df["age"] = df["age"].fillna(
        df["age"].median()
    )

    # Keep next_cycle_recharge_inr missing values unchanged.
    # This column may contain future information.

    # Save cleaned subscriber data
    output_path = CLEAN_DIR / "subscribers_clean.csv"

    df.to_csv(output_path, index=False)

    print("Cleaned rows:", len(df))
    print("Missing values in age:", df["age"].isnull().sum())
    print("Missing values in payment_mode:", df["payment_mode"].isnull().sum())
    print("Duplicate rows:", df.duplicated().sum())
    print("Saved:", output_path)


# -----------------------------------------
# CLEAN RECHARGE DATA
# -----------------------------------------

def clean_recharges():

    df = pd.read_csv(RAW_DIR / "recharges.csv")

    subscribers = pd.read_csv(
        CLEAN_DIR / "subscribers_clean.csv"
    )

    print("\nCleaning recharges...")
    print("Original rows:", len(df))

    # Remove duplicate records
    df = df.drop_duplicates()

    # Standardize recharge status
    df["status"] = (
        df["status"]
        .str.strip()
        .str.title()
    )

    # Standardize recharge channel
    df["channel"] = (
        df["channel"]
        .str.strip()
        .str.lower()
    )

    # Convert recharge date into datetime
    df["recharge_date"] = pd.to_datetime(
        df["recharge_date"],
        errors="coerce"
    )

    # Keep only valid subscriber IDs
    valid_ids = set(subscribers["subscriber_id"])

    df = df[
        df["subscriber_id"].isin(valid_ids)
    ]

    # Remove invalid recharge dates
    df = df.dropna(
        subset=["recharge_date"]
    )

    # Save cleaned recharge data
    output_path = CLEAN_DIR / "recharges_clean.csv"

    df.to_csv(output_path, index=False)

    print("Cleaned rows:", len(df))
    print("Duplicate rows:", df.duplicated().sum())
    print("Saved:", output_path)


# -----------------------------------------
# MAIN EXECUTION
# -----------------------------------------

if __name__ == "__main__":

    clean_subscribers()

    clean_recharges()

    print("\n================================")
    print("DATA CLEANING COMPLETED!")
    print("================================")
