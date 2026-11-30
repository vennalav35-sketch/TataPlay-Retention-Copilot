
from pathlib import Path
import sqlite3

import pandas as pd


# -----------------------------------------
# PROJECT PATHS
# -----------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
CLEAN_DIR = BASE_DIR / "data" / "clean"
DB_DIR = BASE_DIR / "data"
DB_PATH = DB_DIR / "tataplay.db"

DB_DIR.mkdir(parents=True, exist_ok=True)


# -----------------------------------------
# CREATE SQLITE DATABASE
# -----------------------------------------

def create_database():

    print("\nCreating Tata Play SQLite database...")

    # Connect to SQLite database
    connection = sqlite3.connect(DB_PATH)

    try:
        # Load cleaned datasets
        subscribers = pd.read_csv(
            CLEAN_DIR / "subscribers_clean.csv"
        )

        recharges = pd.read_csv(
            CLEAN_DIR / "recharges_clean.csv"
        )

        plans = pd.read_csv(
            BASE_DIR / "data" / "raw" / "plans.csv"
        )

        tickets = pd.read_csv(
            BASE_DIR / "data" / "raw" / "tickets.csv"
        )

        # Store datasets as SQL tables
        subscribers.to_sql(
            "subscribers",
            connection,
            if_exists="replace",
            index=False
        )

        recharges.to_sql(
            "recharges",
            connection,
            if_exists="replace",
            index=False
        )

        plans.to_sql(
            "plans",
            connection,
            if_exists="replace",
            index=False
        )

        tickets.to_sql(
            "tickets",
            connection,
            if_exists="replace",
            index=False
        )

        print("\nTables created successfully!")

        # Display table names and row counts
        cursor = connection.cursor()

        cursor.execute("""
            SELECT name
            FROM sqlite_master
            WHERE type='table'
            ORDER BY name
        """)

        tables = cursor.fetchall()

        for table in tables:
            table_name = table[0]

            cursor.execute(
                f"SELECT COUNT(*) FROM [{table_name}]"
            )

            row_count = cursor.fetchone()[0]

            print(f"{table_name}: {row_count} rows")

    finally:
        connection.close()

    print("\nDatabase saved at:")
    print(DB_PATH)


# -----------------------------------------
# MAIN EXECUTION
# -----------------------------------------

if __name__ == "__main__":
    create_database()
