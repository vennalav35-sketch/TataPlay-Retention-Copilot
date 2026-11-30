
from pathlib import Path
import sqlite3

import pandas as pd


# -----------------------------------------
# PROJECT PATHS
# -----------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DB_PATH = BASE_DIR / "data" / "tataplay.db"
SQL_PATH = BASE_DIR / "sql" / "queries.sql"

OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# -----------------------------------------
# RUN SQL QUERIES
# -----------------------------------------

def run_sql_queries():

    print("\nTATA PLAY SQL ANALYSIS")
    print("=" * 50)

    # Read SQL file
    sql_text = SQL_PATH.read_text(encoding="utf-8")

    # Split individual SQL statements
    queries = [
        query.strip()
        for query in sql_text.split(";")
        if query.strip()
    ]

    connection = sqlite3.connect(DB_PATH)

    try:
        for index, query in enumerate(queries, start=1):

            print(f"\nQUERY {index}")
            print("-" * 50)

            result = pd.read_sql_query(
                query,
                connection
            )

            print(result.to_string(index=False))

            # Save each query result as CSV
            output_path = (
                OUTPUT_DIR / f"sql_result_{index}.csv"
            )

            result.to_csv(
                output_path,
                index=False
            )

            print("\nSaved:", output_path.name)

    finally:
        connection.close()

    print("\n" + "=" * 50)
    print("ALL SQL QUERIES EXECUTED SUCCESSFULLY!")


# -----------------------------------------
# MAIN EXECUTION
# -----------------------------------------

if __name__ == "__main__":
    run_sql_queries()
