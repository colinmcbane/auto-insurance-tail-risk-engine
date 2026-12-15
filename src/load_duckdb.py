"""
Load the raw freMTPL2 Parquet files into a local DuckDB database.

Run from the repo root after download_data.py:
    python src/load_duckdb.py

The database lives in data/, so it is git-ignored like the raw files.
Cleaning and joining happen later in SQL; this step only loads the
tables as they are and runs basic sanity checks.
"""

from pathlib import Path

import duckdb

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = REPO_ROOT / "data" / "raw"
DB_PATH = REPO_ROOT / "data" / "insurance.duckdb"


def load_raw_tables(con: duckdb.DuckDBPyConnection) -> None:
    """Create raw_freq and raw_sev straight from the Parquet files.

    CREATE OR REPLACE makes the script safe to rerun: each run rebuilds
    the raw tables from scratch instead of appending duplicates.
    """
    con.execute(
        f"CREATE OR REPLACE TABLE raw_freq AS "
        f"SELECT * FROM read_parquet('{RAW_DIR / 'freq.parquet'}')"
    )
    con.execute(
        f"CREATE OR REPLACE TABLE raw_sev AS "
        f"SELECT * FROM read_parquet('{RAW_DIR / 'sev.parquet'}')"
    )


def sanity_checks(con: duckdb.DuckDBPyConnection) -> None:
    """Print the row counts and key checks we need before cleaning.

    These numbers go straight into the data quality log tomorrow.
    """
    checks = {
        "freq rows": "SELECT COUNT(*) FROM raw_freq",
        "sev rows": "SELECT COUNT(*) FROM raw_sev",
        # IDpol should be unique per policy row in the frequency table.
        "duplicate IDpol in freq": (
            "SELECT COUNT(*) - COUNT(DISTINCT IDpol) FROM raw_freq"
        ),
        # Claims whose policy is missing from freq cannot be priced.
        "sev rows with no matching policy": (
            "SELECT COUNT(*) FROM raw_sev s "
            "LEFT JOIN raw_freq f USING (IDpol) WHERE f.IDpol IS NULL"
        ),
        # Exposure above 1 year is a data error we will cap tomorrow.
        "policies with exposure > 1": (
            "SELECT COUNT(*) FROM raw_freq WHERE Exposure > 1"
        ),
        "total claim count (ClaimNb)": "SELECT SUM(ClaimNb) FROM raw_freq",
    }
    for label, sql in checks.items():
        value = con.execute(sql).fetchone()[0]
        print(f"{label:<35} {value:,.0f}")


def main() -> None:
    """Build the database and run the checks."""
    con = duckdb.connect(str(DB_PATH))
    try:
        load_raw_tables(con)
        sanity_checks(con)
    finally:
        con.close()


if __name__ == "__main__":
    main()