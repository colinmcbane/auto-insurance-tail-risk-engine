"""
Run a SQL file against the project DuckDB database and print the result.

Usage from the repo root:
    python src/run_sql.py sql/01_reconcile.sql
"""

import sys
from pathlib import Path

import duckdb

REPO_ROOT = Path(__file__).resolve().parents[1]
DB_PATH = REPO_ROOT / "data" / "insurance.duckdb"


def main() -> None:
    """Execute the SQL file given on the command line and show the output."""
    sql_path = Path(sys.argv[1])
    query = sql_path.read_text()
    con = duckdb.connect(str(DB_PATH))
    try:
        # .df() returns a pandas DataFrame, which prints as a clean table.
        print(con.execute(query).df().to_string(index=False))
    finally:
        con.close()


if __name__ == "__main__":
    main()