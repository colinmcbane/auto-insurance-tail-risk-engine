"""
Download the freMTPL2 frequency and severity tables from OpenML and save
them as Parquet files in data/raw/.

Run from the repo root:
    python src/download_data.py

data/ is git-ignored, so the dataset never lands on GitHub. Anyone who
clones the repo rebuilds it by running this script.
"""

from pathlib import Path

import pandas as pd
from sklearn.datasets import fetch_openml

# OpenML ids for the two freMTPL2 tables (the same ids the scikit-learn
# Poisson/Gamma/Tweedie example uses).
FREQ_DATA_ID = 41214
SEV_DATA_ID = 41215

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = REPO_ROOT / "data" / "raw"
# Keep OpenML's download cache inside data/ so it is git-ignored too.
CACHE_DIR = REPO_ROOT / "data" / "openml_cache"


def fetch_table(data_id: int) -> pd.DataFrame:
    """Download one OpenML dataset and return it as a DataFrame.

    as_frame=True keeps the column names and categorical types, which we
    need later for the GLM features.
    """
    bunch = fetch_openml(
        data_id=data_id,
        as_frame=True,
        data_home=str(CACHE_DIR),
        parser="auto",
    )
    return bunch.frame


def main() -> None:
    """Fetch both tables and write them to data/raw/ as Parquet."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    freq = fetch_table(FREQ_DATA_ID)
    sev = fetch_table(SEV_DATA_ID)

    # IDpol is the join key between the two tables. OpenML stores it as a
    # float, so cast it to int now to avoid join mismatches in DuckDB.
    freq["IDpol"] = freq["IDpol"].astype("int64")
    sev["IDpol"] = sev["IDpol"].astype("int64")

    freq.to_parquet(RAW_DIR / "freq.parquet", index=False)
    sev.to_parquet(RAW_DIR / "sev.parquet", index=False)

    # One summary line per table so you can confirm the download worked.
    print(f"freq: {freq.shape[0]:,} rows x {freq.shape[1]} cols")
    print(f"sev:  {sev.shape[0]:,} rows x {sev.shape[1]} cols")


if __name__ == "__main__":
    main()