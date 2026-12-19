"""
Bring historical claim amounts to Dec 2025 price levels using the
French vehicle repair price index.

freMTPL2 has no accident dates and no documented collection year.
Base year 2005 is an assumption, not a sourced fact; 2003 and 2007
show how sensitive the results are to that choice. One factor
applies to every claim:
    f_hist = index(2025-12) / average index(base year)

This factor is separate from the forward-looking ARIMA trend, which is
applied later for the next policy year. The repair index is a proxy:
it tracks garage repair costs, not bodily-injury costs, which can
inflate differently.

Run from the repo root after download_repair_index.py:
    python src/onlevel_severity.py
"""

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from fit_freq_glm import DB_PATH

INDEX_PATH = Path("data/raw/repair_index.parquet")
OUT_PATH = Path("data/processed/onlevel_factors.parquet")
# Month only, so the lookup works whether the index stores month-start
# or month-end dates.
VALUATION = "2025-12"
BASE_YEAR = 2005
SENSITIVITY_YEARS = (2003, 2005, 2007)
# Same large-claim cut used in the severity GLM: train 99th percentile.
THRESHOLD_Q = 0.99


def load_index() -> pd.Series:
    """Load the repair index as a Series on a datetime index.

    Converting the index to datetimes makes month-string lookups and
    year filters work whatever format the download stored.
    """
    index = pd.read_parquet(INDEX_PATH)["repair_index"]
    index.index = pd.to_datetime(index.index)
    return index.sort_index()


def value_at(index: pd.Series, month: str) -> float:
    """Return the index value for one month, failing loudly if absent."""
    match = index.loc[month]
    if len(match) != 1:
        raise ValueError(f"expected one index value for {month}, "
                         f"found {len(match)}")
    return float(match.iloc[0])


def onlevel_factor(index: pd.Series, base_year: int) -> float:
    """Return index at the valuation date over the base year's average.

    A yearly average is used because claims arrive throughout the year,
    so no single month represents the base period.
    """
    base = index[index.index.year == base_year].mean()
    return value_at(index, VALUATION) / base


def train_amounts() -> np.ndarray:
    """Positive claim amounts for train policies, in original euros."""
    with duckdb.connect(str(DB_PATH), read_only=True) as con:
        return con.execute("""
            SELECT s.ClaimAmount
            FROM raw_sev s
            JOIN (SELECT DISTINCT IDpol FROM model_frame
                  WHERE split = 'train') t USING (IDpol)
            WHERE s.ClaimAmount > 0
        """).fetchnumpy()["ClaimAmount"]


def main() -> None:
    """Compute factors for each base year and show their effect."""
    index = load_index()
    amounts = train_amounts()
    u_raw = np.quantile(amounts, THRESHOLD_Q)

    rows = []
    for year in SENSITIVITY_YEARS:
        f = onlevel_factor(index, year)
        rows.append({"base_year": year, "f_hist": f,
                     "mean_claim": amounts.mean() * f,
                     "threshold_u": u_raw * f})
    table = pd.DataFrame(rows).set_index("base_year")

    print(f"valuation month          {VALUATION}")
    print(f"index at valuation       {value_at(index, VALUATION):.2f}")
    print(f"train claims             {len(amounts):,}")
    print(f"mean claim, raw EUR      {amounts.mean():,.0f}")
    print(f"threshold u, raw EUR     {u_raw:,.0f}")
    print("\nbase year sensitivity (Dec 2025 EUR)")
    print(table.round({"f_hist": 3, "mean_claim": 0,
                       "threshold_u": 0}).to_string())
    print(f"\nchosen base year         {BASE_YEAR}")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    table.assign(chosen=table.index == BASE_YEAR).to_parquet(OUT_PATH)


if __name__ == "__main__":
    main()