"""
Download France's monthly price index for maintenance and repair of
personal vehicles (HICP, COICOP CP0723, 2015 = 100) from Eurostat.

This series drives the severity inflation scenario in the tail
simulation: claim costs in the French data are fixed in time, so we
need an outside measure of how fast repair costs grow.

Run from the repo root:
    python src/download_repair_index.py
"""

import json
import urllib.request
from pathlib import Path

import pandas as pd

URL = (
    "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/"
    "prc_hicp_midx?geo=FR&coicop=CP0723&unit=I15&format=JSON&lang=en"
)
OUT_PATH = Path("data/raw/repair_index.parquet")


def fetch_series(url: str) -> pd.Series:
    """Fetch a single Eurostat series and return it indexed by month.

    Eurostat returns JSON-stat: values are keyed by position, and the
    time dimension maps each position to a month label like 2015-01.
    With one country, one item and one unit, position = month.
    """
    with urllib.request.urlopen(url, timeout=60) as resp:
        payload = json.load(resp)

    months = payload["dimension"]["time"]["category"]["index"]
    values = payload["value"]
    position_to_month = {pos: month for month, pos in months.items()}

    series = pd.Series(
        {position_to_month[int(pos)]: float(v) for pos, v in values.items()}
    )
    # Month labels become real dates so time-series tools see the order
    # and frequency.
    series.index = pd.PeriodIndex(series.index, freq="M").to_timestamp()
    return series.sort_index().rename("repair_index")


def main() -> None:
    """Download, sanity-check, and save the repair index."""
    series = fetch_series(URL)
    if series.empty:
        raise SystemExit("Eurostat returned no data; check the series code.")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    series.to_frame().to_parquet(OUT_PATH)

    yoy = series.pct_change(12) * 100
    print(f"months           {len(series):>8}")
    print(f"first            {series.index.min():%Y-%m}")
    print(f"last             {series.index.max():%Y-%m}")
    print(f"missing values   {series.isna().sum():>8}")
    print(f"latest index     {series.iloc[-1]:>8.2f}")
    print(f"latest YoY %     {yoy.iloc[-1]:>8.2f}")
    print(f"avg YoY % (all)  {yoy.mean():>8.2f}")


if __name__ == "__main__":
    main()