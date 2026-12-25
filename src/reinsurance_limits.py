"""
Does a yearly limit on per-claim reinsurance change the conclusion?

reinsurance.py assumes the reinsurer pays every claim above the
retention, however many there are in a year. Real contracts often stop
after a set yearly total. Here that total is a multiple of the layer
width: a layer of EUR 5M to 20M is 15M wide, so "2 x" pays up to 30M a
year.

Every limit is applied to the same simulated years, so differences
between limits are steadier than the capital figures themselves. The
test is repeated for 10 seeds and averaged. The +/- is the standard
error across seeds and covers simulation noise only.

Run from the repo root:
    python src/reinsurance_limits.py
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from reinsurance import capital, simulate_view
from simulate_losses import PARAMS_PATH, onlevel_amounts, portfolio_lambda

RETENTIONS = [2e6, 5e6, 10e6]
MULTIPLES = [1, 2, 3, np.inf]
SEEDS = list(range(2027, 2118, 10))  # same seeds as pool_reinsurance.py
OUT_PATH = Path("data/processed/reinsurance_limits.parquet")


def limit_rows(gross: np.ndarray, ceded: dict, cap: float) -> list[dict]:
    """Capital, saving and use of every retention and yearly limit."""
    before = capital(gross)
    rows = []
    for r in RETENTIONS:
        for k in MULTIPLES:
            limit = k * (cap - r)
            paid = np.minimum(ceded[r], limit)
            after = capital(gross - paid)
            rows.append({
                "retention": f"{r / 1e6:.0f}M",
                "multiple": k,
                "yearly_limit": "none" if np.isinf(k) else
                                f"{k} x = {limit / 1e6:.0f}M",
                "gross_capital": before / 1e6,
                "capital": after / 1e6,
                "saved": (before - after) / 1e6,
                "recovery": paid.mean() / 1e6,
                # Share of years when claims go past the limit.
                "used_up_%": 100 * (ceded[r] > limit).mean()})
    return rows


def std_error(values: pd.Series) -> float:
    """Standard error of an average across seeds."""
    return values.std() / np.sqrt(len(values))


def print_view(view: str, runs: pd.DataFrame) -> pd.DataFrame:
    """Print and return the seed averages for one view."""
    grouped = runs.groupby(["retention", "multiple", "yearly_limit"],
                           sort=False)
    table = grouped[["capital", "saved", "recovery", "used_up_%"]].mean()
    table.insert(1, "capital_se", grouped["capital"].agg(std_error))

    # Share of the unlimited saving that survives each limit.
    unlimited = table["saved"].groupby(level="retention",
                                       sort=False).transform("last")
    table["saving_kept_%"] = 100 * table["saved"] / unlimited
    table = table.reset_index()

    gross = runs.groupby("seed")["gross_capital"].first()
    print(f"\n{view}: capital without reinsurance {gross.mean():.1f}M EUR "
          f"(+/- {std_error(gross):.1f})")
    print(table.drop(columns="multiple").round(1).to_string(index=False))

    # Compare the two retentions seed by seed at the 3 x limit, because
    # the recommendation rests on this difference.
    at_3x = runs[runs["multiple"] == 3].pivot(
        index="seed", columns="retention", values="capital")
    gap = at_3x["2M"] - at_3x["5M"]
    print(f"3 x limit, capital at 2M minus capital at 5M: "
          f"{gap.mean():+.1f}M EUR (+/- {std_error(gap):.1f})")
    return table.assign(view=view)


def main() -> None:
    """Run every seed, then print and save the averages."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=int, default=1_000_000)
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args = ap.parse_args()

    p = pd.read_parquet(PARAMS_PATH).iloc[0]
    x = np.asarray(onlevel_amounts(), dtype=float)
    body, excess = x[x <= p["u"]], x[x > p["u"]] - p["u"]
    lam, _ = portfolio_lambda()

    runs = []
    for seed in args.seeds:
        for view, param_risk in [("base", False), ("parameter risk", True)]:
            gross, ceded = simulate_view(args.years, seed, lam, p, body,
                                         excess, p["xi"], p["sigma"],
                                         param_risk)
            runs.append(pd.DataFrame(limit_rows(gross, ceded, p["cap"]))
                        .assign(view=view, seed=seed))
        print(f"done seed {seed}", flush=True)
    runs = pd.concat(runs, ignore_index=True)

    print(f"\naverage of {len(args.seeds)} seeds, {args.years:,} years each "
          "(M EUR a year)")
    tables = [print_view(view, part)
              for view, part in runs.groupby("view", sort=False)]

    # Only the full run is saved, so a quick test cannot replace it.
    if args.seeds == SEEDS and args.years == 1_000_000:
        pd.concat(tables).to_parquet(OUT_PATH, index=False)
        print(f"\nsaved {OUT_PATH}")


if __name__ == "__main__":
    main()