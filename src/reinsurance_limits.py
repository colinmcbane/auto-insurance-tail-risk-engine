"""
Does a yearly limit on per-claim reinsurance change the conclusion?

reinsurance.py assumes the reinsurer pays every claim above the
retention, however many there are in a year. Real contracts often stop
after a set yearly total. Here that total is a multiple of the layer
width: a layer of EUR 5M to 20M is 15M wide, so "2 x" pays up to 30M a
year. All limits are applied to the same simulated years.

Run from the repo root:
    python src/reinsurance_limits.py
"""

import argparse

import numpy as np
import pandas as pd

from reinsurance import capital, simulate_view
from simulate_losses import PARAMS_PATH, onlevel_amounts, portfolio_lambda

RETENTIONS = [2e6, 5e6, 10e6]
MULTIPLES = [1, 2, 3, np.inf]


def main() -> None:
    """Print capital and how often each yearly limit is used up."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=int, default=1_000_000)
    ap.add_argument("--seed", type=int, default=2027)
    args = ap.parse_args()

    p = pd.read_parquet(PARAMS_PATH).iloc[0]
    x = np.asarray(onlevel_amounts(), dtype=float)
    body, excess = x[x <= p["u"]], x[x > p["u"]] - p["u"]
    lam, _ = portfolio_lambda()

    for view, param_risk in [("base", False), ("parameter risk", True)]:
        gross, ceded = simulate_view(args.years, args.seed, lam, p, body,
                                     excess, p["xi"], p["sigma"], param_risk)
        rows = []
        for r in RETENTIONS:
            for k in MULTIPLES:
                limit = k * (p["cap"] - r)
                paid = np.minimum(ceded[r], limit)
                rows.append({
                    "retention": f"{r / 1e6:.0f}M",
                    "yearly_limit": "none" if np.isinf(k) else
                                    f"{k} x = {limit / 1e6:.0f}M",
                    "capital": capital(gross - paid) / 1e6,
                    "recovery": paid.mean() / 1e6,
                    # Share of years when claims go past the limit.
                    "used_up_%": 100 * (ceded[r] > limit).mean()})
        print(f"\n{view}: capital without reinsurance "
              f"{capital(gross) / 1e6:.1f}M EUR")
        print(pd.DataFrame(rows).round(1).to_string(index=False))


if __name__ == "__main__":
    main()