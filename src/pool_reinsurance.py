"""
Average the 10 reinsurance seeds, so the treaty results do not rest on
one lucky or unlucky run.

Parameter risk needs this most: each seed has only 1,000 parameter
draws, and capital is driven by the few heaviest-tailed ones. The +/-
is the standard error across seeds. It covers simulation noise only.

Run from the repo root after the 10 runs:
    python src/pool_reinsurance.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

IN_DIR = Path("data/processed")
SEEDS = range(2027, 2118, 10)
COC = 0.10  # yearly cost of holding capital
KEYS = ["view", "treaty"]


def main() -> None:
    """Print pooled capital and the break-even margin of each layer."""
    runs = pd.concat([
        pd.read_parquet(IN_DIR / f"reinsurance_s{s}.parquet").assign(seed=s)
        for s in SEEDS])
    grouped = runs.groupby(KEYS, sort=False)
    pooled = grouped[["capital", "saved", "recovery"]].mean()
    pooled["capital_se"] = grouped["capital"].std() / np.sqrt(len(SEEDS))

    print(f"average of {len(SEEDS)} seeds (M EUR a year)")
    for view, part in pooled.groupby(level="view", sort=False):
        print(f"\n{view}")
        print(part.droplevel("view").round(1).to_string())

    # Extra capital saved per extra euro of expected recovery, for each
    # step down in retention: the most that layer's margin is worth.
    print(f"\nbreak-even margin per layer, parameter risk, "
          f"{COC:.0%} cost of capital")
    part = pooled.loc["parameter risk"]
    order = ["no reinsurance"] + [f"per-claim above {r}M"
                                  for r in (10, 5, 2, 1)]
    for upper, lower in zip(order, order[1:]):
        extra = part.loc[lower] - part.loc[upper]
        margin = COC * extra["saved"] / extra["recovery"]
        print(f"{upper} -> {lower}: {margin:.0%}")

    pooled.reset_index().to_parquet(IN_DIR / "reinsurance_pooled.parquet")


if __name__ == "__main__":
    main()