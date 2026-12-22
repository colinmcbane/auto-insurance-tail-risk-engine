"""
Hail stress test, following docs/hail_preregistration.md.

1. Backtest: would a model built on pre-2022 events have allowed for the
   2022 hail year? The pass rules were committed before this was run.
2. Capital: how much does hail add when a bad year hits every car at
   once, compared with separate claims of the same average cost?
3. Reverse stress: how much of region R24 would one storm have to
   damage to cost as much as the whole base capital?

Hail is an add-on. The liability data behind the base model has none.

Run from the repo root:
    python src/hail_stress.py
"""

import argparse
from pathlib import Path

import duckdb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import lognorm, norm

from onlevel_severity import INDEX_PATH, onlevel_factor
from reinsurance import capital, simulate_view
from simulate_losses import (DB_PATH, PARAMS_PATH, onlevel_amounts,
                             portfolio_lambda)

# Public inputs, fixed in the pre-registration (EUR, national level).
CARS = 44_280_000
COST_2021, COST_2022, COST_2023 = 310e6, 1_620e6, 670e6
AVG_CLAIM_2022 = 3_200
CLAIMS_2014 = 496_000 / 2
MEAN = COST_2021 * 1.06              # 2021 cost in 2022 prices
COST_2014 = CLAIMS_2014 * AVG_CLAIM_2022
LIMIT_YEARS = 200                    # Model A fails if 2022 is rarer
FIG_PATH = Path("outputs/figures/hail_return_periods.png")


def fit_lognormal(mean: float, cost: float, years: float):
    """Lognormal with this mean, where `cost` is a 1-in-`years` event."""
    # Write the cost's quantile as mean * exp(z*s - s^2/2) and solve for
    # s. The smaller root is the one with the less extreme tail.
    z = norm.ppf(1 - 1 / years)
    disc = z ** 2 - 2 * np.log(cost / mean)
    if disc < 0:
        raise ValueError(f"no lognormal makes this a 1-in-{years} year")
    s = z - np.sqrt(disc)
    return lognorm(s, scale=mean * np.exp(-s ** 2 / 2))


def main() -> None:
    """Run the backtest, the capital test and the reverse stress."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=int, default=1_000_000)
    ap.add_argument("--seed", type=int, default=2027)
    args = ap.parse_args()

    # 1. Backtest at the national level, in 2022 prices.
    print("Model A: how rare does it rate the 2022 cost?")
    for years in (20, 15, 50):
        m = fit_lognormal(MEAN, COST_2014, years)
        rp = 1 / m.sf(COST_2022)
        role = "main " if years == 20 else "check"
        print(f"  {role} 2014 as 1-in-{years}: 2022 is 1-in-{rp:,.0f}  "
              f"{'FAIL' if rp > LIMIT_YEARS else 'PASS'}")
    model_a = fit_lognormal(MEAN, COST_2014, 20)
    model_b = fit_lognormal(MEAN, COST_2022, 50)
    lo, hi = model_b.ppf([0.05, 0.95])
    print(f"Model B: 2023 cost {COST_2023 / 1e6:.0f}M, 5% to 95% range "
          f"{lo / 1e6:.0f}M to {hi / 1e6:.0f}M  "
          f"{'PASS' if lo <= COST_2023 <= hi else 'FAIL'}")

    # 2. Capital for this portfolio, in December 2025 prices.
    with duckdb.connect(str(DB_PATH), read_only=True) as con:
        n_pol, n_r24 = con.execute("""
            SELECT COUNT(*), COUNT(*) FILTER (WHERE region = 'R24')
            FROM model_frame
        """).fetchone()
    index = pd.read_parquet(INDEX_PATH)["repair_index"]
    uplift = onlevel_factor(index, 2022)
    scale = n_pol / CARS * uplift
    claim = AVG_CLAIM_2022 * uplift

    p = pd.read_parquet(PARAMS_PATH).iloc[0]
    x = np.asarray(onlevel_amounts(), dtype=float)
    body, excess = x[x <= p["u"]], x[x > p["u"]] - p["u"]
    lam, _ = portfolio_lambda()
    gross, _ = simulate_view(args.years, args.seed, lam, p, body, excess,
                             p["xi"], p["sigma"], False)
    base = capital(gross)

    # Hail has its own generator, so the base losses stay unchanged.
    # Both models use the same draws, so they differ only by design.
    rng = np.random.default_rng(args.seed + 500)
    draws = rng.random(args.years)
    # Independent hail: many separate claims. The total is close to
    # normal. Claim sizes are assumed to vary as much as their average.
    mean_hail = MEAN * scale
    sd = np.sqrt(2 * mean_hail * claim)
    cases = {"independent hail": rng.normal(mean_hail, sd, args.years),
             "clustered, model A": model_a.ppf(draws) * scale,
             "clustered, model B": model_b.ppf(draws) * scale}

    print(f"\nportfolio share {n_pol / CARS:.2%}, price uplift from 2022 "
          f"{uplift:.3f}, average hail cost {mean_hail / 1e6:.1f}M EUR")
    print(f"base capital {base / 1e6:.1f}M EUR")
    rows = [{"hail": name, "avg_cost": h.mean() / 1e6,
             "capital_alone": capital(h) / 1e6,
             "capital_with_base": capital(gross + h) / 1e6,
             "added": (capital(gross + h) - base) / 1e6}
            for name, h in cases.items()]
    print(pd.DataFrame(rows).round(2).to_string(index=False))
    repeat = COST_2022 * scale
    print(f"cost of repeating 2022 here   {repeat / 1e6:.1f}M EUR")

    # 3. Reverse stress for the largest region.
    needed = base / claim
    print(f"\nR24 has {n_r24:,} cars. A storm damaging {needed:,.0f} of them "
          f"({needed / n_r24:.1%}) costs as much as base capital.")

    years = np.logspace(np.log10(2), 3, 200)
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    for label, m in [("Model A (before 2022)", model_a),
                     ("Model B (includes 2022)", model_b)]:
        ax.plot(years, m.isf(1 / years) / 1e6, label=label)
    for label, cost in [("2014", COST_2014), ("2022", COST_2022),
                        ("2023", COST_2023)]:
        ax.axhline(cost / 1e6, color="grey", ls=":", lw=1)
        ax.text(2.1, cost / 1e6, label, va="bottom")
    ax.axvline(LIMIT_YEARS, color="black", ls="--", lw=1,
               label="1-in-200 pass limit")
    ax.set(xscale="log", xlabel="Return period (years)",
           ylabel="National car hail cost (M EUR, 2022 prices)",
           title="How rare was the 2022 hail year?")
    ax.set_xticks([2, 5, 10, 20, 50, 100, 200, 500, 1000])
    ax.set_xticklabels([2, 5, 10, 20, 50, 100, 200, 500, 1000])
    ax.legend()
    fig.tight_layout()
    FIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_PATH, dpi=150)
    print(f"\nsaved {FIG_PATH}")


if __name__ == "__main__":
    main()