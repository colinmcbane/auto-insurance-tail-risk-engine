"""
Reinsurance: how much capital does each treaty save, and what is the
most it is worth paying for?

Two treaty types, tested on the same simulated claims:
1. Per-claim excess of loss: the reinsurer pays the part of every
   single claim above a retention, up to the EUR 20M modelling cap.
2. Aggregate stop loss: the reinsurer pays when the whole year's losses
   pass an attachment point, up to a limit.

Each treaty is tested under four views of the tail: low, base and high
xi, and full parameter risk (a new bootstrap refit per 1,000 years).

A treaty is worth buying if the cost of holding the capital it saves is
more than the reinsurer's margin (premium minus expected recoveries).
No market prices are public, so the script reports the break-even
margin instead of guessing a premium.

Run from the repo root:
    python src/reinsurance.py --years 100000     # quick test
    python src/reinsurance.py                    # full 1M years
"""

import argparse
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import genpareto

from simulate_losses import (PARAMS_PATH, onlevel_amounts, portfolio_lambda,
                             var_tvar)

LEVEL = 0.995
RETENTIONS = [1e6, 2e6, 5e6, 10e6]
# Yearly cost of holding capital: 6% is the long-standing Solvency II
# risk-margin rate, 10% is closer to what shareholders might ask for.
COC_RATES = [0.06, 0.10]
CHUNK = 1_000
OUT_DIR = Path("data/processed")
FIG_PATH = Path("outputs/figures/reinsurance_capital.png")


def simulate_view(years: int, seed: int, lam: float, p: pd.Series,
                  body: np.ndarray, excess: np.ndarray, xi: float,
                  sigma: float, param_risk: bool) -> tuple:
    """Return gross yearly losses and per-claim recoveries by retention."""
    # Same seed in every view, so differences come from the tail rather
    # than from luck. Bootstrap draws use their own generator.
    rng = np.random.default_rng(seed)
    boot = np.random.default_rng(seed + 1)
    u, cap, p_u = p["u"], p["cap"], p["p_u"]
    n_claims = len(body) + len(excess)
    m1, m2 = body.mean(), np.mean(body ** 2)

    gross = np.empty(years)
    ceded = {r: np.empty(years) for r in RETENTIONS}
    for start in range(0, years, CHUNK):
        n = min(CHUNK, years - start)
        block = slice(start, start + n)
        if param_risk:
            n_exc = boot.binomial(n_claims, p_u)
            sample = boot.choice(excess, size=n_exc, replace=True)
            xi, _, sigma = genpareto.fit(sample, floc=0)
            p_b = n_exc / n_claims
        else:
            p_b = p_u

        # About 67,000 small claims a year: their total is close to
        # normal, so draw the total instead of every claim.
        lam_small = lam * (1 - p_b)
        small = rng.normal(lam_small * m1, np.sqrt(lam_small * m2), n)

        counts = rng.poisson(lam * p_b, n)
        year = np.repeat(np.arange(n), counts)
        claims = u + sigma / xi * (rng.random(counts.sum()) ** -xi - 1)
        claims = np.minimum(claims, cap)
        gross[block] = small + np.bincount(year, claims, minlength=n)

        # Only claims above the lowest retention can trigger a recovery.
        big = claims > min(RETENTIONS)
        for r in RETENTIONS:
            over = np.maximum(claims[big] - r, 0)
            ceded[r][block] = np.bincount(year[big], over, minlength=n)
    return gross, ceded


def capital(losses: np.ndarray) -> float:
    """Capital = VaR 99.5% minus the mean, as in the base run."""
    return var_tvar(losses, LEVEL)[0] - losses.mean()


def main() -> None:
    """Run all views and treaties, print the table and save the chart."""
    t0 = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=int, default=1_000_000)
    ap.add_argument("--seed", type=int, default=2027)
    args = ap.parse_args()

    p = pd.read_parquet(PARAMS_PATH).iloc[0]
    x = np.asarray(onlevel_amounts(), dtype=float)
    body, excess = x[x <= p["u"]], x[x > p["u"]] - p["u"]
    lam, _ = portfolio_lambda()

    # Refit sigma for each fixed xi, so every view still fits the data.
    views = {"xi 0.823 (base)": (p["xi"], p["sigma"], False)}
    for name, xi in [("xi 0.69", 0.69), ("xi 0.95", 0.95)]:
        sigma = genpareto.fit(excess, f0=xi, floc=0)[2]
        views[name] = (xi, sigma, False)
    views["parameter risk"] = (p["xi"], p["sigma"], True)

    rows = []
    attach = limit = None
    for view, (xi, sigma, param_risk) in views.items():
        gross, ceded = simulate_view(args.years, args.seed, lam, p, body,
                                     excess, xi, sigma, param_risk)
        if attach is None:
            # Set the stop loss once, from the base view: it covers the
            # 1-in-10 year up to the 1-in-200 year. A real contract is
            # fixed in euros even if the tail turns out to be different.
            attach = np.quantile(gross, 0.90)
            limit = np.quantile(gross, LEVEL) - attach

        treaties = {"no reinsurance": np.zeros(args.years)}
        for r in RETENTIONS:
            treaties[f"per-claim above {r / 1e6:.0f}M"] = ceded[r]
        treaties["stop loss"] = np.clip(gross - attach, 0, limit)

        gross_cap = capital(gross)
        for treaty, rec in treaties.items():
            net_cap = capital(gross - rec)
            row = {"view": view, "treaty": treaty,
                   "capital": net_cap / 1e6,
                   "saved": (gross_cap - net_cap) / 1e6,
                   "recovery": rec.mean() / 1e6}
            for c in COC_RATES:
                # A treaty that saves no capital is worth no margin.
                worth = c * max(gross_cap - net_cap, 0)
                row[f"max_margin_{c:.0%}"] = worth / 1e6
                row[f"max_load_{c:.0%}"] = (
                    100 * worth / rec.mean() if rec.mean() > 0 else np.nan)
            rows.append(row)
        print(f"done {view}")

    table = pd.DataFrame(rows)
    print(f"\nstop loss: {limit / 1e6:.1f}M cover above "
          f"{attach / 1e6:.1f}M of yearly losses")
    print("capital, saved, recovery and max_margin in M EUR a year; "
          "max_load in % of expected recoveries")
    for view, part in table.groupby("view", sort=False):
        print(f"\n{view}")
        print(part.drop(columns="view").round(1).to_string(index=False))

    table.to_parquet(OUT_DIR / "reinsurance_summary.parquet")
    wide = table.pivot(index="treaty", columns="view", values="capital")
    wide = wide.loc[table.treaty.unique(), list(views)]
    ax = wide.plot.bar(figsize=(10, 5.5), width=0.8, rot=20)
    ax.set(xlabel="", ylabel="Capital after reinsurance (M EUR)",
           title="Capital by treaty and view of the tail")
    ax.legend(title="")
    ax.figure.tight_layout()
    FIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    ax.figure.savefig(FIG_PATH, dpi=150)
    print(f"\nsaved {FIG_PATH}\ntotal run time {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()