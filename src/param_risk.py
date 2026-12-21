"""
Capital including parameter risk.

The base run treats the fitted tail (xi = 0.823) as exactly true. With
only 212 large claims it is not. Here, every block of simulated years
uses its own tail parameters, refitted on a bootstrap resample of the
large claims. The share of claims above the threshold, p_u, is
resampled too. The resulting losses mix random-claims risk with
not-knowing-the-parameters risk, which is the honest capital figure.

It also answers: if we hold base capital (VaR from the fitted
parameters), how often is it actually exceeded once parameter risk is
included? If more than 0.5% of years, the base number under-covers.

Run from the repo root:
    python src/param_risk.py --years 100000          # quick Mac test
    python src/param_risk.py --years 1000000 --tag param_boot   # server
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import genpareto

from simulate_losses import (PARAMS_PATH, onlevel_amounts, peak_memory_mb,
                             portfolio_lambda, simulate_chunk, var_tvar)

LEVEL = 0.995
OUT_DIR = Path("data/processed")
BASE_VAR = 376.8e6  # pooled 10M-year base VaR, fitted parameters only


def main() -> None:
    """Simulate with a fresh bootstrap parameter draw per block."""
    t0 = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=int, default=100_000)
    # Years per parameter draw: 1,000 gives 1,000 draws per 1M years,
    # enough to map the parameter uncertainty well.
    ap.add_argument("--chunk", type=int, default=1_000)
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--tag", default="param_test")
    ap.add_argument("--vary", choices=["all", "shape", "count"],
                    default="all",
                    help="which parameters to resample: all, the tail "
                         "shape (xi, sigma) only, or the large-claim "
                         "share p_u only")
    args = ap.parse_args()

    p = pd.read_parquet(PARAMS_PATH).iloc[0]
    u, p_u, cap = p["u"], p["p_u"], p["cap"]

    x = onlevel_amounts()
    body = x[x <= u]
    body_m, body_v = body.mean(), body.var()
    excess = x[x > u] - u
    n_claims = len(x)

    lam, _ = portfolio_lambda()

    # Separate generators: one for losses (same seed as the base run,
    # so results stay comparable), one for the parameter resampling.
    rng = np.random.default_rng(args.seed)
    boot = np.random.default_rng(args.seed + 1)

    chunks, draws, done = [], [], 0
    while done < args.years:
        n = min(args.chunk, args.years - done)
        # Resample the claims: the number above u and their sizes.
        # Count risk: how many claims land above u.
        if args.vary in ("all", "count"):
            n_exc = boot.binomial(n_claims, p_u)
            p_b = n_exc / n_claims
        else:
            n_exc, p_b = len(excess), p_u
        # Shape risk: how heavy the tail is, refitted on resampled claims.
        if args.vary in ("all", "shape"):
            sample = boot.choice(excess, size=n_exc, replace=True)
            xi_b, _, sigma_b = genpareto.fit(sample, floc=0)
        else:
            xi_b, sigma_b = p["xi"], p["sigma"]
        draws.append((xi_b, sigma_b, p_b))

        chunks.append(simulate_chunk(n, rng, lam * (1 - p_b), lam * p_b,
                                     body_m, body_v, u, xi_b, sigma_b, cap))
        done += n
    losses = np.concatenate(chunks)
    d = pd.DataFrame(draws, columns=["xi", "sigma", "p_u"])

    var, tvar = var_tvar(losses, LEVEL)
    mean = losses.mean()
    exceed = (losses > BASE_VAR).mean()

    print(f"years simulated            {args.years:,}  "
          f"({len(d):,} parameter draws)")
    print(f"xi draws  5% / 50% / 95%   "
          f"{d.xi.quantile(.05):.3f} / {d.xi.median():.3f} / "
          f"{d.xi.quantile(.95):.3f}   (share >= 1: {(d.xi >= 1).mean():.1%})")
    print()
    print(f"mean annual loss           {mean / 1e6:.1f}M EUR")
    print(f"VaR 99.5% (1 in 200)       {var / 1e6:.1f}M EUR")
    print(f"TVaR 99.5%                 {tvar / 1e6:.1f}M EUR")
    print(f"capital = VaR - mean       {(var - mean) / 1e6:.1f}M EUR")
    print()
    print(f"years above base VaR       {exceed:.2%}  (target 0.50%)")
    print(f"implied return period      1 in {1 / max(exceed, 1e-9):,.0f}")
    print()
    print(f"total run time             {time.time() - t0:.1f}s")
    print(f"peak memory                {peak_memory_mb():.0f} MB")

    np.save(OUT_DIR / f"sim_losses_{args.tag}.npy", losses.astype(np.float32))
    d.to_parquet(OUT_DIR / f"param_draws_{args.tag}.parquet")


if __name__ == "__main__":
    main()