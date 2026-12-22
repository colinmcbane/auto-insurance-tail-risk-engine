"""
Compound Poisson simulation of annual aggregate claim losses for a
static portfolio, in Dec 2025 euros.

Portfolio: every policy in model_frame, insured for one full year at
the reported-claims frequency (base case). A Poisson GLM with an
intercept reproduces the total observed claims on its training data,
so the portfolio claim rate is
    lambda = train claims per exposure-year * number of policies.

Poisson thinning splits claims into two independent streams:
  attritional (<= u): count ~ Poisson(lambda * (1 - p_u)); with about
      67,000 claims a year their sum is near-Normal, so it is drawn as
      Normal(N * mean, N * var) using the actual on-levelled body
      moments (which also corrects the Gamma's understated spread)
  large (> u): count ~ Poisson(lambda * p_u); each claim drawn from the
      GPD and paid up to the per-claim cap

Years are simulated in chunks so memory stays low on a small server.
Peak memory is measured by the process itself, so no extra system
tools are needed.

Run from the repo root after fit_severity_splice.py:
    python src/simulate_losses.py --years 10000
"""

import argparse
import resource
import sys
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy.stats import genpareto

from fit_freq_glm import DB_PATH
from fit_tail_gpd import onlevel_amounts

PARAMS_PATH = Path("data/processed/severity_splice_params.parquet")
OUT_DIR = Path("data/processed")
LEVEL = 0.995


def portfolio_lambda() -> tuple:
    """Return (expected claims per year, number of policies).

    model_frame has one row per policy, so COUNT(*) is the policy count.
    """
    with duckdb.connect(str(DB_PATH), read_only=True) as con:
        freq, n_pol = con.execute("""
            SELECT
                SUM(claim_nb) FILTER (WHERE split = 'train')
                  / SUM(exposure) FILTER (WHERE split = 'train'),
                COUNT(*)
            FROM model_frame
        """).fetchone()
    return float(freq) * n_pol, n_pol


def capped_gpd_mean(u, xi, sigma, cap) -> float:
    """Exact mean of min(u + GPD, cap), used to check the simulation."""
    c = cap - u
    if np.isinf(c):
        return u + sigma / (1 - xi)
    return u + sigma / (1 - xi) * (1 - (1 + xi * c / sigma) ** (1 - 1 / xi))


def refit_sigma(excess: np.ndarray, xi: float) -> float:
    """Maximum-likelihood GPD scale with the shape held fixed at xi.

    When testing a different xi, refitting sigma keeps the tail anchored
    to the observed large claims. Changing xi alone would also shift the
    average large claim, mixing two effects in one scenario.
    """
    _, _, scale = genpareto.fit(excess, f0=xi, floc=0)
    return scale


def simulate_chunk(n_years, rng, lam_body, lam_tail, body_m, body_v,
                   u, xi, sigma, cap) -> np.ndarray:
    """Annual total losses for one chunk of simulated years."""
    n_body = rng.poisson(lam_body, n_years)
    body = (n_body * body_m
            + np.sqrt(n_body * body_v) * rng.standard_normal(n_years))

    n_tail = rng.poisson(lam_tail, n_years)
    sizes = np.minimum(
        u + genpareto.ppf(rng.random(n_tail.sum()), xi, scale=sigma), cap)
    # Sum each year's large claims: label every draw with its year.
    year_of = np.repeat(np.arange(n_years), n_tail)
    tail = np.bincount(year_of, weights=sizes, minlength=n_years)
    return body + tail


def var_tvar(losses: np.ndarray, level: float) -> tuple:
    """Value at Risk and Tail Value at Risk at the given level."""
    var = np.quantile(losses, level)
    return var, losses[losses >= var].mean()


def peak_memory_mb() -> float:
    """Peak memory of this process in MB.

    The operating system reports kilobytes on Linux and bytes on macOS.
    """
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 1024**2 if sys.platform == "darwin" else peak / 1024


def main() -> None:
    """Simulate, check the mean against the exact value, and save."""
    t0 = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=int, default=10_000)
    ap.add_argument("--chunk", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--cap", type=float, default=None,
                    help="per-claim cap in EUR; 'inf' for uncapped")
    ap.add_argument("--xi", type=float, default=None)
    ap.add_argument("--sigma", type=float, default=None)
    ap.add_argument("--tag", default="base")
    ap.add_argument("--sev-factor", type=float, default=1.0,
                    help="multiply every claim size (inflation scenario)")
    ap.add_argument("--freq-factor", type=float, default=1.0,
                    help="multiply claim frequency (paid-only scenario)")
    args = ap.parse_args()

    p = pd.read_parquet(PARAMS_PATH).iloc[0]
    u, p_u = p["u"], p["p_u"]
    xi = p["xi"] if args.xi is None else args.xi
    sigma = p["sigma"] if args.sigma is None else args.sigma
    cap = p["cap"] if args.cap is None else args.cap

    x = onlevel_amounts()
    body = x[x <= u]
    body_m, body_v = body.mean(), body.var()

    # xi scenario: refit sigma on the same exceedances (see refit_sigma).
    if args.xi is not None and args.sigma is None:
        sigma = refit_sigma(x[x > u] - u, xi)

    # Inflation scales every claim, so the threshold and the GPD scale
    # move with it. The cap stays in nominal euros, because it is a fixed
    # modelling ceiling, not a policy limit.
    f = args.sev_factor
    u, sigma = u * f, sigma * f
    body_m, body_v = body_m * f, body_v * f**2

    lam, n_pol = portfolio_lambda()
    # Paid-only lower bound: drop the share of claims with no paid cost.
    lam *= args.freq_factor
    lam_body, lam_tail = lam * (1 - p_u), lam * p_u

    rng = np.random.default_rng(args.seed)
    start = time.time()
    chunks, done = [], 0
    while done < args.years:
        n = min(args.chunk, args.years - done)
        chunks.append(simulate_chunk(n, rng, lam_body, lam_tail, body_m,
                                     body_v, u, xi, sigma, cap))
        done += n
    losses = np.concatenate(chunks)
    secs = time.time() - start

    exact_mean = (lam_body * body_m
                  + lam_tail * capped_gpd_mean(u, xi, sigma, cap))
    var, tvar = var_tvar(losses, LEVEL)

    print(f"policies                   {n_pol:,}")
    print(f"expected claims per year   {lam:,.0f}  "
          f"(large: {lam_tail:,.0f})")
    print(f"xi, sigma, cap             {xi:.3f}, {sigma:,.0f}, {cap:,.0f}")
    print(f"seed                       {args.seed}")
    print(f"years simulated            {len(losses):,}  ({secs:.1f}s)")
    print(f"\nmean annual loss, sim      {losses.mean() / 1e6:,.1f}M EUR")
    print(f"mean annual loss, exact    {exact_mean / 1e6:,.1f}M EUR")
    print(f"std annual loss            {losses.std() / 1e6:,.1f}M EUR")
    print(f"VaR 99.5% (1 in 200)       {var / 1e6:,.1f}M EUR")
    print(f"TVaR 99.5%                 {tvar / 1e6:,.1f}M EUR")
    print(f"capital = VaR - mean       "
          f"{(var - losses.mean()) / 1e6:,.1f}M EUR")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.save(OUT_DIR / f"sim_losses_{args.tag}.npy",
            losses.astype(np.float32))

    print(f"\ntotal run time             {time.time() - t0:.1f}s")
    print(f"peak memory                {peak_memory_mb():.0f} MB")


if __name__ == "__main__":
    main()