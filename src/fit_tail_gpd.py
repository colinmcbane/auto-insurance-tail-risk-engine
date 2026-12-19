"""
Fit a Generalized Pareto Distribution (GPD) to large claims, in Dec 2025
euros, for the tail of the spliced severity model.

Extreme value theory says excesses over a high threshold follow a GPD,
whatever the body looks like. The shape xi sets tail weight:
xi > 0 means a heavy (Pareto-like) tail, and xi >= 1 means an infinite
mean, which would break the capital metrics.

Checks:
  1. Mean-excess plot: roughly linear and rising above u means GPD fits.
  2. Shape stability: xi should be similar across nearby thresholds.
  3. Bootstrap interval for xi, since only ~200 claims sit above u.
  4. QQ plot of fitted vs actual large claims.

Run from the repo root after onlevel_severity.py:
    python src/fit_tail_gpd.py
"""

import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import genpareto

from onlevel_severity import BASE_YEAR, train_amounts

FACTORS_PATH = Path("data/processed/onlevel_factors.parquet")
OUT_PATH = Path("data/processed/tail_gpd_params.parquet")
FIG_PATH = Path("outputs/figures/tail_gpd_diagnostics.png")
# p99 is the chosen threshold; p95 and p97.5 test shape stability.
THRESHOLD_QS = (0.95, 0.975, 0.99)
CHOSEN_Q = 0.99
N_BOOT = 500
SEED = 2027


def onlevel_amounts() -> np.ndarray:
    """Train claim amounts scaled to Dec 2025 euros, sorted ascending."""
    factors = pd.read_parquet(FACTORS_PATH)
    f_hist = float(factors.loc[BASE_YEAR, "f_hist"])
    return np.sort(train_amounts() * f_hist)


def fit_gpd(excess: np.ndarray) -> tuple:
    """Fit GPD to excesses with location fixed at 0; return (xi, sigma)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        xi, _, sigma = genpareto.fit(excess, floc=0)
    return xi, sigma


def bootstrap_xi(excess: np.ndarray, rng) -> tuple:
    """95% percentile bootstrap interval for the shape parameter."""
    draws = [fit_gpd(rng.choice(excess, len(excess)))[0]
             for _ in range(N_BOOT)]
    return tuple(np.percentile(draws, [2.5, 97.5]))


def mean_excess(x: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Average amount by which claims exceed each threshold in grid."""
    return np.array([(x[x > u] - u).mean() for u in grid])


def plot(x, u, xi, sigma, stability) -> None:
    """Mean-excess, shape stability and QQ panels in one figure."""
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))

    grid = np.quantile(x, np.linspace(0.80, 0.995, 60))
    ax[0].plot(grid, mean_excess(x, grid), marker=".")
    ax[0].axvline(u, color="tab:red", ls="--", label="chosen u")
    ax[0].set(title="Mean excess", xlabel="threshold (EUR)",
              ylabel="mean excess (EUR)")
    ax[0].legend()

    ax[1].errorbar(stability["threshold_u"], stability["xi"],
                   yerr=[stability["xi"] - stability["xi_lo"],
                         stability["xi_hi"] - stability["xi"]],
                   fmt="o", capsize=4)
    ax[1].set(title="Shape xi by threshold (95% bootstrap)",
              xlabel="threshold (EUR)", ylabel="xi")

    excess = x[x > u] - u
    probs = (np.arange(1, len(excess) + 1) - 0.5) / len(excess)
    fitted = u + genpareto.ppf(probs, xi, scale=sigma)
    ax[2].loglog(fitted, np.sort(excess) + u, "o", ms=3)
    lims = [u, max(fitted.max(), excess.max() + u)]
    ax[2].loglog(lims, lims, color="tab:red", ls="--")
    ax[2].set(title="QQ: GPD fit vs actual", xlabel="fitted (EUR)",
              ylabel="actual (EUR)")

    fig.tight_layout()
    FIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_PATH, dpi=150)


def main() -> None:
    """Fit across thresholds, report the chosen tail and save it."""
    rng = np.random.default_rng(SEED)
    x = onlevel_amounts()

    rows = []
    for q in THRESHOLD_QS:
        u = float(np.quantile(x, q))
        excess = x[x > u] - u
        xi, sigma = fit_gpd(excess)
        lo, hi = bootstrap_xi(excess, rng)
        rows.append({"q": q, "threshold_u": u, "n_exceed": len(excess),
                     "xi": xi, "xi_lo": lo, "xi_hi": hi, "sigma": sigma,
                     "cost_share": x[x > u].sum() / x.sum()})
    stability = pd.DataFrame(rows).set_index("q")

    chosen = stability.loc[CHOSEN_Q]
    u, xi, sigma = chosen["threshold_u"], chosen["xi"], chosen["sigma"]

    # Compare fitted and empirical quantiles inside the tail.
    tail = x[x > u]
    checks = []
    for p in (0.5, 0.9, 0.99):
        checks.append({"tail_quantile": p,
                       "empirical": np.quantile(tail, p),
                       "fitted": u + genpareto.ppf(p, xi, scale=sigma)})

    print(f"train claims (Dec 2025 EUR)   {len(x):,}")
    print(f"largest claim                 {x.max():,.0f}")
    print("\nshape stability across thresholds")
    print(stability.round({"threshold_u": 0, "xi": 3, "xi_lo": 3,
                           "xi_hi": 3, "sigma": 0,
                           "cost_share": 3}).to_string())
    print(f"\nchosen threshold u            {u:,.0f}  (p{CHOSEN_Q*100:g})")
    print(f"xi (shape)                    {xi:.3f}")
    print(f"sigma (scale)                 {sigma:,.0f}")
    print(f"finite mean                   {xi < 1}")
    print(f"finite variance               {xi < 0.5}")
    print("\nfitted vs empirical, within the tail")
    # Round only the euro columns so the quantile labels stay readable.
    print(pd.DataFrame(checks).round({"empirical": 0, "fitted": 0})
          .to_string(index=False))

    plot(x, u, xi, sigma, stability)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    stability.assign(chosen=stability.index == CHOSEN_Q).to_parquet(OUT_PATH)


if __name__ == "__main__":
    main()