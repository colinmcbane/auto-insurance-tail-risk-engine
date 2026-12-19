"""
Build the spliced severity model used by the simulation, in Dec 2025
euros:
    body  (claims <= u): Gamma, right-truncated at u, fitted by MLE
    tail  (claims >  u): GPD from fit_tail_gpd.py
    mix:  P(claim > u) = p_u, the empirical tail share
    cap:  each claim is paid up to a per-claim limit, min(X, cap), like
          an excess-of-loss retention; cap = inf gives the uncapped run

The truncated body fit matters: an ordinary Gamma fitted to the body
would leak probability above u, double counting the tail the GPD
covers. The cap is different: large claims still happen at their full
probability, only the payout is limited.

Also reports repeated exact amounts, since French motor data contains
fixed-rate settlement claims that no smooth curve will match point by
point; the body only needs to get the mean and spread right.

Run from the repo root after fit_tail_gpd.py:
    python src/fit_severity_splice.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import gamma, genpareto

from fit_tail_gpd import CHOSEN_Q, onlevel_amounts

TAIL_PATH = Path("data/processed/tail_gpd_params.parquet")
OUT_PATH = Path("data/processed/severity_splice_params.parquet")
FIG_PATH = Path("outputs/figures/severity_splice_fit.png")
# Base per-claim cap; sensitivities are run in the simulation.
CAP = 20_000_000
N_CHECK = 2_000_000
SEED = 2027


def fit_truncated_gamma(body: np.ndarray, u: float) -> tuple:
    """MLE of a Gamma right-truncated at u; return (shape, scale).

    Truncated log-likelihood: sum of log f(x) minus n * log F(u).
    The mean per claim is minimized so the tolerance means the same
    thing whatever the sample size. Parameters are optimized on the
    log scale so they stay positive.
    """
    def nll(theta):
        a, s = np.exp(theta)
        return -(gamma.logpdf(body, a, scale=s).mean()
                 - gamma.logcdf(u, a, scale=s))

    # Method of moments gives a sensible starting point.
    m, v = body.mean(), body.var()
    start = np.log([m * m / v, v / m])
    res = minimize(nll, start, method="Nelder-Mead",
                   options={"maxiter": 2000, "xatol": 1e-8, "fatol": 1e-10})
    if not res.success:
        raise RuntimeError(f"truncated Gamma fit failed: {res.message}")
    return tuple(np.exp(res.x))


def sample_severity(n: int, rng, params: dict, xi: float = None,
                    sigma: float = None, cap: float = None) -> np.ndarray:
    """Draw n claim payouts from the spliced model.

    xi, sigma and cap default to the base values, so the simulation can
    pass sensitivity values without refitting anything here. Pass
    cap=np.inf for the uncapped gross run.
    """
    xi = params["xi"] if xi is None else xi
    sigma = params["sigma"] if sigma is None else sigma
    cap = params["cap"] if cap is None else cap
    u, a, s = params["u"], params["shape"], params["scale"]

    out = np.empty(n)
    is_tail = rng.random(n) < params["p_u"]
    n_tail = int(is_tail.sum())

    # Inverse-CDF sampling restricted to the body range (0, u].
    body_top = gamma.cdf(u, a, scale=s)
    out[~is_tail] = gamma.ppf(rng.random(n - n_tail) * body_top,
                              a, scale=s)

    # Full GPD draw, then the payout is limited at the cap.
    out[is_tail] = np.minimum(
        u + genpareto.ppf(rng.random(n_tail), xi, scale=sigma), cap)
    return out


def repeated_amounts(x: np.ndarray, top: int = 3) -> pd.Series:
    """Share of claims at the most common exact amounts."""
    counts = pd.Series(np.round(x, 2)).value_counts().head(top)
    return counts / len(x)


def plot(x, sim, params) -> None:
    """Body density fit and overall empirical vs model quantiles."""
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    u, a, s = params["u"], params["shape"], params["scale"]

    body = x[x <= u]
    bins = np.linspace(0, u, 80)
    ax[0].hist(body, bins=bins, density=True, alpha=0.5, label="actual")
    grid = np.linspace(bins[1], u, 400)
    dens = gamma.pdf(grid, a, scale=s) / gamma.cdf(u, a, scale=s)
    ax[0].plot(grid, dens, color="tab:red", label="truncated Gamma")
    ax[0].set(title="Body: claims up to u", xlabel="claim (EUR)",
              ylabel="density")
    ax[0].legend()

    probs = np.linspace(0.01, 0.999, 300)
    ax[1].loglog(np.quantile(sim, probs), np.quantile(x, probs), ".", ms=3)
    lims = [x.min(), np.quantile(x, 0.999)]
    ax[1].loglog(lims, lims, color="tab:red", ls="--")
    ax[1].set(title="Whole curve: model vs actual quantiles",
              xlabel="model (EUR)", ylabel="actual (EUR)")

    fig.tight_layout()
    FIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_PATH, dpi=150)


def main() -> None:
    """Fit the body, combine with the tail, check and save."""
    x = onlevel_amounts()
    tail = pd.read_parquet(TAIL_PATH).loc[CHOSEN_Q]
    u = float(tail["threshold_u"])

    body = x[x <= u]
    shape, scale = fit_truncated_gamma(body, u)
    params = {"u": u, "p_u": float((x > u).mean()), "shape": shape,
              "scale": scale, "xi": float(tail["xi"]),
              "sigma": float(tail["sigma"]), "cap": CAP}

    rng = np.random.default_rng(SEED)
    sim = sample_severity(N_CHECK, rng, params)
    sim_body = sim[sim <= u]

    print(f"threshold u                {u:,.0f}")
    print(f"tail share p_u             {params['p_u']:.5f}")
    print(f"Gamma shape, scale         {shape:.3f}, {scale:,.0f}")
    print(f"per-claim cap              {CAP:,.0f}")
    print(f"draws paid at the cap      {(sim >= CAP).sum():,} "
          f"of {N_CHECK:,}")
    print("\nmost common exact amounts (share of claims)")
    for amt, share in repeated_amounts(x).items():
        print(f"  {amt:>12,.2f}   {share:.3f}")

    print("\n                       actual      model")
    print(f"body mean          {body.mean():>10,.0f} {sim_body.mean():>10,.0f}")
    print(f"body std           {body.std():>10,.0f} {sim_body.std():>10,.0f}")
    for q in (0.25, 0.5, 0.75, 0.9, 0.99):
        print(f"overall p{q*100:<5g}     {np.quantile(x, q):>10,.0f} "
              f"{np.quantile(sim, q):>10,.0f}")
    print(f"overall mean       {x.mean():>10,.0f} {sim.mean():>10,.0f}")
    print(f"\nmodel mean is from {N_CHECK:,} draws; with a heavy tail it "
          "moves between seeds, so treat it as approximate")

    plot(x, sim, params)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([params]).to_parquet(OUT_PATH)


if __name__ == "__main__":
    main()