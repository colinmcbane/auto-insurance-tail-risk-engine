"""
Tail fit validation: does the fitted GPD describe the large claims, and
does its shape (xi) depend on where the threshold is placed?

Three pieces of evidence:
1. QQ plot: observed large claims against the fitted GPD, with a 95%
   band showing how far 212 claims would stray by chance alone.
2. Anderson-Darling test: one number for the overall fit, weighted
   towards the tails, with a bootstrap p-value.
3. Threshold stability: xi refitted at thresholds from p95 to p99.5.
   If the GPD holds above u, xi should stay roughly flat above u.

Run from the repo root:
    python src/validate_tail.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import genpareto

from simulate_losses import PARAMS_PATH, onlevel_amounts

FIG_DIR = Path("outputs/figures")
N_BOOT = 1_000
SEED = 2027
QUANTILES = [0.95, 0.96, 0.97, 0.975, 0.98, 0.985, 0.99, 0.9925, 0.995]


def anderson_darling(excess: np.ndarray, xi: float, sigma: float) -> float:
    """Distance between the data and a GPD, weighted towards the tails."""
    n = len(excess)
    s = np.sort(excess)
    log_cdf = genpareto.logcdf(s, xi, scale=sigma)
    log_sf = genpareto.logsf(s, xi, scale=sigma)
    i = np.arange(1, n + 1)
    return -n - np.mean((2 * i - 1) * (log_cdf + log_sf[::-1]))


def check_fit(excess: np.ndarray, xi: float, sigma: float,
              rng: np.random.Generator) -> dict:
    """Simulate claims from the fitted GPD to get the band and p-value."""
    n = len(excess)
    sims = np.empty((N_BOOT, n))
    ad_sims = np.empty(N_BOOT)
    for b in range(N_BOOT):
        s = np.sort(genpareto.rvs(xi, scale=sigma, size=n, random_state=rng))
        sims[b] = s
        # Refit each time: our own xi and sigma were fitted to the data,
        # so skipping this would make the test too easy to pass.
        xi_b, _, sigma_b = genpareto.fit(s, floc=0)
        ad_sims[b] = anderson_darling(s, xi_b, sigma_b)
    lo, hi = np.quantile(sims, [0.025, 0.975], axis=0)
    ad = anderson_darling(excess, xi, sigma)
    # The +1 counts the observed sample, so p can never be exactly 0.
    p_value = (1 + (ad_sims >= ad).sum()) / (N_BOOT + 1)
    return {"lo": lo, "hi": hi, "ad": ad, "p": p_value}


def threshold_table(x: np.ndarray, rng: np.random.Generator) -> pd.DataFrame:
    """Refit xi at each threshold, with a 95% bootstrap interval."""
    rows = []
    for q in QUANTILES:
        u = np.quantile(x, q)
        exc = x[x > u] - u
        xi, _, sigma = genpareto.fit(exc, floc=0)
        boot = [genpareto.fit(rng.choice(exc, len(exc)), floc=0)[0]
                for _ in range(N_BOOT)]
        lo, hi = np.quantile(boot, [0.025, 0.975])
        rows.append({"quantile": q, "u": u, "claims": len(exc),
                     "xi": xi, "lo": lo, "hi": hi, "sigma": sigma})
    return pd.DataFrame(rows)


def main() -> None:
    """Print the validation evidence and save both charts."""
    rng = np.random.default_rng(SEED)
    p = pd.read_parquet(PARAMS_PATH).iloc[0]
    u, xi, sigma = p["u"], p["xi"], p["sigma"]

    x = np.asarray(onlevel_amounts(), dtype=float)
    excess = np.sort(x[x > u] - u)
    n = len(excess)

    fit = check_fit(excess, xi, sigma, rng)
    outside = (excess < fit["lo"]) | (excess > fit["hi"])
    print(f"large claims above u       {n}  (u = {u:,.0f} EUR)")
    print(f"fitted xi / sigma          {xi:.3f} / {sigma:,.0f}")
    print(f"Anderson-Darling           {fit['ad']:.3f}  (p = {fit['p']:.3f})")
    print(f"QQ points outside band     {outside.sum()} of {n}")
    print(f"largest claim              {(excess[-1] + u) / 1e6:.2f}M EUR  "
          f"(band {(fit['lo'][-1] + u) / 1e6:.2f}M to "
          f"{(fit['hi'][-1] + u) / 1e6:.2f}M)")

    table = threshold_table(x, rng)
    print("\nxi by threshold (95% bootstrap interval)")
    print(table.to_string(index=False, formatters={
        "quantile": "{:.4f}".format, "u": "{:,.0f}".format,
        "xi": "{:.3f}".format, "lo": "{:.3f}".format,
        "hi": "{:.3f}".format, "sigma": "{:,.0f}".format}))

    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # Log axes, because claims run from thousands to millions of euros.
    model = genpareto.ppf((np.arange(1, n + 1) - 0.5) / n, xi, scale=sigma)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.fill_between(model + u, fit["lo"] + u, fit["hi"] + u, alpha=0.2,
                    label="95% band if the GPD is right")
    ax.plot(model + u, model + u, color="black", lw=1, label="perfect fit")
    ax.scatter(model + u, excess + u, s=14, label="observed claims")
    ax.set(xscale="log", yscale="log",
           xlabel="Claim size expected from the GPD (EUR)",
           ylabel="Observed claim size (EUR)",
           title="Large-claim QQ plot")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "tail_qq.png", dpi=150)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.fill_between(table.u, table.lo, table.hi, alpha=0.2,
                    label="95% bootstrap interval")
    ax.plot(table.u, table.xi, marker="o", label="fitted xi")
    ax.axvline(u, color="black", ls="--", lw=1, label="chosen threshold")
    ax.axhline(xi, color="grey", ls=":", lw=1, label=f"base xi = {xi:.2f}")
    ax.set(xlabel="Threshold u (EUR, Dec 2025 prices)",
           ylabel="Tail shape xi", title="Tail shape by threshold")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "tail_xi_stability.png", dpi=150)
    print("\nsaved outputs/figures/tail_qq.png and tail_xi_stability.png")


if __name__ == "__main__":
    main()