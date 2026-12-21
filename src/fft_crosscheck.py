"""
FFT cross-check of the simulated 1-in-200 loss.

The simulator draws random years. This script computes the same annual
loss distribution directly with the Fast Fourier Transform, so it has
no sampling noise. If the two agree, the simulation engine is doing the
maths correctly.

It uses the exact same model as simulate_losses.py:
  - Attritional claims (at or below u): the simulator draws a Normal
    with mean N * body_m and variance N * body_v for a Poisson count N.
    With about 67,000 claims a year, that sum is Normal with mean
    lam_body * body_m and variance lam_body * (body_v + body_m^2)
    (the compound Poisson variance formula).
  - Large claims: Poisson(lam_tail) count, each claim min(u + GPD, cap).
    Clipping at the cap puts a lump of probability exactly at the cap.

Method: put the large-claim size on an evenly spaced grid, use the FFT
to get the compound Poisson total, then add the Normal attritional part
in the same frequency space. The grid step h is the only approximation,
so the script runs two step sizes to show the answer does not depend
on it.

Run from the repo root:
    python src/fft_crosscheck.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import genpareto, norm

from simulate_losses import (PARAMS_PATH, capped_gpd_mean, onlevel_amounts,
                             portfolio_lambda)

LEVEL = 0.995
SIM_FILES = [Path(f"data/processed/sim_losses_base_s{s}.npy")
             for s in range(2027, 2037)]
# (grid step in EUR, number of grid points). The grid must reach well
# past any plausible annual large-claim total: 2^16 x 10,000 = 655M EUR.
GRIDS = [(10_000, 2**16), (5_000, 2**17)]


def large_claim_cdf(y, u, xi, sigma, cap):
    """CDF of one large claim, min(u + GPD, cap). Jumps to 1 at the cap."""
    y = np.asarray(y, dtype=float)
    out = genpareto.cdf(np.maximum(y - u, 0.0), xi, scale=sigma)
    out[y < u] = 0.0
    out[y >= cap] = 1.0
    return out


def fft_distribution(h, n, lam_tail, u, xi, sigma, cap, body_sd):
    """Probabilities of (centred attritional + large total) on grid j*h.

    The large-claim size is discretised by rounding to the nearest grid
    point, which keeps the mean almost exactly right. The centred Normal
    is placed on the same grid, with negative values wrapping to the end
    of the array, which is how the FFT treats them.
    """
    edges = (np.arange(n) + 0.5) * h
    cdf = large_claim_cdf(edges, u, xi, sigma, cap)
    sev = np.diff(np.concatenate([[0.0], cdf]))

    k = np.arange(n)
    x_signed = np.where(k < n // 2, k, k - n) * h
    body = norm.pdf(x_signed, scale=body_sd)
    body /= body.sum()

    # Compound Poisson in frequency space: exp(lambda * (phi_X - 1)).
    total_hat = np.exp(lam_tail * (np.fft.fft(sev) - 1)) * np.fft.fft(body)
    probs = np.clip(np.fft.ifft(total_hat).real, 0, None)
    return probs / probs.sum()


def var_tvar_from_probs(x, probs, level):
    """VaR and TVaR read off a discrete distribution."""
    cdf = np.cumsum(probs)
    i = np.searchsorted(cdf, level)
    tail = slice(i, None)
    return x[i], np.sum(x[tail] * probs[tail]) / probs[tail].sum()


def main() -> None:
    """Compute the FFT answer at two grid sizes and compare with the sim."""
    p = pd.read_parquet(PARAMS_PATH).iloc[0]
    u, p_u, xi, sigma, cap = p["u"], p["p_u"], p["xi"], p["sigma"], p["cap"]

    x_amt = onlevel_amounts()
    body_claims = x_amt[x_amt <= u]
    body_m, body_v = body_claims.mean(), body_claims.var()

    lam, _ = portfolio_lambda()
    lam_body, lam_tail = lam * (1 - p_u), lam * p_u
    body_mean = lam_body * body_m
    body_sd = np.sqrt(lam_body * (body_v + body_m**2))
    exact_mean = body_mean + lam_tail * capped_gpd_mean(u, xi, sigma, cap)

    sim = np.concatenate([np.load(f) for f in SIM_FILES])
    sim_var = np.quantile(sim, LEVEL)
    sim_tvar = sim[sim >= sim_var].mean()

    rows = []
    for h, n in GRIDS:
        probs = fft_distribution(h, n, lam_tail, u, xi, sigma, cap, body_sd)
        x = body_mean + np.arange(n) * h
        # Values in the top half of the grid are wrapped negatives of
        # the centred Normal and carry no real probability; drop them.
        keep = np.arange(n) < n // 2
        x, pr = x[keep], probs[keep] / probs[keep].sum()
        var, tvar = var_tvar_from_probs(x, pr, LEVEL)
        rows.append({"method": f"FFT, step {h:,} EUR",
                     "mean": (x * pr).sum(), "var": var, "tvar": tvar})
    rows.append({"method": f"simulation, {len(sim):,} years",
                 "mean": sim.mean(), "var": sim_var, "tvar": sim_tvar})

    out = pd.DataFrame(rows).set_index("method")
    out["capital"] = out["var"] - out["mean"]
    print((out / 1e6).round(1).to_string())
    print(f"\nexact mean (formula)        {exact_mean / 1e6:.1f}M EUR")

    fft = out.iloc[-2]
    for col in ["var", "tvar", "capital"]:
        gap = (out.iloc[-1][col] / fft[col] - 1) * 100
        print(f"sim vs FFT, {col:<8}       {gap:+.2f}%")


if __name__ == "__main__":
    main()