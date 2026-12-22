"""
Capital allocation: which claims and which regions use up the capital?

1. By claim size. Each size band gets its average cost in the worst
   0.5% of years minus its average cost in a normal year (the Euler, or
   TVaR contribution, method). The shares are then applied to capital
   (VaR 99.5% minus the mean), so the pieces add up exactly.
2. By region. The model uses one claim-size distribution for all of
   France, because 212 large claims are too few to fit one per region.
   Under that assumption, a region's fair share of capital is exactly
   its share of expected claims, so no simulation is needed for it.
   The simulation shows what each region would need on its own, which
   measures the benefit of pooling them.

Run from the repo root:
    python src/capital_allocation.py
"""

import argparse
from pathlib import Path

import duckdb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import genpareto

from simulate_losses import (DB_PATH, PARAMS_PATH, onlevel_amounts,
                             portfolio_lambda, var_tvar)

LEVEL = 0.995
CHUNK = 1_000
EDGES = [1e6, 5e6]  # split points between the large-claim bands
BANDS = ["under 34k", "34k to 1M", "1M to 5M", "5M to 20M"]
OUT_DIR = Path("data/processed")
FIG_PATH = Path("outputs/figures/capital_allocation.png")


def region_table(lam: float) -> pd.DataFrame:
    """Expected yearly claims by region, scaled to the portfolio total."""
    with duckdb.connect(str(DB_PATH), read_only=True) as con:
        df = con.execute("""
            SELECT region,
                   COUNT(*) AS policies,
                   SUM(claim_nb) FILTER (WHERE split = 'train')
                     / SUM(exposure) FILTER (WHERE split = 'train') AS freq
            FROM model_frame
            GROUP BY region
        """).df()
    claims = df.freq * df.policies
    # Regions differ in average exposure, so their sum is slightly off
    # the portfolio total. Scaling keeps the base model unchanged.
    df["claims"] = claims * lam / claims.sum()
    return df.sort_values("claims", ascending=False, ignore_index=True)


def simulate(years: int, seed: int, lam: float, p: pd.Series,
             body: np.ndarray, excess: np.ndarray, param_risk: bool,
             region_share: np.ndarray = None) -> tuple:
    """Return yearly losses split by size band and, if asked, by region."""
    rng = np.random.default_rng(seed)
    boot = np.random.default_rng(seed + 1)
    # A separate generator for regions keeps the losses identical
    # whether or not the regional split is requested.
    place = np.random.default_rng(seed + 2)
    u, cap, xi, sigma = p["u"], p["cap"], p["xi"], p["sigma"]
    p_b = p["p_u"]
    n_claims = len(body) + len(excess)
    m1, m2 = body.mean(), np.mean(body ** 2)
    n_reg = 0 if region_share is None else len(region_share)

    by_band = np.empty((years, len(BANDS)))
    by_region = np.empty((years, n_reg), dtype=np.float32)
    for start in range(0, years, CHUNK):
        n = min(CHUNK, years - start)
        block = slice(start, start + n)
        if param_risk:
            n_exc = boot.binomial(n_claims, p["p_u"])
            sample = boot.choice(excess, size=n_exc, replace=True)
            xi, _, sigma = genpareto.fit(sample, floc=0)
            p_b = n_exc / n_claims

        lam_small = lam * (1 - p_b)
        counts = rng.poisson(lam * p_b, n)
        year = np.repeat(np.arange(n), counts)
        claims = u + sigma / xi * (rng.random(counts.sum()) ** -xi - 1)
        claims = np.minimum(claims, cap)

        band = np.searchsorted(EDGES, claims)
        k = len(EDGES) + 1
        by_band[block, 1:] = np.bincount(
            year * k + band, claims, minlength=n * k).reshape(n, k)

        if n_reg:
            # Small claims per region are close to normal, and large
            # claims land in a region in proportion to expected claims.
            lam_r = lam_small * region_share
            small = place.normal(lam_r * m1, np.sqrt(lam_r * m2), (n, n_reg))
            reg = place.choice(n_reg, size=len(claims), p=region_share)
            large = np.bincount(year * n_reg + reg, claims,
                                minlength=n * n_reg).reshape(n, n_reg)
            by_region[block] = small + large
            by_band[block, 0] = small.sum(axis=1)
        else:
            by_band[block, 0] = rng.normal(lam_small * m1,
                                           np.sqrt(lam_small * m2), n)
    return by_band, by_region


def capital(losses: np.ndarray) -> float:
    """Capital = VaR 99.5% minus the mean, as in the base run."""
    losses = losses.astype(float)
    return var_tvar(losses, LEVEL)[0] - losses.mean()


def allocate_bands(by_band: np.ndarray) -> pd.DataFrame:
    """Split capital across size bands by their cost in the worst years."""
    total = by_band.sum(axis=1)
    worst = total >= np.quantile(total, LEVEL)
    mean = by_band.mean(axis=0)
    extra = by_band[worst].mean(axis=0) - mean
    share = extra / extra.sum()
    return pd.DataFrame({
        "band": BANDS, "avg_cost": mean / 1e6,
        "cost_%": 100 * mean / mean.sum(),
        "capital": share * capital(total) / 1e6, "capital_%": 100 * share})


def main() -> None:
    """Print both allocations and save the chart."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=int, default=1_000_000)
    ap.add_argument("--seed", type=int, default=2027)
    args = ap.parse_args()

    p = pd.read_parquet(PARAMS_PATH).iloc[0]
    x = np.asarray(onlevel_amounts(), dtype=float)
    body, excess = x[x <= p["u"]], x[x > p["u"]] - p["u"]
    lam, _ = portfolio_lambda()
    regions = region_table(lam)
    share = (regions.claims / regions.claims.sum()).to_numpy()

    by_band, by_region = simulate(args.years, args.seed, lam, p, body,
                                  excess, False, share)
    base = allocate_bands(by_band)
    total_cap = capital(by_band.sum(axis=1)) / 1e6
    param = allocate_bands(simulate(args.years, args.seed, lam, p, body,
                                    excess, True)[0])

    for name, t in [("base", base), ("parameter risk", param)]:
        print(f"\nby claim size, {name} (M EUR): "
              f"capital {t.capital.sum():.1f}")
        print(t.round(1).to_string(index=False))

    regions["allocated"] = share * total_cap
    regions["standalone"] = [capital(by_region[:, i]) / 1e6
                             for i in range(len(regions))]
    regions["eur_per_policy"] = 1e6 * regions.allocated / regions.policies
    regions["claims"] = regions.claims.round(0)
    print(f"\nby region, base (M EUR): capital {total_cap:.1f}")
    print(regions.round({"freq": 3, "allocated": 1, "standalone": 1,
                         "eur_per_policy": 0}).to_string(index=False))
    alone = regions.standalone.sum()
    print(f"\nsum of standalone capital   {alone:.1f}")
    print(f"capital when pooled         {total_cap:.1f}")
    print(f"saved by pooling regions    {100 * (1 - total_cap / alone):.0f}%")

    base.to_parquet(OUT_DIR / "allocation_bands.parquet")
    regions.to_parquet(OUT_DIR / "allocation_regions.parquet")

    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 5.5))
    base.plot.bar(x="band", y=["cost_%", "capital_%"], ax=left, rot=0)
    left.set(xlabel="Claim size (EUR)", ylabel="Share (%)",
             title="Share of average cost and of capital")
    left.legend(["average cost", "capital"])
    top = regions.head(10).iloc[::-1]
    top.plot.barh(x="region", y=["allocated", "standalone"], ax=right)
    right.set(xlabel="Capital (M EUR)", ylabel="",
              title="Ten largest regions: pooled share and standalone")
    fig.tight_layout()
    FIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_PATH, dpi=150)
    print(f"\nsaved {FIG_PATH}")


if __name__ == "__main__":
    main()