"""
Pool the 10 base-scenario seeds (10 x 1M simulated years, run on the
Linux server) into headline capital metrics, and show how settled they
are.

Two views of simulation noise:
  1. Seed spread: VaR and TVaR from each 1M-year seed separately. The
     standard error of the pooled figure is the seed std / sqrt(10).
  2. Convergence: VaR and TVaR recomputed as years are added. A flat
     line at the right-hand end means more years would not change the
     answer.

Run from the repo root after copying the server results to the Mac:
    python src/pool_base_runs.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

IN_DIR = Path("data/processed")
SEEDS = range(2027, 2037)
LEVEL = 0.995
OUT_PATH = Path("data/processed/base_pooled_summary.parquet")
FIG_PATH = Path("outputs/figures/base_convergence.png")
# Checkpoints for the convergence chart, in simulated years.
CHECKPOINTS = [10_000, 30_000, 100_000, 300_000,
               1_000_000, 3_000_000, 10_000_000]


def var_tvar(x: np.ndarray) -> tuple:
    """Value at Risk and Tail Value at Risk at LEVEL."""
    var = np.quantile(x, LEVEL)
    return var, x[x >= var].mean()


def load_seeds() -> list:
    """Load each seed's annual losses as float64 for exact statistics."""
    return [np.load(IN_DIR / f"sim_losses_base_s{s}.npy").astype(np.float64)
            for s in SEEDS]


def main() -> None:
    """Report per-seed and pooled metrics, plot convergence, save."""
    runs = load_seeds()

    rows = []
    for seed, x in zip(SEEDS, runs):
        var, tvar = var_tvar(x)
        rows.append({"seed": seed, "mean": x.mean(), "var": var,
                     "tvar": tvar, "capital": var - x.mean()})
    per_seed = pd.DataFrame(rows).set_index("seed")

    pooled = np.concatenate(runs)
    p_var, p_tvar = var_tvar(pooled)
    p_mean = pooled.mean()
    # Standard error of the pooled estimate from the spread across seeds.
    se = per_seed.std() / np.sqrt(len(runs))

    print("per seed (M EUR, 1M years each)")
    print((per_seed / 1e6).round(1).to_string())
    print(f"\npooled over {len(pooled):,} years (M EUR)")
    print(f"mean            {p_mean / 1e6:8.1f}  +/- {se['mean'] / 1e6:.1f}")
    print(f"VaR 99.5%       {p_var / 1e6:8.1f}  +/- {se['var'] / 1e6:.1f}")
    print(f"TVaR 99.5%      {p_tvar / 1e6:8.1f}  +/- {se['tvar'] / 1e6:.1f}")
    print(f"capital         {(p_var - p_mean) / 1e6:8.1f}  "
          f"+/- {se['capital'] / 1e6:.1f}")
    print(f"\nVaR noise as % of capital   "
          f"{se['var'] / (p_var - p_mean):.1%}")

    conv = []
    for n in CHECKPOINTS:
        var, tvar = var_tvar(pooled[:n])
        conv.append({"years": n, "var": var, "tvar": tvar})
    conv = pd.DataFrame(conv)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(conv["years"], conv["var"] / 1e6, marker="o", label="VaR 99.5%")
    ax.plot(conv["years"], conv["tvar"] / 1e6, marker="o",
            label="TVaR 99.5%")
    ax.set_xscale("log")
    ax.set(title="Convergence of 1-in-200 metrics with simulated years",
           xlabel="simulated years (log scale)", ylabel="M EUR")
    ax.legend()
    fig.tight_layout()
    FIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_PATH, dpi=150)

    summary = pd.DataFrame([{"years": len(pooled), "mean": p_mean,
                             "var": p_var, "tvar": p_tvar,
                             "capital": p_var - p_mean,
                             "se_var": se["var"], "se_tvar": se["tvar"]}])
    summary.to_parquet(OUT_PATH)


if __name__ == "__main__":
    main()