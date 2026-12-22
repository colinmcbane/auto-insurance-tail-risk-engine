"""
Pool the 10 parameter-risk seeds (10 x 1M years, 10,000 bootstrap
parameter draws in total) into the headline capital figure including
parameter risk, with its seed spread.

Each seed alone gives only 1,000 parameter draws, and the 1-in-200 is
driven by the few heaviest-tailed draws, so single seeds disagree by
several million euros. Pooling 10 seeds samples those draws ten times
more often.

Run from the repo root after the 10 runs:
    python src/pool_param_runs.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

IN_DIR = Path("data/processed")
SEEDS = range(2027, 2118, 10)
LEVEL = 0.995
BASE_VAR = 376.8e6   # pooled base VaR, fitted parameters only
BASE_CAPITAL = 63.3e6


def metrics(x: np.ndarray) -> dict:
    """Mean, VaR, TVaR, capital (M EUR) and share of years above base VaR."""
    var = np.quantile(x, LEVEL)
    return {"mean": x.mean() / 1e6, "var": var / 1e6,
            "tvar": x[x >= var].mean() / 1e6,
            "capital": (var - x.mean()) / 1e6,
            "above_base_var_%": (x > BASE_VAR).mean() * 100}


def main() -> None:
    """Per-seed table, pooled headline and seed standard error."""
    runs = {s: np.load(IN_DIR / f"sim_losses_param_s{s}.npy").astype(float)
            for s in SEEDS}
    per_seed = pd.DataFrame({s: metrics(x) for s, x in runs.items()}).T
    per_seed.index.name = "seed"
    print("per seed (M EUR, 1M years and 1,000 parameter draws each)")
    print(per_seed.round(1).to_string())

    pooled = metrics(np.concatenate(list(runs.values())))
    se = per_seed.std() / np.sqrt(len(SEEDS))
    print("\npooled over 10,000,000 years and 10,000 draws (M EUR)")
    for k in ["mean", "var", "tvar", "capital"]:
        print(f"{k:<10} {pooled[k]:8.1f}  +/- {se[k]:.1f}")
    print(f"\nyears above base VaR   {pooled['above_base_var_%']:.2f}%  "
          f"(1 in {100 / pooled['above_base_var_%']:.0f})")
    print(f"capital vs base        x{pooled['capital'] * 1e6 / BASE_CAPITAL:.2f}")

    pd.DataFrame([pooled]).to_parquet(IN_DIR / "param_pooled_summary.parquet")


if __name__ == "__main__":
    main()