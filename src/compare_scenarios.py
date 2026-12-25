"""
Compare every scenario against the base case and chart which
assumptions move capital the most.

All 1M-year scenarios use seed 2027, like base_s2027, so each
difference comes from the changed assumption rather than random noise.
The uncapped case is shown separately as 10 batches. With no cap,
VaR is about three times the capped VaR but fairly stable between
batches, while TVaR keeps jumping between batches because the tail
has infinite variance.

Run from the repo root after copying the server results to the Mac:
    python src/compare_scenarios.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

IN_DIR = Path("data/processed")
LEVEL = 0.995
BASE = "base_s2027"
# Tag -> readable label, grouped by the assumption being tested.
SCENARIOS = {
    "cap_1m": "Cap EUR 1M",
    "cap_5m": "Cap EUR 5M",
    "cap_10m": "Cap EUR 10M",
    "cap_50m": "Cap EUR 50M",
    "xi_low": "Tail shape xi 0.69",
    "xi_high": "Tail shape xi 0.95",
    "infl_arima": "Inflation +2.5% (ARIMA)",
    "infl_p95": "Inflation +6.8% (p95)",
    "infl_p99": "Inflation +8.7% (p99)",
    "paid_only": "Paid-only claims (lower bound)",
}
UNCAPPED = [f"uncapped_b{i:02d}" for i in range(1, 11)]
OUT_PATH = IN_DIR / "scenario_summary.parquet"
FIG_PATH = Path("outputs/figures/scenario_capital.png")


def metrics(tag: str) -> dict:
    """Mean, VaR, TVaR and capital for one saved run, in M EUR."""
    x = np.load(IN_DIR / f"sim_losses_{tag}.npy")
    var = np.quantile(x, LEVEL)
    tvar = x[x >= var].mean()
    return {"mean": x.mean() / 1e6, "var": var / 1e6,
            "tvar": tvar / 1e6, "capital": (var - x.mean()) / 1e6}


def main() -> None:
    """Build the comparison table, the uncapped spread and the chart."""
    base = metrics(BASE)
    rows = {"Base (cap 20M, xi 0.82)": base}
    rows.update({label: metrics(tag) for tag, label in SCENARIOS.items()})
    table = pd.DataFrame(rows).T
    table["capital_vs_base_%"] = (table["capital"] / base["capital"] - 1) * 100
    print("scenarios vs base, 1M years each, seed 2027 (M EUR)")
    print(table.round(1).to_string())
    table.to_parquet(OUT_PATH)

    unc = pd.DataFrame({t: metrics(t) for t in UNCAPPED}).T
    print("\nuncapped, 10 batches of 100k years (M EUR)")
    print(unc[["mean", "var", "tvar"]].describe()
          .loc[["min", "max", "std"]].round(1).to_string())

    # Horizontal bars of the capital change, largest effect at the top.
    d = table["capital_vs_base_%"].drop(table.index[0]).sort_values(key=abs)
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.barh(d.index, d.values,
                   color=np.where(d.values > 0, "#c0392b", "#2c7fb8"))
    # Percent change at the outer end of each bar, from the plotted values.
    ax.bar_label(bars, labels=[f"{v:+.0f}%" for v in d.values], padding=3)
    lo, hi = ax.get_xlim()
    pad = 0.12 * (hi - lo)
    ax.set_xlim(lo - pad, hi + pad)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Change in 1-in-200 capital vs base (%)")
    ax.set_title(f"What drives capital (base EUR {base['capital']:.1f}M)")
    fig.tight_layout()
    FIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_PATH, dpi=150)
    print(f"\nsaved {FIG_PATH}")


if __name__ == "__main__":
    main()