"""
Diagnostic only: how much does the tail shape xi depend on the very
largest claims and on the threshold choice?

Leaving out the top claims is a sensitivity, never a capital choice:
real large losses stay in every capital run. The threshold u is held
at the full-data p99 when claims are dropped, so only the data changes.

Run from the repo root after fit_tail_gpd.py:
    python src/check_tail_sensitivity.py
"""

import numpy as np
import pandas as pd

from fit_tail_gpd import SEED, bootstrap_xi, fit_gpd, onlevel_amounts


def fit_row(label: str, x: np.ndarray, u: float, rng) -> dict:
    """Fit GPD above u and return shape, interval and modified scale.

    The modified scale sigma - xi * u should stay roughly constant
    across thresholds if they all sit on the same GPD.
    """
    excess = x[x > u] - u
    xi, sigma = fit_gpd(excess)
    lo, hi = bootstrap_xi(excess, rng)
    return {"case": label, "threshold_u": u, "n_exceed": len(excess),
            "xi": xi, "xi_lo": lo, "xi_hi": hi, "sigma": sigma,
            "sigma_star": sigma - xi * u}


def main() -> None:
    """Compare xi for the base fit, dropped top claims and p99.5."""
    rng = np.random.default_rng(SEED)
    x = onlevel_amounts()
    u99 = float(np.quantile(x, 0.99))
    u995 = float(np.quantile(x, 0.995))

    rows = [
        fit_row("p99, all claims", x, u99, rng),
        fit_row("p99, without top 1", x[:-1], u99, rng),
        fit_row("p99, without top 2", x[:-2], u99, rng),
        fit_row("p99.5, all claims", x, u995, rng),
    ]
    table = pd.DataFrame(rows).set_index("case")

    print(f"top 3 claims (Dec 2025 EUR)  "
          f"{', '.join(f'{v:,.0f}' for v in x[-3:][::-1])}")
    print(f"tail share p_u at p99        {(x > u99).mean():.5f}\n")
    print(table.round({"threshold_u": 0, "xi": 3, "xi_lo": 3, "xi_hi": 3,
                       "sigma": 0, "sigma_star": 0}).to_string())


if __name__ == "__main__":
    main()