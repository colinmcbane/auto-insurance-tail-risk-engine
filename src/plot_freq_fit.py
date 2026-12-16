"""
Fit-check charts for the frequency GLM, drawn on the test split only:
actual vs expected by rating factor, and a decile lift chart.

Run from the repo root after fit_freq_glm.py:
    python src/plot_freq_fit.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.iolib.smpickle import load_pickle

# Reuse the exact same loading and banding as the fit, so the charts
# can never drift from what the model was trained on.
from fit_freq_glm import MODEL_DIR, REPO_ROOT, add_bands, load_frame

FIG_DIR = REPO_ROOT / "outputs" / "figures"
FACTORS = ["age_band", "bm_band", "vehage_band", "area"]


def actual_vs_expected(test: pd.DataFrame, factor: str, ax) -> None:
    """Plot actual and predicted claims per year for each level of a factor.

    Rates are summed claims over summed exposure, so a level with lots of
    part-year policies isn't distorted. Lines that track mean no bias.
    """
    g = test.groupby(factor, observed=True).agg(
        claims=("claim_nb", "sum"),
        pred=("pred", "sum"),
        exposure=("exposure", "sum"),
    )
    # Bands are stored as text like "[3, 6)", so sort them by their
    # lower edge instead of alphabetically. Area letters sort fine as-is.
    if g.index.str.startswith("[").all():
        g = g.loc[sorted(g.index, key=lambda s: float(s[1:].split(",")[0]))]
    ax.plot(g.index, g["claims"] / g["exposure"], "o-", label="actual")
    ax.plot(g.index, g["pred"] / g["exposure"], "s--", label="GLM")
    ax.set_title(factor)
    ax.set_ylabel("claims per year")
    ax.tick_params(axis="x", rotation=45)
    ax.legend()


def lift_chart(test: pd.DataFrame, ax) -> None:
    """Sort policies into 10 groups by predicted rate and compare.

    A steadily rising line shows the model separates low from high risk.
    """
    rate = test["pred"] / test["exposure"]
    test = test.assign(decile=pd.qcut(rate, 10, labels=range(1, 11)))
    g = test.groupby("decile", observed=True).agg(
        claims=("claim_nb", "sum"),
        pred=("pred", "sum"),
        exposure=("exposure", "sum"),
    )
    ax.plot(g.index, g["claims"] / g["exposure"], "o-", label="actual")
    ax.plot(g.index, g["pred"] / g["exposure"], "s--", label="GLM")
    ax.set_title("lift by predicted-risk decile")
    ax.set_xlabel("decile (1 = lowest predicted risk)")
    ax.set_ylabel("claims per year")
    ax.legend()


def main() -> None:
    """Score the test set with the saved model and save both figures."""
    model = load_pickle(str(MODEL_DIR / "freq_glm.pkl"))
    df = add_bands(load_frame())
    test = df[df["split"] == "test"].copy()
    test["pred"] = model.predict(test, offset=np.log(test["exposure"]))

    FIG_DIR.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for factor, ax in zip(FACTORS, axes.flat):
        actual_vs_expected(test, factor, ax)
    fig.suptitle("Frequency GLM: actual vs expected on test")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "freq_actual_vs_expected.png", dpi=150)

    fig, ax = plt.subplots(figsize=(7, 5))
    lift_chart(test, ax)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "freq_lift.png", dpi=150)


if __name__ == "__main__":
    main() 