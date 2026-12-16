"""
Champion vs challenger charts on the test split: decile lift for each
model, and actual vs expected by area, where the GLM under-predicted.

Run from the repo root after fit_freq_gbm.py:
    python src/plot_freq_compare.py
"""

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.iolib.smpickle import load_pickle

from fit_freq_glm import MODEL_DIR, REPO_ROOT, add_bands
from fit_freq_gbm import CAT, load_frame, predict_counts

FIG_DIR = REPO_ROOT / "outputs" / "figures"


def score_test() -> pd.DataFrame:
    """Return the test split with expected claim counts from both models."""
    df = load_frame()
    test = df[df["split"] == "test"].copy()

    glm = load_pickle(str(MODEL_DIR / "freq_glm.pkl"))
    glm_in = add_bands(test.astype({c: str for c in CAT}))
    test["pred_glm"] = glm.predict(
        glm_in, offset=np.log(glm_in["exposure"])
    ).to_numpy()

    gbm = lgb.Booster(model_file=str(MODEL_DIR / "freq_gbm.txt"))
    test["pred_gbm"] = predict_counts(gbm, test)
    return test


def decile_table(test: pd.DataFrame, pred_col: str) -> pd.DataFrame:
    """Group policies into 10 bands by one model's predicted rate.

    Each model is ranked by its own predictions, so each lift line shows
    how well that model sorts safe drivers from risky ones.
    """
    rate = test[pred_col] / test["exposure"]
    deciles = pd.qcut(rate, 10, labels=range(1, 11))
    g = test.groupby(deciles, observed=True).agg(
        claims=("claim_nb", "sum"),
        pred=(pred_col, "sum"),
        exposure=("exposure", "sum"),
    )
    g["actual_rate"] = g["claims"] / g["exposure"]
    g["pred_rate"] = g["pred"] / g["exposure"]
    return g


def main() -> None:
    """Draw both charts and print the top-decile check."""
    test = score_test()
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, col, name in zip(axes, ["pred_glm", "pred_gbm"],
                             ["GLM (champion)", "LightGBM (challenger)"]):
        g = decile_table(test, col)
        ax.plot(g.index, g["actual_rate"], "o-", label="actual")
        ax.plot(g.index, g["pred_rate"], "s--", label="predicted")
        ax.set_title(f"{name}: lift by decile")
        ax.set_xlabel("decile (1 = lowest predicted risk)")
        ax.legend()
        top = g.loc[10]
        print(f"{name:<24} top decile actual {top['actual_rate']:.3f}"
              f"  predicted {top['pred_rate']:.3f}"
              f"  spread top/bottom {top['actual_rate'] / g.loc[1, 'actual_rate']:.1f}x")
    axes[0].set_ylabel("claims per year")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "freq_lift_compare.png", dpi=150)

    by_area = test.groupby("area", observed=True)[
        ["claim_nb", "pred_glm", "pred_gbm", "exposure"]
    ].sum()
    fig, ax = plt.subplots(figsize=(7, 5))
    for col, style, label in [("claim_nb", "o-", "actual"),
                              ("pred_glm", "s--", "GLM"),
                              ("pred_gbm", "^--", "LightGBM")]:
        ax.plot(by_area.index, by_area[col] / by_area["exposure"],
                style, label=label)
    ax.set_title("Actual vs expected by area, test")
    ax.set_ylabel("claims per year")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "freq_area_compare.png", dpi=150)


if __name__ == "__main__":
    main()