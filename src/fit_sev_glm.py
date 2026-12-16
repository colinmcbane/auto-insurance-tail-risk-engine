"""
Fit the claim severity GLM: Gamma with a log link, one row per claim,
on policies whose claim counts and amounts reconcile.

Very large claims are held out of this fit. They get their own tail
model in Phase 3, and a few huge claims would otherwise swing the
Gamma coefficients for everyone.

Run from the repo root after fit_freq_glm.py:
    python src/fit_sev_glm.py
"""

import duckdb
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from sklearn.metrics import mean_gamma_deviance

from fit_freq_glm import DB_PATH, MODEL_DIR, add_bands

# Large-claim threshold as a percentile of TRAIN claims only, so the test
# set has no say in it. Phase 3 revisits this with a mean-excess plot.
LARGE_CLAIM_PCTL = 0.99

# Severity has much weaker signal than frequency, so it gets fewer
# factors. Region and density are left out to avoid fitting noise.
FORMULA = (
    "claim_amount ~ C(age_band) + C(bm_band) + C(vehage_band)"
    " + C(veh_power) + C(area) + C(veh_gas) + C(veh_brand)"
)


def load_claims() -> pd.DataFrame:
    """One row per costed claim, joined to its policy's rating factors.

    Only sev_usable policies are kept, where ClaimNb matches the number
    of claim amounts. Zero amounts are dropped because the Gamma
    distribution only covers strictly positive values.
    """
    with duckdb.connect(str(DB_PATH), read_only=True) as con:
        return con.execute(
            """
            SELECT m.split, s.ClaimAmount AS claim_amount,
                   m.driv_age, m.bonus_malus, m.veh_age, m.veh_power,
                   m.area, m.veh_brand, m.veh_gas
            FROM raw_sev s
            JOIN model_frame m USING (IDpol)
            WHERE m.sev_usable AND s.ClaimAmount > 0
            """
        ).df()


def evaluate(model, df: pd.DataFrame, flat_mean: float, name: str) -> None:
    """Compare the GLM to a flat average claim size.

    flat_mean always comes from TRAIN, so the test comparison never
    uses test outcomes. With a log link (not Gamma's canonical inverse
    link), predicted and actual means won't match exactly, even on train.
    """
    pred = model.predict(df)
    flat = np.full(len(df), flat_mean)
    dev_glm = mean_gamma_deviance(df["claim_amount"], pred)
    dev_flat = mean_gamma_deviance(df["claim_amount"], flat)

    print(f"{name}  ({len(df):,} claims)")
    print(f"  actual mean claim        {df['claim_amount'].mean():>12,.0f}")
    print(f"  predicted mean claim     {pred.mean():>12,.0f}")
    print(f"  deviance explained       {1 - dev_glm / dev_flat:>12.2%}")


def main() -> None:
    """Split off large claims, fit on the rest, and report on both splits."""
    df = add_bands(load_claims())
    train = df[df["split"] == "train"]
    test = df[df["split"] == "test"]

    threshold = train["claim_amount"].quantile(LARGE_CLAIM_PCTL)
    large = train["claim_amount"] > threshold
    large_share = (
        train.loc[large, "claim_amount"].sum() / train["claim_amount"].sum()
    )
    print(f"large-claim threshold      {threshold:>12,.0f} EUR")
    print(f"large claims in train      {large.sum():>12,}"
          f"  ({large_share:.1%} of train cost)")

    attritional = train[~large]
    model = smf.glm(
        FORMULA,
        data=attritional,
        family=sm.families.Gamma(link=sm.families.links.Log()),
    ).fit()

    train_mean = attritional["claim_amount"].mean()
    evaluate(model, attritional, train_mean, "TRAIN (attritional)")
    evaluate(model, test[test["claim_amount"] <= threshold], train_mean,
             "TEST (attritional)")

    # Saved under data/, so it never goes to GitHub.
    model.save(str(MODEL_DIR / "sev_glm.pkl"), remove_data=True)


if __name__ == "__main__":
    main()