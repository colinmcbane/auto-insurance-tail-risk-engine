"""
Fit the claim frequency GLM: Poisson with a log link and log(exposure)
offset, trained on the frozen train split and checked on test.

Run from the repo root after sql/03_features.sql:
    python src/fit_freq_glm.py
"""

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from sklearn.metrics import mean_poisson_deviance

REPO_ROOT = Path(__file__).resolve().parents[1]
DB_PATH = REPO_ROOT / "data" / "insurance.duckdb"
MODEL_DIR = REPO_ROOT / "data" / "models"


def load_frame() -> pd.DataFrame:
    """Read model_frame from DuckDB with only the columns this model needs."""
    with duckdb.connect(str(DB_PATH), read_only=True) as con:
        return con.execute(
            """
            SELECT split, exposure, claim_nb, driv_age, bonus_malus,
                   veh_age, veh_power, log_density, area, veh_brand,
                   veh_gas, region
            FROM model_frame
            """
        ).df()


def add_bands(df: pd.DataFrame) -> pd.DataFrame:
    """Turn numeric factors into bands so the GLM can fit non-linear shapes.

    A single linear age term forces risk to rise or fall steadily with age.
    Bands let young and old drivers both come out riskier than middle ages.
    Band edges are fixed by hand, so the test set has no say in them.
    """
    df = df.copy()
    df["age_band"] = pd.cut(
        df["driv_age"], [18, 21, 26, 31, 41, 51, 61, 71, 91], right=False
    ).astype(str)
    df["bm_band"] = pd.cut(
        df["bonus_malus"], [50, 60, 70, 80, 90, 100, 151], right=False
    ).astype(str)
    df["vehage_band"] = pd.cut(
        df["veh_age"], [0, 1, 3, 6, 11, 21], right=False
    ).astype(str)
    df["veh_power"] = df["veh_power"].astype(str)
    return df


# Rating factors in the model. log_density stays numeric because its
# effect on frequency is close to linear once logged.
FORMULA = (
    "claim_nb ~ C(age_band) + C(bm_band) + C(vehage_band) + C(veh_power)"
    " + log_density + C(area) + C(veh_brand) + C(veh_gas) + C(region)"
)


def fit(train: pd.DataFrame):
    """Fit the Poisson GLM.

    The log(exposure) offset makes the model predict claims per year:
    a policy insured for half a year is expected to have half the claims.
    """
    return smf.glm(
        FORMULA,
        data=train,
        family=sm.families.Poisson(),
        offset=np.log(train["exposure"]),
    ).fit()


def evaluate(model, df: pd.DataFrame, name: str) -> None:
    """Compare the GLM to a flat-rate model on deviance and total claims.

    The flat-rate model charges everyone the same claims-per-year, so the
    deviance gap shows how much the rating factors actually explain.
    """
    pred = model.predict(df, offset=np.log(df["exposure"]))
    flat_rate = df["claim_nb"].sum() / df["exposure"].sum()
    flat_pred = flat_rate * df["exposure"]

    dev_glm = mean_poisson_deviance(df["claim_nb"], pred)
    dev_flat = mean_poisson_deviance(df["claim_nb"], flat_pred)

    print(f"{name}")
    print(f"  actual claims            {df['claim_nb'].sum():>12,.0f}")
    print(f"  predicted claims         {pred.sum():>12,.0f}")
    print(f"  deviance, flat rate      {dev_flat:>12.5f}")
    print(f"  deviance, GLM            {dev_glm:>12.5f}")
    print(f"  deviance explained       {1 - dev_glm / dev_flat:>12.2%}")


def main() -> None:
    """Fit on train, report on train and test, and save the model."""
    df = add_bands(load_frame())
    train = df[df["split"] == "train"]
    test = df[df["split"] == "test"]

    model = fit(train)
    evaluate(model, train, "TRAIN")
    evaluate(model, test, "TEST")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    # Saved under data/, so the fitted model never goes to GitHub.
    model.save(str(MODEL_DIR / "freq_glm.pkl"), remove_data=True)


if __name__ == "__main__":
    main()