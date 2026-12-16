"""
Challenger frequency model: LightGBM with a Poisson objective and a
log(exposure) offset, compared head-to-head with the frequency GLM on
the frozen test split.

Run from the repo root after fit_freq_glm.py:
    python src/fit_freq_gbm.py
"""

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import mean_poisson_deviance
from statsmodels.iolib.smpickle import load_pickle

from fit_freq_glm import DB_PATH, MODEL_DIR, add_bands

NUM = ["driv_age", "bonus_malus", "veh_age", "veh_power", "log_density"]
CAT = ["area", "veh_brand", "veh_gas", "region"]
FEATURES = NUM + CAT

# Bonus-malus is forced to only push risk up, never down. A worse claims
# history must never lower the price, which a regulator would expect and
# a tree left alone can violate in thin data. Order matches FEATURES.
MONOTONE = [0, 1, 0, 0, 0, 0, 0, 0, 0]

PARAMS = {
    "objective": "poisson",
    "learning_rate": 0.05,
    "num_leaves": 31,
    # Large leaves keep each split backed by enough claims to be stable.
    "min_data_in_leaf": 1000,
    "feature_fraction": 0.9,
    "monotone_constraints": MONOTONE,
    "verbose": -1,
    "seed": 42,
}


def load_frame() -> pd.DataFrame:
    """Read model_frame with raw (unbanded) factors; trees find their own cuts."""
    with duckdb.connect(str(DB_PATH), read_only=True) as con:
        df = con.execute(
            f"""
            SELECT split, risk_group, exposure, claim_nb, {", ".join(FEATURES)}
            FROM model_frame
            """
        ).df()
    # Set categories on the full table so train and test share one coding.
    for col in CAT:
        df[col] = df[col].astype("category")
    return df


def to_dataset(df: pd.DataFrame, reference=None) -> lgb.Dataset:
    """Build a LightGBM dataset with log(exposure) as the starting score.

    init_score plays the role of the GLM offset: the trees only learn the
    claims-per-year rate, not how long each policy was insured.
    """
    return lgb.Dataset(
        df[FEATURES],
        label=df["claim_nb"],
        init_score=np.log(df["exposure"]),
        categorical_feature=CAT,
        reference=reference,
    )


def predict_counts(booster: lgb.Booster, df: pd.DataFrame) -> np.ndarray:
    """Expected claim counts: model rate times exposure.

    raw_score leaves out init_score, so the exposure offset is added back.
    """
    raw = booster.predict(df[FEATURES], raw_score=True)
    return np.exp(raw + np.log(df["exposure"].to_numpy()))


def report(name: str, df: pd.DataFrame, pred: np.ndarray,
           flat_rate: float) -> None:
    """Deviance explained versus the train flat rate, plus total claims."""
    dev = mean_poisson_deviance(df["claim_nb"], pred)
    dev_flat = mean_poisson_deviance(df["claim_nb"], flat_rate * df["exposure"])
    print(f"{name}")
    print(f"  predicted claims         {pred.sum():>12,.0f}")
    print(f"  deviance explained       {1 - dev / dev_flat:>12.2%}")


def main() -> None:
    """Tune the number of trees on a held-out slice of train, then test."""
    df = load_frame()
    train = df[df["split"] == "train"]
    test = df[df["split"] == "test"]

    # Early stopping needs data the trees don't train on, and the test set
    # must stay untouched. Train groups end in digits 0-7, so digit 7 gives
    # a grouped validation slice of about 12.5% of train.
    is_valid = train["risk_group"] % 10 == 7
    fit_part, valid_part = train[~is_valid], train[is_valid]

    dtrain = to_dataset(fit_part)
    dvalid = to_dataset(valid_part, reference=dtrain)
    booster = lgb.train(
        PARAMS,
        dtrain,
        num_boost_round=2000,
        valid_sets=[dvalid],
        callbacks=[lgb.early_stopping(100), lgb.log_evaluation(0)],
    )
    print(f"trees used                 {booster.best_iteration:>12,}")

    flat_rate = train["claim_nb"].sum() / train["exposure"].sum()
    print(f"actual test claims         {test['claim_nb'].sum():>12,.0f}")

    # GLM on the same test rows, as the champion to beat.
    glm = load_pickle(str(MODEL_DIR / "freq_glm.pkl"))
    glm_test = add_bands(test.astype({c: str for c in CAT}))
    glm_pred = glm.predict(glm_test, offset=np.log(glm_test["exposure"]))
    report("GLM (champion), TEST", test, glm_pred.to_numpy(), flat_rate)
    report("LightGBM (challenger), TEST", test,
           predict_counts(booster, test), flat_rate)

    # Saved under data/, so it never goes to GitHub.
    booster.save_model(str(MODEL_DIR / "freq_gbm.txt"),
                       num_iteration=booster.best_iteration)


if __name__ == "__main__":
    main()