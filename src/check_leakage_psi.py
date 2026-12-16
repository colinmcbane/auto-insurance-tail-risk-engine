"""
Validation checks for the frequency challenger:
  1. Leakage: no shared policies or risk groups across the split, and a
     shuffled-label refit that should learn nothing.
  2. Stability: Population Stability Index (PSI) of the model score and
     key factors, train vs test.

Run from the repo root after fit_freq_gbm.py:
    python src/check_leakage_psi.py
"""

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import mean_poisson_deviance

from fit_freq_glm import DB_PATH, MODEL_DIR
from fit_freq_gbm import (FEATURES, PARAMS, load_frame, predict_counts,
                          to_dataset)


def overlap_checks() -> None:
    """Count policies and risk groups that appear in both splits.

    Both must be zero, or the test set has seen training risks.
    """
    with duckdb.connect(str(DB_PATH), read_only=True) as con:
        ids, groups = con.execute(
            """
            SELECT
                (SELECT COUNT(*) FROM (
                    SELECT IDpol FROM model_frame
                    GROUP BY IDpol HAVING COUNT(DISTINCT split) > 1)),
                (SELECT COUNT(*) FROM (
                    SELECT risk_group FROM model_frame
                    GROUP BY risk_group HAVING COUNT(DISTINCT split) > 1))
            """
        ).fetchone()
    print(f"policies in both splits       {ids:>10,}")
    print(f"risk groups in both splits    {groups:>10,}")


def shuffled_label_check(train: pd.DataFrame, test: pd.DataFrame,
                         n_trees: int) -> None:
    """Refit LightGBM on train with claim counts randomly shuffled.

    Shuffling breaks any real link between factors and claims. If the
    pipeline is clean, this model should explain about 0% (or less) on
    test. A clearly positive score would mean information is leaking in
    some other way, such as through exposure or row order.
    """
    rng = np.random.default_rng(42)
    # Shuffle claims and exposure as a pair, so neither can carry any
    # link back to the rating factors.
    shuffled = train.copy()
    order = rng.permutation(len(shuffled))
    shuffled["claim_nb"] = shuffled["claim_nb"].to_numpy()[order]
    shuffled["exposure"] = shuffled["exposure"].to_numpy()[order]
    booster = lgb.train(PARAMS, to_dataset(shuffled), num_boost_round=n_trees)

    flat = train["claim_nb"].sum() / train["exposure"].sum() * test["exposure"]
    dev_flat = mean_poisson_deviance(test["claim_nb"], flat)
    dev = mean_poisson_deviance(test["claim_nb"],
                                predict_counts(booster, test))
    print(f"shuffled-label deviance expl. {1 - dev / dev_flat:>10.2%}")


def psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index between two samples.

    Bin edges come from the train (expected) sample's deciles. Rule of
    thumb: under 0.10 stable, 0.10 to 0.25 worth watching, over 0.25
    a real shift.
    """
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    # A tiny floor stops an empty bin from producing log(0).
    e, a = np.clip(e, 1e-6, None), np.clip(a, 1e-6, None)
    return float(np.sum((a - e) * np.log(a / e)))


def main() -> None:
    """Run every check and print one line per result."""
    df = load_frame()
    train = df[df["split"] == "train"]
    test = df[df["split"] == "test"]
    booster = lgb.Booster(model_file=str(MODEL_DIR / "freq_gbm.txt"))

    print("LEAKAGE")
    overlap_checks()
    shuffled_label_check(train, test, booster.num_trees())

    print("STABILITY (PSI, train vs test)")
    rate_train = predict_counts(booster, train) / train["exposure"]
    rate_test = predict_counts(booster, test) / test["exposure"]
    print(f"  model score (claims/year)   {psi(rate_train, rate_test):>10.4f}")
    for col in ["driv_age", "bonus_malus", "veh_age", "log_density"]:
        print(f"  {col:<27} {psi(train[col].to_numpy(), test[col].to_numpy()):>10.4f}")


if __name__ == "__main__":
    main()