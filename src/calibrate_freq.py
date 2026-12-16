"""
Check whether LightGBM's top-decile under-prediction is more than noise,
and test a calibration fix fitted on the validation slice only.

Run from the repo root after fit_freq_gbm.py:
    python src/calibrate_freq.py
"""

import lightgbm as lgb
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import mean_poisson_deviance

from fit_freq_glm import MODEL_DIR
from fit_freq_gbm import load_frame, predict_counts


def top_decile_check(df: pd.DataFrame, pred: np.ndarray, name: str) -> None:
    """Actual/predicted ratio in the riskiest tenth, with a 95% interval.

    Claim counts are roughly Poisson, so their standard error is about
    sqrt(claims). If the interval includes 1.00, the gap could be noise.
    """
    rate = pred / df["exposure"].to_numpy()
    top = rate >= np.quantile(rate, 0.9)
    claims = df["claim_nb"].to_numpy()[top].sum()
    expected = pred[top].sum()
    half_width = 1.96 * np.sqrt(claims)
    print(f"{name}")
    print(f"  top decile actual/predicted  {claims / expected:.3f}"
          f"  (95% CI {(claims - half_width) / expected:.3f}"
          f" to {(claims + half_width) / expected:.3f})")


def fit_calibration(valid: pd.DataFrame, pred: np.ndarray):
    """Regress actual claims on log(predicted rate) with a Poisson GLM.

    Exposure enters as an offset, so it stays out of the slope.
    A slope above 1 means the model is too cautious at the extremes.
    Calibrated rate = exp(intercept) * rate ** slope.
    """
    exposure = valid["exposure"].to_numpy()
    X = sm.add_constant(np.log(pred / exposure))
    return sm.GLM(valid["claim_nb"].to_numpy(), X,
                  family=sm.families.Poisson(),
                  offset=np.log(exposure)).fit()


def main() -> None:
    """Measure the gap, fit calibration on validation, re-check on test."""
    df = load_frame()
    train = df[df["split"] == "train"]
    test = df[df["split"] == "test"]
    # Same grouped validation slice used for early stopping in
    # fit_freq_gbm.py, so the test set stays untouched.
    valid = train[train["risk_group"] % 10 == 7]

    gbm = lgb.Booster(model_file=str(MODEL_DIR / "freq_gbm.txt"))
    pred_valid = predict_counts(gbm, valid)
    pred_test = predict_counts(gbm, test)

    top_decile_check(test, pred_test, "LightGBM, TEST, before calibration")

    calib = fit_calibration(valid, pred_valid)
    intercept, slope = calib.params
    low, high = calib.conf_int()[1]
    print(f"calibration slope              {slope:.3f}"
          f"  (95% CI {low:.3f} to {high:.3f})")

    test_exposure = test["exposure"].to_numpy()
    pred_test_cal = (np.exp(intercept) * (pred_test / test_exposure) ** slope
                     * test_exposure)
    top_decile_check(test, pred_test_cal, "LightGBM, TEST, after calibration")

    flat = train["claim_nb"].sum() / train["exposure"].sum() * test["exposure"]
    dev_flat = mean_poisson_deviance(test["claim_nb"], flat)
    for label, p in [("before", pred_test), ("after", pred_test_cal)]:
        dev = mean_poisson_deviance(test["claim_nb"], p)
        print(f"deviance explained, {label:<7}   {1 - dev / dev_flat:.2%}")


if __name__ == "__main__":
    main()