"""
Forecast French vehicle repair-cost inflation for the severity stress
scenario, using a small set of fixed, simple models.

Approach:
  1. Model the log of the index, so changes are percentage growth.
  2. ADF unit-root test (with trend on the level), expecting d = 1.
  3. Compare three fixed candidates instead of searching a grid, so the
     model that is backtested is the model that is used:
       drift        random walk with drift, the naive benchmark
       jan_step     ARIMA(1,1,0) with drift plus a January price step
       seasonal_ar  ARIMA(1,1,0) with drift plus a yearly AR term
  4. Rolling backtest: forecast 36 months from several start points and
     record error (RMSE) and how often actuals land inside the 95% band.
  5. Refit the best candidate on all data; check residuals for leftover
     pattern (Ljung-Box) and fat tails (kurtosis).
  6. Forecast 36 months with a 95% band and save it for Phase 3.

Run from the repo root after download_repair_index.py:
    python src/fit_repair_arima.py
"""

import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import kurtosis
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller

IN_PATH = Path("data/raw/repair_index.parquet")
OUT_PATH = Path("data/processed/repair_inflation_forecast.parquet")
FIG_PATH = Path("outputs/figures/repair_index_forecast.png")
HORIZON = 36
# Start a 36-month backtest every 2 years; overlapping windows are fine
# and give more checks than a single, possibly lucky, window.
ORIGIN_STEP = 24
FIRST_ORIGIN = "2008-12-01"
# Seasonal AR needs a year of history before its residuals mean anything.
BURN_IN = 13

MODELS = {
    "drift":       {"order": (0, 1, 0), "seasonal": (0, 0, 0, 0), "jan": False},
    "jan_step":    {"order": (1, 1, 0), "seasonal": (0, 0, 0, 0), "jan": True},
    "seasonal_ar": {"order": (1, 1, 0), "seasonal": (1, 0, 0, 12), "jan": False},
}


def load_log_index() -> pd.Series:
    """Load the index and return its natural log on a monthly grid.

    Fails loudly on gaps or non-positive values, since either would
    break the log and the ARIMA's equal-spacing assumption.
    """
    s = pd.read_parquet(IN_PATH)["repair_index"].sort_index().asfreq("MS")
    if s.isna().any():
        raise SystemExit(f"{s.isna().sum()} missing months in the index.")
    if (s <= 0).any():
        raise SystemExit("Index has non-positive values; can't take logs.")
    return np.log(s)


def jan_steps(index: pd.DatetimeIndex, start: int = 0) -> np.ndarray:
    """Running count of Januaries, as a regressor on the log level.

    The model works on the level with d = 1, so a running count becomes
    a one-off jump each January after differencing: a price reset that
    stays in place, rather than a blip that reverses in February.
    """
    return (start + np.cumsum(index.month == 1)).astype(float).reshape(-1, 1)


def fit_model(y: pd.Series, spec: dict):
    """Fit one candidate with drift, silencing optimizer chatter."""
    exog = jan_steps(y.index) if spec["jan"] else None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ARIMA(y, exog=exog, order=spec["order"],
                     seasonal_order=spec["seasonal"], trend="t").fit()


def forecast_model(fit, y: pd.Series, spec: dict, steps: int):
    """Forecast `steps` months ahead, extending the January count if used."""
    future = pd.date_range(y.index[-1] + pd.offsets.MonthBegin(),
                           periods=steps, freq="MS")
    exog = None
    if spec["jan"]:
        exog = jan_steps(future, start=int((y.index.month == 1).sum()))
    return fit.get_forecast(steps, exog=exog)


def adf_report(y: pd.Series) -> None:
    """ADF p-values: level with trend, and monthly growth with a constant.

    A high p-value on the level and a low one on growth supports d = 1.
    """
    p_level = adfuller(y, regression="ct", autolag="AIC")[1]
    p_diff = adfuller(y.diff().dropna(), regression="c", autolag="AIC")[1]
    print(f"ADF p-value, log level (trend)   {p_level:.3f}")
    print(f"ADF p-value, monthly growth      {p_diff:.3f}")


def rolling_backtest(y: pd.Series) -> pd.DataFrame:
    """Score every candidate from each start point, using only prior data.

    RMSE is in log points x 100 (about % error). Coverage is the share
    of forecast months whose actual value fell inside the 95% band, and
    the share of start points whose month-36 actual did. A well-sized
    band covers about 95%.
    """
    origins = [d for d in y.index[y.index >= FIRST_ORIGIN][::ORIGIN_STEP]
               if y.index.get_loc(d) + HORIZON < len(y)]
    rows = []
    for name, spec in MODELS.items():
        sq_err, inside, inside_36 = [], [], []
        for origin in origins:
            cut = y.index.get_loc(origin) + 1
            train, test = y.iloc[:cut], y.iloc[cut:cut + HORIZON]
            fc = forecast_model(fit_model(train, spec), train, spec, HORIZON)
            band = fc.conf_int(alpha=0.05).to_numpy()
            actual = test.to_numpy()
            sq_err.extend((fc.predicted_mean.to_numpy() - actual) ** 2)
            hit = (actual >= band[:, 0]) & (actual <= band[:, 1])
            inside.extend(hit)
            inside_36.append(hit[-1])
        rows.append({
            "model": name,
            "rmse_pct": np.sqrt(np.mean(sq_err)) * 100,
            "coverage_all": np.mean(inside),
            "coverage_36m": np.mean(inside_36),
        })
    print(f"backtest start points            {len(origins)} "
          f"({origins[0]:%Y-%m} to {origins[-1]:%Y-%m})")
    return pd.DataFrame(rows).set_index("model")


def residual_checks(fit, spec: dict) -> None:
    """Ljung-Box at lags 12 and 24, and excess kurtosis of residuals.

    Ljung-Box p-values below 0.05 mean pattern is left over. Excess
    kurtosis well above 0 means shocks are fat-tailed, so a normal band
    understates extreme inflation and Phase 3 should bootstrap instead.
    """
    resid = fit.resid.iloc[BURN_IN:]
    n_params = spec["order"][0] + spec["order"][2] + spec["seasonal"][0] + spec["seasonal"][2]
    lb = acorr_ljungbox(resid, lags=[12, 24], model_df=n_params)
    for lag, p in lb["lb_pvalue"].items():
        print(f"Ljung-Box p-value, lag {lag:<2}         {p:.3f}")
    print(f"residual excess kurtosis         {kurtosis(resid):.2f}")


def historical_12m(y: pd.Series) -> None:
    """Print upper quantiles of actual 12-month repair inflation.

    These are the bootstrap alternative to the model band: what the
    worst years in 30 years of history actually looked like.
    """
    change = (np.exp(y.diff(12).dropna()) - 1) * 100
    print(f"historical 12m inflation %, p95  {change.quantile(0.95):.2f}")
    print(f"historical 12m inflation %, p99  {change.quantile(0.99):.2f}")
    print(f"historical 12m inflation %, max  {change.max():.2f}")


def forecast_table(fc, y: pd.Series) -> pd.DataFrame:
    """Cumulative inflation factors with a 95% band.

    A factor of 1.08 at month 36 means repairs cost 8% more than at the
    valuation date (the last actual month). The forecast is normal in
    logs, so the median factor is exp(mu) and the mean is
    exp(mu + var / 2). log_se is saved for drawing random paths later.
    """
    base = y.iloc[-1]
    mu = fc.predicted_mean - base
    var = np.asarray(fc.var_pred_mean)
    band = fc.conf_int(alpha=0.05)
    return pd.DataFrame({
        "factor_median": np.exp(mu),
        "factor_mean": np.exp(mu + 0.5 * var),
        "factor_lo95": np.exp(band.iloc[:, 0] - base),
        "factor_hi95": np.exp(band.iloc[:, 1] - base),
        "log_se": np.sqrt(var),
    }, index=fc.predicted_mean.index)


def plot(y: pd.Series, out: pd.DataFrame, name: str) -> None:
    """Chart the last 10 years with the forecast band, joined at the last month."""
    hist = np.exp(y.iloc[-120:])
    level = hist.iloc[-1]
    cols = ["factor_median", "factor_lo95", "factor_hi95"]
    anchor = pd.DataFrame({c: [1.0] for c in cols}, index=[hist.index[-1]])
    path = pd.concat([anchor, out[cols]]) * level

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(hist.index, hist, color="#1f77b4", label="Actual index")
    ax.plot(path.index, path["factor_median"], color="#ff7f0e",
            linestyle="--", label=f"Forecast, {name} (median)")
    ax.fill_between(path.index, path["factor_lo95"], path["factor_hi95"],
                    color="#ff7f0e", alpha=0.2, label="95% band")
    ax.set_title("France vehicle repair price index (2015 = 100)")
    ax.set_ylabel("Index")
    ax.legend(loc="upper left")
    fig.tight_layout()
    FIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_PATH, dpi=150)
    plt.close(fig)


def main() -> None:
    """Test, backtest, pick, check, forecast, and save."""
    y = load_log_index()
    print(f"data                             {y.index[0]:%Y-%m} to {y.index[-1]:%Y-%m}")
    adf_report(y)

    scores = rolling_backtest(y)
    print(scores.round(3).to_string())
    # Lowest error wins; coverage is reported so a too-narrow band is visible.
    best = scores["rmse_pct"].idxmin()
    spec = MODELS[best]
    print(f"chosen model                     {best}")

    fit = fit_model(y, spec)
    residual_checks(fit, spec)
    historical_12m(y)

    out = forecast_table(forecast_model(fit, y, spec, HORIZON), y)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(OUT_PATH)
    plot(y, out, best)

    for months in (12, 24, 36):
        row = out.iloc[months - 1]
        print(f"{months}m factor  mean {row.factor_mean:.3f}"
              f"  95% {row.factor_lo95:.3f} to {row.factor_hi95:.3f}")


if __name__ == "__main__":
    main()