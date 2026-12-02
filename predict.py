"""What can macro variables tell us about the expected equity premium today?

Predictive regressions of future excess returns on variables observed today:

    sum_{j=1..k} (r_{t+j} - rf_{t+j}) = a + b * z_t + error_t,   k = 1 or 5 years

Predictors z_t (all observed at the end of year t):
    log_dp  log dividend yield, ln(D/P)          valuation (Shiller)
    cvol    5-year volatility of consumption      macro uncertainty (BEA)
    g       consumption growth this year          business cycle (BEA)
    gs10    10-year Treasury yield                interest-rate level (Shiller)
    term, default   optional, if data/raw/fred_rates.csv exists (GS10, TB3MS, BAA, AAA)

For each regression we report the slope, Newey-West t-statistic (overlapping
horizons), in-sample R^2, and the out-of-sample R^2 of Campbell and Thompson
(2008): forecasts made each year using only data available at the time,
compared with the historical-average forecast. Goyal and Welch (2008) show
that in-sample predictability often fails this test.

The same regressions are run on data simulated from the long-run-risk model
(M5), where the true expected premium is known, to see what the model says
these regressions should find.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from data import build_annual_table, RAW

PREDICTORS = {
    "log_dp": "Dividend yield, ln(D/P)",
    "cvol": "Consumption volatility (5-yr)",
    "g": "Consumption growth",
    "gs10": "10-year Treasury yield",
    "term": "Term spread (10y - 3m)",
    "default": "Default spread (BAA - AAA)",
}


def load_rates(path: Path = RAW / "fred_rates.csv") -> pd.DataFrame | None:
    """Optional FRED file with columns GS10, TB3MS, BAA, AAA (any frequency)."""
    if not path.exists():
        return None
    df = pd.read_csv(path, parse_dates=["observation_date"])
    df["year"] = df["observation_date"].dt.year
    ann = df.groupby("year")[["GS10", "TB3MS", "BAA", "AAA"]].last() / 100   # end-of-year
    ann["term"] = ann["GS10"] - ann["TB3MS"]
    ann["default"] = ann["BAA"] - ann["AAA"]
    return ann[["term", "default"]].reset_index()


def prediction_table(k: int = 1, df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Annual table with the k-year-ahead cumulative log excess return as target."""
    if df is None:
        df = build_annual_table()
    rates = load_rates()
    if rates is not None:
        df = df.merge(rates, on="year", how="left")
    ex = df["excess_log"].to_numpy()
    fut = np.full(len(df), np.nan)
    for t in range(len(df) - k):
        fut[t] = ex[t + 1:t + 1 + k].sum()
    df = df.copy()
    df[f"fut_excess_{k}"] = fut
    return df


def ols_nw(y: np.ndarray, X: np.ndarray, lags: int) -> dict:
    """OLS with Newey-West standard errors. X excludes the constant."""
    X1 = np.column_stack([np.ones(len(y)), X])
    XtX_inv = np.linalg.inv(X1.T @ X1)
    beta = XtX_inv @ X1.T @ y
    e = y - X1 @ beta
    Xe = X1 * e[:, None]
    S = Xe.T @ Xe
    for l in range(1, lags + 1):
        w = 1 - l / (lags + 1)
        G = Xe[l:].T @ Xe[:-l]
        S += w * (G + G.T)
    cov = XtX_inv @ S @ XtX_inv
    se = np.sqrt(np.diag(cov))
    r2 = 1 - e.var() / y.var()
    return {"beta": beta, "se": se, "t": beta / se, "r2": r2, "n": len(y)}


def oos_r2(y: np.ndarray, x: np.ndarray, start: int = 25, k: int = 1) -> float:
    """Campbell-Thompson out-of-sample R^2 with an expanding window.

    The forecast for row t uses only rows whose k-year outcome is known by year t.
    """
    num = den = 0.0
    for t in range(start, len(y)):
        train = slice(0, t - k + 1)
        yt, xt = y[train], x[train]
        if len(yt) < 10:
            continue
        b = np.polyfit(xt, yt, 1)
        num += (y[t] - np.polyval(b, x[t])) ** 2
        den += (y[t] - yt.mean()) ** 2
    return 1 - num / den


def run_regressions(ks=(1, 5), predictors=None) -> pd.DataFrame:
    """One row per (horizon, predictor): slope, NW t-stat, R^2, OOS R^2, today's forecast."""
    rows = []
    for k in ks:
        df = prediction_table(k)
        names = predictors or [p for p in PREDICTORS if p in df.columns]
        for name in names:
            sub = df[["year", name, f"fut_excess_{k}"]].dropna()
            if len(sub) < 20:
                continue
            y, x = sub[f"fut_excess_{k}"].to_numpy(), sub[name].to_numpy()
            fit = ols_nw(y, x[:, None], lags=max(k - 1, 1) + 1)
            latest = df[["year", name]].dropna().iloc[-1]
            forecast = fit["beta"][0] + fit["beta"][1] * latest[name]
            rows.append({
                "horizon": k, "predictor": name, "label": PREDICTORS[name],
                "slope": fit["beta"][1], "t_stat": fit["t"][1], "r2": fit["r2"],
                "oos_r2": oos_r2(y, x, k=k), "n": fit["n"],
                "latest_year": int(latest["year"]), "latest_value": latest[name],
                "forecast_total": forecast, "forecast_annual": forecast / k,
                "hist_mean_annual": y.mean() / k,
            })
    return pd.DataFrame(rows)


def expected_premium_today(k: int = 5) -> dict:
    """Headline: what the dividend yield says about the next k years' premium."""
    df = prediction_table(k)
    sub = df[["year", "log_dp", f"fut_excess_{k}"]].dropna()
    fit = ols_nw(sub[f"fut_excess_{k}"].to_numpy(), sub[["log_dp"]].to_numpy(), lags=k)
    latest = df.iloc[-1]
    fc = fit["beta"][0] + fit["beta"][1] * latest["log_dp"]
    return {
        "year": int(latest["year"]), "pd_ratio": float(latest["pd_ratio"]),
        "slope": float(fit["beta"][1]), "t_stat": float(fit["t"][1]), "r2": float(fit["r2"]),
        "forecast_annual": float(fc / k),
        "hist_mean_annual": float(sub[f"fut_excess_{k}"].mean() / k),
    }


def model_regressions(sol, T: int = 78, n_paths: int = 500, k: int = 1, seed: int = 3) -> pd.DataFrame:
    """Run the dividend-yield regression on many simulated 78-year samples of a model.

    Returns one row per sample: slope, R^2, and the R^2 of the TRUE conditional
    premium (the best any forecaster could do inside the model).
    """
    # Timing in lrr.simulate: index t holds the state at the END of year t (P/D, Rf)
    # and excess_log[t] is the return earned over the NEXT year (t -> t+1).
    # So the k-year-ahead target for a predictor observed at t is excess_log[t : t+k],
    # the same definition as the data (P/D at December t, returns in years t+1..t+k).
    sim = sol.simulate(T + k, n_paths, seed)
    rows = []
    for i in range(n_paths):
        ex = sim["excess_log"][i]
        y = np.array([ex[t:t + k].sum() for t in range(T)])
        x = -np.log(sim["pd"][i][:T])
        b = np.polyfit(x, y, 1)
        r2 = np.corrcoef(x, y)[0, 1] ** 2
        true = sim["exp_premium"][i][:T] * k        # conditional premium, scaled to horizon
        r2_true = np.corrcoef(true, y)[0, 1] ** 2 if true.std() > 0 else 0.0
        rows.append({"slope": b[0], "r2": r2, "r2_true_premium": r2_true})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    pd.set_option("display.width", 160)
    res = run_regressions()
    cols = ["horizon", "predictor", "slope", "t_stat", "r2", "oos_r2", "latest_value",
            "forecast_annual", "hist_mean_annual"]
    with pd.option_context("display.float_format", "{:.4f}".format):
        print(res[cols])
    print(expected_premium_today(5))


def data_in_model(data_slope: float, model: pd.DataFrame) -> dict:
    """Where the data's slope falls in the model's distribution of 78-year samples.
    A percentile below 2.5% or above 97.5% counts as evidence against the model."""
    pctl = float((model["slope"] < data_slope).mean())
    return {"data_slope": data_slope, "model_median": float(model["slope"].median()),
            "model_p05": float(model["slope"].quantile(0.05)),
            "model_p95": float(model["slope"].quantile(0.95)), "percentile": pctl}
