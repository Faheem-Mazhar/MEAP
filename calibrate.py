"""Fit comparison (task #4): what is the best each model can do with PLAUSIBLE parameters?

Two kinds of parameters:
  - set from outside evidence and held fixed (not tuned to asset prices):
      mu, measured sd of consumption growth (BEA data, converted to true sigma),
      lambda = 3 and psi = 1.5 (Bansal-Yaron 2004), p = 3.5% and b = 22% (Barro-Ursua 2008),
      rho = 0.95 and the 1948-2019 autocorrelation of consumption growth (long-run risk)
  - fitted to the two TARGETED moments, the mean risk-free rate and the mean equity
    premium, within caps:  1 <= gamma <= 10  and  0.90 <= beta <= 1.

Everything else (return and risk-free volatility, P/D level and volatility, how
consumption co-moves with returns, predictability) is UNTARGETED: those moments
test the model.

For the i.i.d. models the premium does not depend on beta (beta only scales the SDF),
so gamma is chosen to hit the premium and then beta to hit the risk-free rate. When a
cap binds, the model misses that target; the miss is the result.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
from scipy.optimize import brentq

import iid_models as iid
import lrr
from data import build_annual_table, target_moments
from measurement import measured_growth, model_timing_stats, path_stats

DATA = target_moments(build_annual_table(), timing="next")
TARGET_RF = float(DATA["mean_rf"])
TARGET_PREM = float(DATA["mean_excess"])
GAMMA_CAP, BETA_LO, BETA_CAP = 10.0, 0.90, 1.0

# External (non-asset-price) parameters
LAM, PSI = 3.0, 1.5
BU = dict(p=0.035, b=0.22)
RHO = 0.95

STARTS = {
    "M0": iid.Params(lam=LAM),
    "M1": iid.Params(lam=LAM, psi=PSI),
    "M2": iid.Params(lam=LAM, **BU),
    "M3": iid.Params(lam=LAM, psi=PSI, **BU),
    "M4": lrr.reference_params(psi=None, rho=RHO, lam=LAM),
    "M5": lrr.reference_params(psi=PSI, rho=RHO, lam=LAM),
}
NAMES = {"M0": "CRRA, normal", "M1": "EZ, normal", "M2": "CRRA, disasters",
         "M3": "EZ, disasters", "M4": "CRRA, long-run risk", "M5": "EZ, long-run risk"}



# i.i.d. models: closed form
def _loss(rf: float, prem: float) -> float:
    """Equal-weight squared miss on the two targets (in percentage points)."""
    return (rf - TARGET_RF) ** 2 + (prem - TARGET_PREM) ** 2


def premium_key(P) -> str:
    """Disaster models are compared on disaster-free samples, because the 1948-2025
    data contain no disaster (see experiments.e6_peso)."""
    return "mean_excess_calm" if isinstance(P, iid.Params) and P.p > 0 else "mean_excess"


def _valid_beta_iid(Q: iid.Params, beta: float) -> float:
    """Largest beta <= the proposal at which prices are finite."""
    if iid.solve(replace(Q, beta=beta))["valid"]:
        return beta
    lo, hi = BETA_LO, beta
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if iid.solve(replace(Q, beta=mid))["valid"] else (lo, mid)
    return lo


def _fit_iid(P: iid.Params) -> tuple[iid.Params, dict]:
    key = premium_key(P)
    best = None
    for gamma in np.linspace(1.0, GAMMA_CAP, 181):
        Q = replace(P, gamma=float(gamma))
        beta = float(np.clip(iid.beta_for_rf(TARGET_RF, Q), BETA_LO, BETA_CAP))
        beta = _valid_beta_iid(Q, beta)
        m = iid.solve(replace(Q, beta=beta))
        loss = _loss(m["rf_log"], m[key])
        if best is None or loss < best[0]:
            best = (loss, replace(Q, beta=beta), m)
    return best[1], best[2]



# long-run-risk models: simulated moments with common random numbers
def _lrr_mean_moments(P: lrr.LRRParams) -> dict:
    sol = lrr.solve(P)
    if not sol.valid:
        return {"valid": False}
    return sol.moments(T=200, n_paths=200, seed=0)


def _beta_for_rf_lrr(Q: lrr.LRRParams, beta0: float = 0.98, steps: int = 3) -> tuple[float, dict]:
    """ln Rf moves almost one-for-one with -ln(beta) (exactly so with i.i.d. growth), so a
    few Newton-style steps in ln(beta) hit the target. Capped at beta = 1; if the model
    has no finite wealth at the proposed beta, back off toward the last valid value."""
    beta, m = beta0, _lrr_mean_moments(replace(Q, beta=beta0))
    for _ in range(steps):
        if not m.get("valid") or abs(m["rf_log"] - TARGET_RF) < 5e-4:
            break
        prop = float(np.clip(beta * np.exp(m["rf_log"] - TARGET_RF), BETA_LO, BETA_CAP))
        mp = _lrr_mean_moments(replace(Q, beta=prop))
        tries = 0
        while not mp.get("valid") and tries < 6:          # infinite wealth: step back halfway
            prop = 0.5 * (prop + beta)
            mp = _lrr_mean_moments(replace(Q, beta=prop))
            tries += 1
        if not mp.get("valid") or prop == beta:
            break
        beta, m = prop, mp
    return beta, m


def _fit_lrr(P: lrr.LRRParams) -> tuple[lrr.LRRParams, dict]:
    best = None
    for gamma in np.arange(2.0, GAMMA_CAP + 0.01, 1.0):
        Q = replace(P, gamma=float(gamma))
        beta, m = _beta_for_rf_lrr(Q)
        if not m.get("valid"):
            continue
        loss = _loss(m["rf_log"], m["mean_excess"])
        if best is None or loss < best[0]:
            best = (loss, replace(Q, beta=beta), m)
    return best[1], best[2]



# Untargeted tests: measured consumption timing + predictability
def timing_tests(name: str, P, T: int = 78, n_paths: int = 1000, seed: int = 5) -> dict:
    """Simulate T-year samples, measure consumption like BEA, and compute the timing
    statistics exactly as for the data. Also returns the dividend-yield slope (1 yr)."""
    if isinstance(P, iid.Params):
        sim = iid.simulate(P, T + 2, n_paths, seed, calm=P.p > 0)
        m = measured_growth(sim["g"], sim["smooth_var"], sim["jump"], seed=seed + 7919)
        slope = np.full(n_paths, np.nan)          # constant P/D: no predictability
    else:
        sol = lrr.solve(P)
        sim = sol.simulate(T + 2, n_paths, seed)
        m = measured_growth(sim["g"], sim["v"], seed=seed + 7919)
        dp = -np.log(sim["pd"])
        slope = np.array([np.polyfit(dp[i, 1:T + 1], sim["excess_log"][i, 1:T + 1], 1)[0]
                          for i in range(n_paths)])
    st = model_timing_stats(m, sim["excess_log"], T)
    sd_draws = np.std(sim["excess_log"][:, 1:T + 1], axis=1, ddof=1)
    st["sd_r_sample"] = float(np.median(sd_draws))
    st["sd_r_sample_draws"] = sd_draws
    st["dp_slope"] = float(np.nanmedian(slope)) if np.isfinite(slope).any() else np.nan
    st["dp_slope_draws"] = slope
    return st


def data_timing() -> dict:
    d = build_annual_table()
    out = path_stats(d["g"].to_numpy(), d["excess_log"].to_numpy())
    out["sd_r_sample"] = float(d["excess_log"].std())
    from predict import run_regressions
    reg = run_regressions(ks=(1,), predictors=["log_dp"])
    out["dp_slope"] = float(reg["slope"].iloc[0])
    return out



# The fit table
def fit_all(names=("M0", "M1", "M2", "M3", "M4", "M5")) -> dict:
    out = {}
    for name in names:
        P0 = STARTS[name]
        P, m = _fit_iid(P0) if isinstance(P0, iid.Params) else _fit_lrr(P0)
        out[name] = {"params": P, "moments": m, "timing": timing_tests(name, P)}
    return out


TARGETED = [("rf_log", "Mean risk-free rate"), ("mean_excess", "Mean equity premium (log)")]
UNTARGETED = [
    ("sd_r", "Volatility of market return"), ("sd_rf", "Volatility of risk-free rate"),
    ("pd_ratio", "Mean P/D ratio"), ("sd_pd", "Volatility of P/D ratio"),
    ("sharpe", "Sharpe ratio"),
]
TIMING = [("sd_r_sample", "Volatility of excess return (78-yr samples)"),
          ("sd_g", "Volatility of measured consumption growth"),
          ("autocorr_g", "Autocorrelation of measured consumption growth"),
          ("corr_same", "Corr(return, same-year consumption)"),
          ("corr_next", "Corr(return, next-year consumption)"),
          ("dp_slope", "Dividend-yield predictive slope (1 yr)")]


def fit_table(fits: dict) -> pd.DataFrame:
    dt = data_timing()
    data_vals = {"rf_log": DATA["mean_rf"], "mean_excess": DATA["mean_excess"],
                 "sd_r": DATA["sd_r"], "sd_rf": DATA["sd_rf"], "pd_ratio": DATA["mean_pd"],
                 "sd_pd": DATA["sd_pd"], "sharpe": DATA["sharpe_simple"],
                 "sd_r_sample": DATA["sd_excess"], **dt}
    rows = []
    for group, items in [("Targeted", TARGETED), ("Untargeted", UNTARGETED),
                         ("Untargeted (timing, predictability)", TIMING)]:
        for key, label in items:
            row = {"group": group, "moment": label, "U.S. data": data_vals[key]}
            for name, f in fits.items():
                src = f["timing"] if group.startswith("Untargeted (") else f["moments"]
                k = premium_key(f["params"]) if key == "mean_excess" else key
                if key == "sd_r" and k == key and isinstance(f["params"], iid.Params) and f["params"].p > 0:
                    k = "sd_r"   # population volatility; calm-sample value is in the timing rows
                row[name] = src.get(k, np.nan)
            rows.append(row)
    row = {"group": "Disaster models", "moment": "Chance of a disaster-free 78-year sample",
           "U.S. data": np.nan}
    for name, f in fits.items():
        row[name] = f["moments"].get("prob_calm_78y", np.nan) if f["params"].__class__ is iid.Params and f["params"].p > 0 else np.nan
    rows.append(row)
    row = {"group": "Disaster models", "moment": "Population premium (incl. disasters)",
           "U.S. data": np.nan}
    for name, f in fits.items():
        row[name] = f["moments"]["mean_excess"] if f["params"].__class__ is iid.Params and f["params"].p > 0 else np.nan
    rows.append(row)
    for key, label in [("gamma", "Fitted γ (cap 10)"), ("beta", "Fitted β (cap 1)")]:
        row = {"group": "Fitted parameters", "moment": label, "U.S. data": np.nan}
        for name, f in fits.items():
            row[name] = getattr(f["params"], key)
        rows.append(row)
    return pd.DataFrame(rows)


def timing_percentiles(fits: dict) -> pd.DataFrame:
    """Where each data statistic falls in each model's distribution of 78-year samples.
    Below 2.5% or above 97.5%: the model is rejected on that statistic."""
    from measurement import percentile_of
    dt = data_timing()
    rows = []
    for key, label in TIMING:
        row = {"statistic": label, "data": dt[key]}
        for name, f in fits.items():
            draws = f["timing"].get(key + "_draws")
            row[name] = percentile_of(dt[key], draws) if draws is not None and np.isfinite(draws).any() else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


FITS_FILE = __import__("pathlib").Path(__file__).parent / "outputs" / "fits.pkl"


def load_or_fit(refit: bool = False) -> dict:
    """Fitting the long-run-risk models takes a few minutes, so results are cached."""
    import pickle
    if FITS_FILE.exists() and not refit:
        return pickle.loads(FITS_FILE.read_bytes())
    fits = fit_all()
    FITS_FILE.parent.mkdir(exist_ok=True)
    FITS_FILE.write_bytes(pickle.dumps(fits))
    return fits


if __name__ == "__main__":
    import sys, time
    t0 = time.time()
    fits = load_or_fit(refit="--refit" in sys.argv)
    pd.set_option("display.width", 220)
    with pd.option_context("display.float_format", "{:.4f}".format):
        print(fit_table(fits).to_string(index=False))
        print(timing_percentiles(fits).to_string(index=False))
    print(f"{time.time() - t0:.0f}s")
