"""Experiments E1-E8. Each function returns a DataFrame (used by main.py for the
report and by app.py for the interactive charts).

E1  Trade-off: premium and risk-free rate as risk aversion rises (M0)
E2  Patience needed: the beta that would fix the risk-free rate at each gamma (M0)
E3  Hansen-Jagannathan bound: SDF volatility vs the market Sharpe ratio (M0)
E4  Covariance and prices: assets with different exposure to consumption (M0)
E5  Epstein-Zin: varying the EIS psi (M1)
E6  Disasters: premium and risk-free rate over probability and size (M2, M3)
E7  Persistence: premium as rho rises, CRRA vs Epstein-Zin (M4 vs M5)
E8  Expected returns today: predictive regressions in data and in M5
Plus the Section 5 table: every model vs the data.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

import iid_models as iid
import lrr
from data import build_annual, target_moments, gamma_needed_from_data
from predict import run_regressions, model_regressions, expected_premium_today

DATA = target_moments(build_annual(), timing="next")
BASE = iid.Params()                      # beta 0.98, data mu and sigma


# ---------------------------------------------------------------------------
# E1-E3: the CRRA trade-off
# ---------------------------------------------------------------------------

def e1_tradeoff(gammas=np.arange(1, 151, 1.0), P: iid.Params = BASE,
                data: pd.Series = DATA) -> pd.DataFrame:
    """For each gamma: risk-free rate and two versions of the equity premium,
    both measured as ln E[R] - ln Rf (the lognormal-model premium):

    premium_claim: claim to consumption itself, eq (8): gamma * sigma^2
    premium_stock: the stock market, using its observed covariance with
                   consumption growth: gamma * cov(g, r - rf)
    The data counterpart is E[r - rf] + Var(r - rf)/2 (see data_premium_lnER).
    """
    df = iid.sweep("gamma", gammas, P)[["gamma", "rf_log", "premium_log", "sdf_vol"]]
    df = df.rename(columns={"premium_log": "premium_claim"})
    df["premium_stock"] = df["gamma"] * data["cov_g_excess"]
    return df


def data_premium_lnER(data: pd.Series = DATA) -> float:
    """Data premium in ln E[R] - ln Rf units: mean log excess + half its variance."""
    return float(data["mean_excess"] + 0.5 * data["sd_excess"] ** 2)


def e2_beta_needed(gammas=np.arange(1, 151, 1.0), P: iid.Params = BASE,
                   target_rf: float = DATA["mean_rf"]) -> pd.DataFrame:
    rows = [{"gamma": g, "beta_needed": iid.beta_for_rf(target_rf, replace(P, gamma=float(g)))}
            for g in gammas]
    return pd.DataFrame(rows)


def e3_hj_bound(gammas=np.arange(1, 151, 1.0), P: iid.Params = BASE,
                data: pd.Series = DATA) -> dict:
    df = iid.sweep("gamma", gammas, P)[["gamma", "sdf_vol"]]
    sharpe = data["sharpe_simple"]
    first = df.loc[df["sdf_vol"] >= sharpe, "gamma"]
    return {"curve": df, "sharpe": sharpe,
            "gamma_min": float(first.iloc[0]) if len(first) else np.nan}


def puzzle_summary(P: iid.Params = BASE, data: pd.Series = DATA) -> dict:
    """Headline numbers of the equity premium and risk-free rate puzzles."""
    g_star = gamma_needed_from_data(data)
    at = iid.solve(replace(P, gamma=g_star))
    return {
        "gamma_needed_stock": g_star,
        "rf_at_gamma_needed": at["rf_log"],
        "beta_needed_at_gamma_needed": iid.beta_for_rf(data["mean_rf"], replace(P, gamma=g_star)),
        "gamma_needed_claim": iid.gamma_for_premium(data["mean_excess"], P, "mean_excess",
                                                    hi=2000),
        "gamma_min_hj": e3_hj_bound(P=P, data=data)["gamma_min"],
        "data_premium": data["mean_excess"], "data_rf": data["mean_rf"],
    }


# ---------------------------------------------------------------------------
# E4: covariance and prices (handout question 1)
# ---------------------------------------------------------------------------

def e4_covariance(exposures=np.linspace(-2, 6, 33), gamma: float = 10.0,
                  P: iid.Params = BASE) -> pd.DataFrame:
    """Assets paying X = G^b next year. b sets the covariance with consumption.

    Price P = E[M X]; expected return E[X]/P; log premium = gamma * b * sigma^2,
    i.e. gamma times cov(g, ln X). Higher covariance -> lower price -> higher return.
    """
    Q = replace(P, gamma=gamma)
    EM = iid.mgf(-gamma, Q) * Q.beta
    rows = []
    for b in exposures:
        price = Q.beta * float(iid.mgf(b - gamma, Q))
        er = float(iid.mgf(b, Q)) / price
        rows.append({"exposure": b, "cov_g": b * Q.sigma ** 2, "price": price,
                     "expected_return": er - 1, "premium_log": np.log(er) + np.log(EM)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# E5-E6: Epstein-Zin and disasters
# ---------------------------------------------------------------------------

def e5_ez_psi(psis=np.linspace(0.1, 2.5, 49), gamma: float = 10.0,
              P: iid.Params = BASE) -> pd.DataFrame:
    Q = replace(P, gamma=gamma)
    rows = []
    for psi in psis:
        s = iid.solve(replace(Q, psi=float(psi)))
        rows.append({"psi": psi, "rf_log": s["rf_log"], "premium": s["mean_excess"],
                     "pd_ratio": s["pd_ratio"]})
    return pd.DataFrame(rows)


def e6_disasters(ps=np.linspace(0, 0.06, 25), bs=np.linspace(0.05, 0.45, 41),
                 gamma: float = 4.0, psi: float | None = None, lam: float = 3.0,
                 P: iid.Params = BASE) -> pd.DataFrame:
    """Grid over disaster probability p and size b (premium, risk-free rate)."""
    rows = []
    for p in ps:
        for b in bs:
            s = iid.solve(replace(P, gamma=gamma, psi=psi, lam=lam, p=float(p), b=float(b)))
            rows.append({"p": p, "b": b, "rf_log": s["rf_log"], "premium": s["mean_excess"],
                         "premium_arith": s["premium_arith"], "valid": s["valid"]})
    return pd.DataFrame(rows)


def e6_matches(grid: pd.DataFrame, data: pd.Series = DATA, tol_prem: float = 0.01,
               tol_rf: float = 0.01) -> pd.DataFrame:
    """(p, b) combinations within tolerance of both the premium and the risk-free rate."""
    ok = (grid["valid"] & ((grid["premium"] - data["mean_excess"]).abs() < tol_prem)
          & ((grid["rf_log"] - data["mean_rf"]).abs() < tol_rf))
    return grid[ok]


# ---------------------------------------------------------------------------
# E7: persistence (long-run risk)
# ---------------------------------------------------------------------------

def e7_persistence(rhos=(0.0, 0.5, 0.7, 0.8, 0.9, 0.95, 0.975, 0.99), gamma: float = 10.0,
                   psi: float = 1.5, lam: float = 3.0, autocorr: float = DATA["autocorr_g"],
                   T: int = 300, n_paths: int = 300) -> pd.DataFrame:
    """Premium and valuation volatility as the persistent component becomes more
    persistent, holding the data's consumption volatility and autocorrelation fixed."""
    rows = []
    for rho in rhos:
        for pref, ps in [("CRRA", None), ("Epstein-Zin", psi)]:
            if rho == 0:
                P = lrr.LRRParams(gamma=gamma, psi=ps, rho=0.0, phi=0.0, sigma=DATA["sd_g"],
                                  lam=lam, phi_d=4.5)
            else:
                sigma, phi = lrr.calibrate_to_data(rho, DATA["sd_g"], autocorr)
                P = lrr.LRRParams(gamma=gamma, psi=ps, rho=rho, phi=phi, sigma=sigma,
                                  lam=lam, phi_d=4.5)
            sol = lrr.solve(P)
            m = sol.moments(T=T, n_paths=n_paths) if sol.valid else {}
            rows.append({"rho": rho, "preferences": pref, "valid": sol.valid,
                         "rf_log": m.get("rf_log", np.nan),
                         "premium": m.get("mean_excess", np.nan),
                         "premium_arith": m.get("premium_arith", np.nan),
                         "sd_r": m.get("sd_r", np.nan),
                         "pd_ratio": m.get("pd_ratio", np.nan), "sd_pd": m.get("sd_pd", np.nan)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# E8: expected returns today
# ---------------------------------------------------------------------------

def e8_predictability() -> dict:
    sol = lrr.solve(lrr.SPECS["M5"])
    return {
        "data": run_regressions(),
        "today": expected_premium_today(5),
        "model_1y": model_regressions(sol, k=1),
        "model_5y": model_regressions(sol, k=5),
    }


# ---------------------------------------------------------------------------
# Section 5: every model vs the data
# ---------------------------------------------------------------------------

REFERENCE = {
    "M0": iid.Params(gamma=10.0, lam=3.0),
    "M1": iid.Params(gamma=10.0, psi=1.5, lam=3.0),
    "M2": iid.Params(gamma=4.0, lam=3.0, **iid.BARRO_URSUA),
    "M3": iid.Params(gamma=3.5, psi=2.0, lam=3.0, **iid.BARRO_URSUA),
    "M4": lrr.SPECS["M4"],
    "M5": lrr.SPECS["M5"],
}

ROWS = [
    ("mean_g", "Mean consumption growth"), ("sd_g", "Volatility of consumption growth"),
    ("mean_r", "Mean real market return"), ("sd_r", "Volatility of market return"),
    ("rf_log", "Mean real risk-free rate"), ("sd_rf", "Volatility of risk-free rate"),
    ("mean_excess", "Mean equity premium"), ("sd_excess", "Volatility of equity premium"),
    ("pd_ratio", "Mean price-dividend ratio"), ("sd_pd", "Volatility of P/D ratio"),
    ("corr_g_excess", "Corr(consumption growth, excess return)"),
]


def model_moments(name: str, P) -> dict:
    if isinstance(P, iid.Params):
        return iid.solve(P)
    sol = lrr.solve(P)
    return sol.moments()


def section5_table(models: dict = REFERENCE, data: pd.Series = DATA) -> pd.DataFrame:
    data_map = dict(data)
    data_map["rf_log"] = data["mean_rf"]
    data_map["pd_ratio"] = data["mean_pd"]
    out = {"U.S. data": {label: data_map[key] for key, label in ROWS}}
    for name, P in models.items():
        m = model_moments(name, P)
        out[name] = {label: m.get(key, np.nan) for key, label in ROWS}
    return pd.DataFrame(out)


def reference_settings() -> pd.DataFrame:
    rows = []
    for name, P in REFERENCE.items():
        d = {"model": name, "gamma": P.gamma, "psi": P.psi if P.psi else f"1/gamma",
             "beta": P.beta, "lam": P.lam}
        d["p"] = getattr(P, "p", 0.0)
        d["b"] = getattr(P, "b", 0.0)
        d["rho"] = getattr(P, "rho", 0.0)
        rows.append(d)
    return pd.DataFrame(rows)
