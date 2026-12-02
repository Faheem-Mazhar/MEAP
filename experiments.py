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
from data import build_annual_table, target_moments, gamma_needed_from_data
from predict import run_regressions, model_regressions, expected_premium_today

DATA = target_moments(build_annual_table(), timing="next")
BASE = iid.Params()                      # beta 0.98, data mu and sigma



# E1-E3: the CRRA trade-off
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
    """Headline numbers of the equity premium and risk-free rate puzzles (CRRA).

    Raising gamma pushes ln Rf = -ln beta + gamma*mu - gamma^2 sigma^2 / 2 UP (smoothing)
    until gamma = mu / sigma^2, then DOWN (precautionary saving). The rate only returns to
    the data at extreme gamma, and where it does depends sharply on sigma.
    """
    from scipy.optimize import brentq
    g_star = gamma_needed_from_data(data)
    at = iid.solve(replace(P, gamma=g_star))
    out = {
        "gamma_needed_stock": g_star,
        "rf_at_gamma_needed": at["rf_log"],
        "beta_needed_at_gamma_needed": iid.beta_for_rf(data["mean_rf"], replace(P, gamma=g_star)),
        "gamma_needed_claim": iid.gamma_for_premium(data["mean_excess"], P, "mean_excess", hi=2000),
        "gamma_min_hj": e3_hj_bound(P=P, data=data)["gamma_min"],
        "data_premium": data["mean_excess"], "data_rf": data["mean_rf"],
    }
    for tag, sig in [("true", P.sigma), ("measured", float(data["sd_g"]))]:
        rf = lambda g: -np.log(P.beta) + g * P.mu - 0.5 * g * g * sig * sig
        g_pk = P.mu / sig ** 2
        g_back = brentq(lambda g: rf(g) - data["mean_rf"], g_pk, 5000)
        out[f"gamma_rf_peak_{tag}"] = g_pk
        out[f"rf_peak_{tag}"] = rf(g_pk)
        out[f"gamma_rf_back_to_data_{tag}"] = g_back
        out[f"premium_stock_there_{tag}"] = g_back * data["cov_g_excess"]
    out["data_premium_lnER"] = data_premium_lnER(data)
    return out



# E4: covariance and prices (handout question 1)
def e4_covariance(exposures=np.linspace(-2, 6, 33), gamma: float = 10.0,
                  P: iid.Params = BASE) -> pd.DataFrame:
    """Assets with the SAME expected payoff but different exposure to consumption.

    Payoff X_b = G^b / E[G^b], so E[X_b] = 1 for every asset and only the
    covariance with consumption growth differs: cov(g, ln X_b) = b * sigma^2.
    Holding the expected payoff fixed isolates the risk effect:
        price           P_b = E[M X_b] = beta * E[G^(b-gamma)] / E[G^b]
        expected return E[R_b] = E[X_b] / P_b = 1 / P_b
        log premium     ln E[R_b] - ln R_f = gamma * b * sigma^2
    Higher covariance -> lower price -> higher expected return.
    """
    Q = replace(P, gamma=gamma)
    EM = Q.beta * float(iid.mgf(-gamma, Q))
    rows = []
    for b in exposures:
        price = Q.beta * float(iid.mgf(b - gamma, Q)) / float(iid.mgf(b, Q))
        rows.append({"exposure": b, "cov_g": b * Q.sigma ** 2, "expected_payoff": 1.0,
                     "price": price, "expected_return": 1 / price - 1,
                     "premium_log": -np.log(price) + np.log(EM),
                     "corr_g": np.sign(b) if b != 0 else 0.0})
    return pd.DataFrame(rows)



# E5-E6: Epstein-Zin and disasters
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



# E7: persistence (long-run risk)
def e7_persistence(rhos=(0.0, 0.5, 0.7, 0.8, 0.9, 0.95, 0.975, 0.99), gamma: float = 10.0,
                   psi: float = 1.5, lam: float = 3.0, autocorr: float = lrr.AC_TARGET,
                   T: int = 300, n_paths: int = 300) -> pd.DataFrame:
    """Premium and valuation volatility as the persistent component becomes more
    persistent, holding the volatility and autocorrelation of YEAR-AVERAGE consumption
    growth at the data's values (mechanism experiment: gamma, psi, beta fixed)."""
    rows = []
    for rho in rhos:
        for pref, ps in [("CRRA", None), ("Epstein-Zin", psi)]:
            if rho == 0:
                P = lrr.LRRParams(gamma=gamma, psi=ps, rho=0.0, phi=0.0, sigma=BASE.sigma,
                                  lam=lam, phi_d=4.5)
            else:
                sigma, phi = lrr.calibrate_measured(rho, lrr.SD_MEASURED, autocorr)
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



# E8: expected returns today
def e8_predictability() -> dict:
    sol = lrr.solve(lrr.SPECS["M5"])
    return {
        "data": run_regressions(),
        "today": expected_premium_today(5),
        "model_1y": model_regressions(sol, k=1),
        "model_5y": model_regressions(sol, k=5),
    }



# Section 5: every model vs the data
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



# Numerical accuracy (task #7)
def accuracy_table() -> pd.DataFrame:
    """Solver diagnostics for the long-run-risk models: convergence, off-grid Euler
    errors, and how much results move when the grid and quadrature are refined.
    Values are at the stationary centre of the state space (x = 0, v = sbar^2)."""
    rows = []
    for name in ["M4", "M5"]:
        P = lrr.SPECS[name]
        for n_x, n_v, n_e, n_w in [(21, 5, 5, 5), (41, 9, 9, 7), (81, 15, 15, 9)]:
            sol = lrr.solve(P, n_x=n_x, n_v=n_v, n_e=n_e, n_w=n_w)
            x0, v0 = 0.0, P.sigma ** 2
            err = lrr.euler_errors(sol)
            rows.append({
                "model": name, "grid (x, v)": f"{n_x} x {n_v}", "quadrature (e, w)": f"{n_e} x {n_w}",
                "converged": sol.converged, "iterations": sol.iterations,
                "final step": sol.last_step,
                "Rf at centre": float(sol.rf(x0, v0)),
                "premium at centre": float(sol.expected_premium(x0, v0)),
                "P/D at centre": float(sol.pd(x0, v0)),
                **err,
            })
    return pd.DataFrame(rows)


def closed_form_check(n: int = 1_000_000) -> pd.DataFrame:
    """Closed-form i.i.d. results vs brute-force Monte Carlo (largest absolute gap)."""
    import sys
    sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent / "tests"))
    from test_iid import CASES, simulate  # noqa: E402
    rows = []
    for name, P in CASES.items():
        c, m = iid.solve(P), simulate(P)
        rows.append({"case": name,
                     "Rf gap": abs(c["rf_log"] - m["rf_log"]),
                     "premium gap": abs(c["mean_excess"] - m["mean_excess"]),
                     "P/D relative gap": abs(c["pd_ratio"] / m["pd_ratio"] - 1)})
    return pd.DataFrame(rows)



# Disasters in finite samples and the size distribution (task #5)
def beta_sizes(mean: float, sd: float, n: int = 60) -> tuple[np.ndarray, np.ndarray]:
    """Disaster sizes with a given mean and spread: a Beta distribution discretised at
    n equally likely quantiles (sd = 0 gives a single size)."""
    if sd <= 0:
        return np.array([mean]), np.array([1.0])
    from scipy.stats import beta as beta_dist
    k = mean * (1 - mean) / sd ** 2 - 1
    a, b = mean * k, (1 - mean) * k
    q = (np.arange(n) + 0.5) / n
    return beta_dist.ppf(q, a, b), np.full(n, 1 / n)


def e6_size_dispersion(sds=(0.0, 0.05, 0.10, 0.15, 0.20), mean_b: float = 0.22,
                       p: float = 0.035, gamma: float = 4.0, psi: float | None = None,
                       lam: float = 3.0, P: iid.Params = BASE) -> pd.DataFrame:
    """Same average disaster (22%), increasingly spread-out sizes.

    Prices depend on E[(1-b)^(-gamma)], a convex function of b, so for a fixed mean
    a wider spread raises the premium and lowers the risk-free rate (Jensen's
    inequality). The mean size alone does not pin down disaster pricing.
    """
    rows = []
    for sd in sds:
        b, w = beta_sizes(mean_b, sd)
        Q = replace(P, gamma=gamma, psi=psi, lam=lam, p=p, b=tuple(b), b_weights=tuple(w))
        s = iid.solve(Q)
        rows.append({"size_sd": sd, "mean_size": float(np.sum(w * b)),
                     "largest_size": float(b.max()),
                     "E[(1-b)^-gamma]": float(np.sum(w * (1 - b) ** (-gamma))),
                     "rf_log": s["rf_log"], "premium": s["mean_excess"],
                     "premium_no_disaster_sample": s["mean_excess"]
                     - lam * p * float(np.sum(w * np.log(1 - b)))})
    return pd.DataFrame(rows)


def e6_peso(P: iid.Params, T: int = 78, n_paths: int = 20_000, seed: int = 9) -> dict:
    """What a 78-year sample looks like in a disaster model.

    Our 1948-2025 sample contains no consumption disaster. In a model with p per year,
    a disaster-free 78-year sample has probability (1-p)^78, and its average premium is
    HIGHER than the population premium because the crashes that justify the premium
    never show up (the 'peso problem'). The data should be compared with the model's
    disaster-free samples.
    """
    sim = iid.simulate(P, T, n_paths, seed)
    none = ~sim["disaster"].any(axis=1)
    ex = sim["excess_log"]
    s = iid.solve(P)
    b, w = P._sizes()
    return {
        "p": P.p, "prob_no_disaster_sample": (1 - P.p) ** T,
        "share_no_disaster_simulated": float(none.mean()),
        "premium_population": s["mean_excess"],
        "premium_all_samples": float(ex.mean(axis=1).mean()),
        "premium_no_disaster_samples": float(ex[none].mean(axis=1).mean()) if none.any() else np.nan,
        "premium_no_disaster_closed_form": s["mean_excess"] - P.lam * P.p * float(np.sum(w * np.log(1 - b))),
        "sd_r_population": s["sd_r"],
        "sd_r_no_disaster_samples": float(ex[none].std(axis=1, ddof=1).mean()) if none.any() else np.nan,
    }



# Robustness (task #8): timing convention and leverage
def r_timing_convention() -> pd.DataFrame:
    """Risk aversion implied by the data under different timing conventions.

    gamma = (E[r - rf] + Var/2) / cov(r - rf, consumption growth). Same-year pairing
    gives a negative covariance (no finite gamma); next-year pairing is our choice;
    pairing with growth over the same AND next year ('two-year') is the
    'ultimate consumption risk' idea of Parker and Julliard (2005).
    """
    d = build_annual_table()
    ex, g = d["excess_log"].to_numpy(), d["g"].to_numpy()
    num = ex.mean() + 0.5 * ex.var(ddof=1)
    rows = []
    for label, x, y in [("same year", ex, g), ("next year", ex[:-1], g[1:]),
                        ("same + next year", ex[:-1], g[:-1] + g[1:])]:
        cov = np.cov(x, y, ddof=1)[0, 1]
        rows.append({"convention": label, "cov": cov, "corr": np.corrcoef(x, y)[0, 1],
                     "gamma_needed": num / cov if cov > 0 else np.nan})
    return pd.DataFrame(rows)


def r_leverage(fits: dict, lams=(1.0, 2.0, 3.0, 4.0)) -> pd.DataFrame:
    """Fitted models re-solved with different leverage (other parameters held at the fit).
    The consumption claim (lambda = 1) is not traded equity: leverage scales the
    stock's exposure to consumption risk and with it the premium and volatility."""
    rows = []
    models = {"M0 (γ=10)": replace(fits["M0"]["params"], gamma=10.0, beta=0.98),
              "M2 (fitted)": fits["M2"]["params"], "M5 (fitted)": fits["M5"]["params"]}
    for name, P in models.items():
        for lam in lams:
            Q = replace(P, lam=lam, **({"phi_d": 4.5 if lam > 1 else 0.0} if isinstance(P, lrr.LRRParams) else {}))
            if isinstance(Q, iid.Params):
                s = iid.solve(Q)
                prem = s["mean_excess_calm"] if Q.p > 0 else s["mean_excess"]
                rows.append({"model": name, "lam": lam, "premium": prem, "sd_r": s["sd_r"] if Q.p == 0 else lam * Q.sigma,
                             "rf_log": s["rf_log"], "pd_ratio": s["pd_ratio"]})
            else:
                sol = lrr.solve(Q)
                m = sol.moments(T=200, n_paths=200) if sol.valid else {}
                rows.append({"model": name, "lam": lam, "premium": m.get("mean_excess", np.nan),
                             "sd_r": m.get("sd_r", np.nan), "rf_log": m.get("rf_log", np.nan),
                             "pd_ratio": m.get("pd_ratio", np.nan)})
    return pd.DataFrame(rows)
