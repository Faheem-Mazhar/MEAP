"""i.i.d. engine: models M0-M3.

One set of closed-form solutions covers four specifications, because each is a
special case of Epstein-Zin preferences with i.i.d. consumption growth:

    M0  CRRA        + normal growth      (Mehra-Prescott 1985)
    M1  Epstein-Zin + normal growth      (Weil 1989)
    M2  CRRA        + rare disasters     (Rietz 1988, Barro 2006)
    M3  Epstein-Zin + rare disasters     (Barro-Ursua 2008)

CRRA is Epstein-Zin with psi = 1/gamma (theta = 1). Disasters only change the
growth distribution, i.e. the function E[G^x].

Growth process (annual, log):
    g = ln(C_{t+1}/C_t) = mu + sigma * eps + d * ln(1 - b),
    eps ~ N(0, 1), d = 1 with probability p (else 0), b = disaster size.

Key results (derivations in the group's Claude Doc, Derivations tab):
    theta  = (1 - gamma) / (1 - 1/psi)
    E[G^x] = exp(x mu + x^2 sigma^2 / 2) * (1 - p + p E[(1-b)^x])
    Wealth claim: A = R_w / G = 1 / (beta * E[G^(1-gamma)]^(1/theta))
    SDF:          M = beta^theta * A^(theta-1) * G^(-gamma)
    Risk-free:    R_f = 1 / E[M]
    Stock (levered dividend claim): log dividend growth g_d = mu_d + lambda (g - mu),
                  so leverage scales the shocks but not the average growth.
                  With G_d = e^(g_d): R = G_d / E[M G_d],  P/D = E[M G_d] / (1 - E[M G_d])

All outputs are annual. Log quantities are continuously compounded.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Sequence

import numpy as np
import pandas as pd
from scipy.optimize import brentq

_EPS = 1e-6


@dataclass(frozen=True)
class Params:
    """Model parameters. psi=None means CRRA (psi = 1/gamma)."""
    beta: float = 0.98                 # time discount factor
    gamma: float = 10.0                # relative risk aversion
    psi: float | None = None           # EIS (Epstein-Zin); None -> CRRA
    mu: float = 0.0190                 # mean log growth in normal times (data 1948-2025)
    sigma: float = 0.0180              # volatility of TRUE log growth in normal times: the data's
                                       # 1.47% is year-average consumption, which shrinks
                                       # volatility by sqrt(2/3) (see measurement.py)
    p: float = 0.0                     # annual disaster probability
    b: float | Sequence[float] = 0.0   # disaster size(s): fraction of consumption lost
    b_weights: Sequence[float] | None = None  # probabilities of each size (sum to 1)
    lam: float = 1.0                   # leverage: dividend shocks = lam * consumption shocks
    mu_d: float | None = None          # mean log dividend growth in normal times; None -> mu

    # --- derived helpers -------------------------------------------------
    @property
    def is_crra(self) -> bool:
        return self.psi is None

    def _sizes(self) -> tuple[np.ndarray, np.ndarray]:
        b = np.atleast_1d(np.asarray(self.b, dtype=float))
        w = (np.full(b.shape, 1 / b.size) if self.b_weights is None
             else np.asarray(self.b_weights, dtype=float))
        return b, w / w.sum()

    def theta(self) -> float:
        if self.is_crra:
            return 1.0
        gamma, psi = self.gamma, self.psi
        if abs(gamma - 1) < _EPS:          # theta = 0 at gamma = 1: nudge
            gamma = 1 + _EPS
        if abs(psi - 1) < _EPS:            # theta -> infinity at psi = 1: nudge
            psi = 1 + _EPS
        return (1 - gamma) / (1 - 1 / psi)

    def label(self) -> str:
        pref = "CRRA" if self.is_crra else "EZ"
        growth = "disasters" if self.p > 0 else "normal"
        return f"{pref} + {growth}"


def mgf(x: float | np.ndarray, P: Params) -> np.ndarray:
    """E[G^x] for the (possibly disaster-augmented) lognormal growth process."""
    x = np.asarray(x, dtype=float)
    normal = np.exp(x * P.mu + 0.5 * x ** 2 * P.sigma ** 2)
    if P.p == 0:
        return normal
    b, w = P._sizes()
    disaster = np.sum(w * (1 - b) ** np.expand_dims(x, -1), axis=-1)
    return normal * (1 - P.p + P.p * disaster)


def log_growth_moments(P: Params) -> tuple[float, float]:
    """Mean and standard deviation of g = ln(C_{t+1}/C_t), including disasters."""
    if P.p == 0:
        return P.mu, P.sigma
    b, w = P._sizes()
    L = np.log(1 - b)
    m1, m2 = np.sum(w * L), np.sum(w * L ** 2)
    mean = P.mu + P.p * m1
    var = P.sigma ** 2 + P.p * m2 - (P.p * m1) ** 2
    return mean, np.sqrt(var)


def solve(P: Params) -> dict:
    """Closed-form equilibrium moments for one parameter set."""
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        return _solve(P)


def _solve(P: Params) -> dict:
    th = P.theta()
    gam = P.gamma
    lnE1g = float(np.log(mgf(1 - gam, P)))      # ln E[G^(1-gamma)]
    lnA = -np.log(P.beta) - lnE1g / th          # A = R_w / G (gross wealth return per unit growth)
    A = float(np.exp(lnA))
    wealth_ok = A > 1                           # finite wealth-consumption ratio
    # M = K * G^(-gamma), with ln K = theta ln beta + (theta-1) ln A, written so that it
    # stays finite as psi -> 1 (theta -> infinity)
    K = float(np.exp(np.log(P.beta) - (th - 1) / th * lnE1g))

    EM = K * mgf(-gam, P)
    rf_gross = 1.0 / EM

    mu_d = P.mu if P.mu_d is None else P.mu_d
    s = np.exp(mu_d - P.lam * P.mu)            # G_d = s * G^lambda
    EMD = K * s * mgf(P.lam - gam, P)           # E[M G_d]
    stock_ok = EMD < 1                          # finite price-dividend ratio
    pd_ratio = EMD / (1 - EMD) if stock_ok else np.inf
    c = 1.0 / EMD                               # R = c * G_d
    ER = c * s * mgf(P.lam, P)
    sd_R = c * s * np.sqrt(max(mgf(2 * P.lam, P) - mgf(P.lam, P) ** 2, 0.0))

    mean_g, sd_g = log_growth_moments(P)
    mean_log_r = mu_d + P.lam * (mean_g - P.mu) + np.log(c)
    hj = np.sqrt(mgf(-2 * gam, P) / mgf(-gam, P) ** 2 - 1)   # sigma(M)/E(M)

    return {
        "model": P.label(),
        "beta": P.beta, "gamma": P.gamma,
        "psi": (1 / P.gamma) if P.is_crra else P.psi,
        "theta": th, "p": P.p, "lam": P.lam,
        "mean_g": mean_g, "sd_g": sd_g,
        # risk-free rate (constant under i.i.d.)
        "rf_log": np.log(rf_gross), "rf": rf_gross - 1, "sd_rf": 0.0,
        # stock (levered dividend claim)
        "mean_r": mean_log_r, "sd_r": P.lam * sd_g,
        "mean_excess": mean_log_r - np.log(rf_gross),            # E[ln R] - ln Rf (data: 7.10%)
        # average premium in samples WITHOUT a disaster (our 1948-2025 sample has none)
        "mean_excess_calm": mean_log_r - np.log(rf_gross) - P.lam * (mean_g - P.mu),
        "prob_calm_78y": (1 - P.p) ** 78,
        "sd_excess": P.lam * sd_g,
        "premium_log": np.log(ER) - np.log(rf_gross),            # ln E[R] - ln Rf
        "premium_arith": ER - rf_gross,                          # E[R] - Rf (data: 8.85%)
        "sharpe": (ER - rf_gross) / sd_R if sd_R > 0 else np.nan,
        "pd_ratio": pd_ratio, "sd_pd": 0.0,                      # constant under i.i.d.
        "wealth_consumption": 1 / (A - 1) if wealth_ok else np.inf,
        "corr_g_excess": 1.0,                                    # returns move one-for-one with g
        "sdf_vol": hj,                                           # Hansen-Jagannathan: must exceed Sharpe
        "valid": bool(wealth_ok and stock_ok),
    }


def sweep(name: str, values: Sequence[float], P: Params) -> pd.DataFrame:
    """Solve the model for a range of one parameter (e.g. gamma), others fixed."""
    rows = []
    for v in values:
        Q = replace(P, **{name: float(v)})
        rows.append(solve(Q))
    return pd.DataFrame(rows)


def gamma_for_premium(target: float, P: Params, measure: str = "mean_excess",
                      lo: float = 0.5, hi: float = 400.0) -> float:
    """Risk aversion that makes the model's premium equal `target`."""
    f = lambda g: solve(replace(P, gamma=g))[measure] - target
    return brentq(f, lo, hi)


def beta_for_rf(target_rf_log: float, P: Params) -> float:
    """Discount factor that makes ln R_f equal the target (other parameters fixed).

    ln E[M] = ln beta + ((1-theta)/theta) ln E[G^(1-gamma)] + ln E[G^(-gamma)],
    so ln R_f is linear in ln beta and beta has a closed form.
    """
    th = P.theta()
    rest = ((1 - th) / th) * np.log(mgf(1 - P.gamma, P)) + np.log(mgf(-P.gamma, P))
    return float(np.exp(-target_rf_log - rest))


# Reference calibrations for the four specifications (experiments override these).
BARRO_URSUA = dict(p=0.035, b=0.22)          # Barro-Ursua (2008): ~3.5%/yr, mean drop 21-22%
SPECS = {
    "M0": Params(gamma=10.0),
    "M1": Params(gamma=10.0, psi=1.5),
    "M2": Params(gamma=4.0, **BARRO_URSUA),
    "M3": Params(gamma=3.5, psi=2.0, **BARRO_URSUA),
}


if __name__ == "__main__":
    cols = ["model", "gamma", "psi", "rf_log", "mean_excess", "premium_arith",
            "sharpe", "pd_ratio", "sdf_vol", "valid"]
    out = pd.DataFrame([solve(P) for P in SPECS.values()], index=SPECS.keys())[cols]
    with pd.option_context("display.float_format", "{:.4f}".format, "display.width", 120):
        print(out)


def simulate(P: Params, T: int = 78, n_paths: int = 1000, seed: int = 0, calm: bool = False) -> dict:
    """Simulate annual paths of an i.i.d. model (arrays of shape (n_paths, T)).

    Returns true consumption growth g and its disaster component, log stock and
    excess returns, and whether each year had a disaster. Used to measure
    consumption like the data (measurement.py) and for finite-sample statistics.
    """
    s = solve(P)
    rng = np.random.default_rng(seed)
    eps = rng.standard_normal((n_paths, T))
    hit = rng.random((n_paths, T)) < P.p
    if calm:                       # condition on a disaster-free sample (prices unchanged)
        hit[:] = False
    b, w = P._sizes()
    sizes = rng.choice(b, size=(n_paths, T), p=w)
    jump = np.where(hit, np.log(1 - sizes), 0.0)
    g = P.mu + P.sigma * eps + jump
    mu_d = P.mu if P.mu_d is None else P.mu_d
    ln_c = s["mean_r"] - mu_d - P.lam * (s["mean_g"] - P.mu)
    r = ln_c + mu_d + P.lam * (g - P.mu)
    return {"g": g, "jump": jump, "disaster": hit, "r_log": r,
            "excess_log": r - s["rf_log"], "rf_log": np.full_like(g, s["rf_log"]),
            "pd": np.full_like(g, s["pd_ratio"]), "smooth_var": P.sigma ** 2}
