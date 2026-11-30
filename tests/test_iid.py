"""Checks the closed-form i.i.d. engine against brute-force Monte Carlo.

The simulation does NOT use the engine's simplifications: it solves the
Epstein-Zin pricing conditions numerically with the original SDF
    M = beta^theta * G^(-theta/psi) * R_w^(theta-1)
and prices the levered dividend claim from E[M R] = 1.

Run:  python -m pytest tests/   or   python tests/test_iid.py
"""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from iid_models import Params, solve, beta_for_rf, gamma_for_premium, SPECS  # noqa: E402

N = 2_000_000


def simulate(P: Params, seed: int = 0) -> dict:
    """Monte Carlo prices for one parameter set (independent of the closed forms)."""
    rng = np.random.default_rng(seed)
    g = P.mu + P.sigma * rng.standard_normal(N)
    if P.p > 0:
        b = np.atleast_1d(np.asarray(P.b, dtype=float))
        w = None if P.b_weights is None else np.asarray(P.b_weights) / np.sum(P.b_weights)
        sizes = rng.choice(b, size=N, p=w)
        g = g + (rng.random(N) < P.p) * np.log(1 - sizes)
    G = np.exp(g)
    th = P.theta()
    psi = 1 / P.gamma if P.is_crra else P.psi

    # wealth claim: R_w = G (1 + k) / k; solve E[M R_w] = 1 for k
    k = brentq(lambda k: np.mean(P.beta ** th * G ** (-th / psi) * (G * (1 + k) / k) ** th) - 1,
               1e-3, 1e5)
    Rw = G * (1 + k) / k
    M = P.beta ** th * G ** (-th / psi) * Rw ** (th - 1)
    rf = 1 / M.mean()

    # levered dividend claim: R = G_d (1 + kd) / kd; solve E[M R] = 1 for kd
    mu_d = P.mu if P.mu_d is None else P.mu_d
    Gd = np.exp(mu_d + P.lam * (g - P.mu))
    kd = brentq(lambda x: np.mean(M * Gd * (1 + x) / x) - 1, 1e-3, 1e5)
    R = Gd * (1 + kd) / kd
    return {
        "rf_log": np.log(rf),
        "pd_ratio": kd,
        "mean_excess": np.mean(np.log(R)) - np.log(rf),
        "premium_arith": R.mean() - rf,
        "sd_r": np.std(np.log(R)),
    }


CASES = {
    **SPECS,
    "M0 levered": replace(SPECS["M0"], gamma=5.0, lam=3.0),
    "M1 levered": replace(SPECS["M1"], lam=3.0),
    "M3 levered": replace(SPECS["M3"], lam=2.0),
    "M2 two sizes": replace(SPECS["M2"], b=[0.15, 0.40], b_weights=[0.7, 0.3]),
}


def check_case(name: str, P: Params) -> list[str]:
    closed, sim = solve(P), simulate(P)
    problems = []
    for key, tol in [("rf_log", 0.002), ("mean_excess", 0.003),
                     ("premium_arith", 0.003), ("sd_r", 0.002)]:
        if abs(closed[key] - sim[key]) > tol:
            problems.append(f"{name}: {key} closed={closed[key]:.4f} sim={sim[key]:.4f}")
    if abs(closed["pd_ratio"] / sim["pd_ratio"] - 1) > 0.02:
        problems.append(f"{name}: pd closed={closed['pd_ratio']:.2f} sim={sim['pd_ratio']:.2f}")
    return problems


def test_closed_forms_match_monte_carlo():
    problems = [p for name, P in CASES.items() for p in check_case(name, P)]
    assert not problems, "\n".join(problems)


def test_crra_is_ez_with_psi_one_over_gamma():
    a = solve(Params(gamma=5.0))
    b = solve(Params(gamma=5.0, psi=1 / 5.0 + 1e-9))
    assert abs(a["rf_log"] - b["rf_log"]) < 1e-6
    assert abs(a["pd_ratio"] - b["pd_ratio"]) < 1e-3


def test_lognormal_textbook_formulas():
    P = Params(gamma=7.0)
    s = solve(P)
    rf = -np.log(P.beta) + P.gamma * P.mu - 0.5 * P.gamma ** 2 * P.sigma ** 2        # eq (5)
    assert abs(s["rf_log"] - rf) < 1e-12
    assert abs(s["premium_log"] - P.gamma * P.sigma ** 2) < 1e-12                     # eq (8)
    Q = Params(gamma=10.0, psi=1.5)                                                    # eq (11)
    rf_ez = (-np.log(Q.beta) + Q.mu / Q.psi
             - 0.5 * Q.sigma ** 2 * (Q.gamma + (Q.gamma - 1) / Q.psi))
    assert abs(solve(Q)["rf_log"] - rf_ez) < 1e-12
    D = Params(gamma=4.0, p=0.035, b=0.22)                                             # eq (13)
    rf_d = (-np.log(D.beta) + D.gamma * D.mu - 0.5 * D.gamma ** 2 * D.sigma ** 2
            - np.log(1 - D.p + D.p * (1 - D.b) ** (-D.gamma)))
    assert abs(solve(D)["rf_log"] - rf_d) < 1e-12


def test_inverse_helpers():
    P = Params(gamma=10.0)
    beta = beta_for_rf(0.0082, P)
    assert abs(solve(replace(P, beta=beta))["rf_log"] - 0.0082) < 1e-10
    g = gamma_for_premium(0.02, P, measure="premium_log")
    assert abs(solve(replace(P, gamma=g))["premium_log"] - 0.02) < 1e-8


if __name__ == "__main__":
    for t in [test_lognormal_textbook_formulas, test_crra_is_ez_with_psi_one_over_gamma,
              test_inverse_helpers, test_closed_forms_match_monte_carlo]:
        t()
        print("PASS", t.__name__)
