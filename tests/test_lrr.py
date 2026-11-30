"""Checks for the long-run-risk engine.

1. With no persistence (rho = phi = 0) and constant volatility it must reproduce
   the i.i.d. closed forms exactly, for CRRA and Epstein-Zin, with leverage.
2. The simulated pricing condition E[M R] = 1 should hold for the stock.
3. The data calibration reproduces the target volatility and autocorrelation.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from iid_models import Params, solve as iid_solve  # noqa: E402
from lrr import LRRParams, solve, calibrate_to_data, SPECS  # noqa: E402


def test_reduces_to_iid_engine():
    for psi in [None, 1.5, 0.5]:
        for lam in [1.0, 3.0]:
            L = solve(LRRParams(psi=psi, gamma=8.0, rho=0.0, phi=0.0, sigma=0.0147, lam=lam))
            I = iid_solve(Params(psi=psi, gamma=8.0, sigma=0.0147, lam=lam))
            assert abs(L.rf_log.item() - I["rf_log"]) < 1e-7
            assert abs(L.V.item() / I["pd_ratio"] - 1) < 1e-6
            prem = L.ER.item() - np.exp(L.rf_log.item())
            assert abs(prem - I["premium_arith"]) < 1e-7


def test_calibration_matches_targets():
    sigma, phi = calibrate_to_data(0.95, sd_g=0.0147, autocorr_g=0.131)
    var_x = (phi * sigma) ** 2 / (1 - 0.95 ** 2)
    assert abs(np.sqrt(var_x + sigma ** 2) - 0.0147) < 1e-12
    assert abs(0.95 * var_x / (var_x + sigma ** 2) - 0.131) < 1e-12


def test_simulated_pricing_condition():
    """Monte Carlo check of the grid solution: average pricing error of the
    one-period Euler equation for the stock is close to zero."""
    from lrr import reference_params
    P = reference_params(psi=1.5, rho=0.95, sv=False)   # constant volatility for this check
    sol = solve(P)
    rng = np.random.default_rng(0)
    n = 400_000
    sd_x = P.phi * P.sigma / np.sqrt(1 - P.rho ** 2)
    x = rng.normal(0, sd_x, n)
    v = np.full(n, P.sigma ** 2)
    eta, e, u = rng.standard_normal((3, n))
    G = np.exp(P.mu + x + np.sqrt(v) * eta)
    Gd = np.exp(P.mu + P.lam * x + P.lam * np.sqrt(v) * eta + P.phi_d * np.sqrt(v) * u)
    x1 = P.rho * x + P.phi * np.sqrt(v) * e
    Z0 = sol._eval(sol.Z, x, v)
    Z1 = sol._eval(sol.Z, x1, v)
    th = P.theta()
    M = P.beta ** th * G ** (-P.gamma) * ((1 + Z1) / Z0) ** (th - 1)
    R = Gd * (1 + sol.pd(x1, v)) / sol.pd(x, v)
    assert abs(np.mean(M * R) - 1) < 0.01
    assert abs(np.mean(M * np.exp(sol.rf(x, v))) - 1) < 0.005


def test_persistence_matters_only_with_ez():
    from lrr import reference_params
    lo = {psi: solve(reference_params(psi=psi, rho=0.8, sv=False)).moments(T=200, n_paths=300)
          for psi in [None, 1.5]}
    hi = {psi: solve(reference_params(psi=psi, rho=0.98, sv=False)).moments(T=200, n_paths=300)
          for psi in [None, 1.5]}
    assert hi[1.5]["premium_arith"] > lo[1.5]["premium_arith"] + 0.004      # EZ: rises
    assert abs(hi[None]["premium_arith"] - lo[None]["premium_arith"]) < 0.002  # CRRA: flat


if __name__ == "__main__":
    for t in [test_reduces_to_iid_engine, test_calibration_matches_targets,
              test_simulated_pricing_condition, test_persistence_matters_only_with_ez]:
        t()
        print("PASS", t.__name__)
