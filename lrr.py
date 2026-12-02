"""Long-run risk engine: models M4 and M5.

Consumption growth gets a small but persistent component x_t in its expected
value (Bansal and Yaron, 2004), optionally with stochastic volatility v_t:

    g_{t+1}   = mu + x_t + sqrt(v_t) * eta_{t+1}                  (consumption)
    x_{t+1}   = rho * x_t + phi * sqrt(v_t) * e_{t+1}               (persistent part)
    v_{t+1}   = sbar^2 + nu * (v_t - sbar^2) + sigma_w * w_{t+1}    (volatility)
    g_d,t+1   = mu_d + lam * x_t + lam * sqrt(v_t) * eta_{t+1}
                + phi_d * sqrt(v_t) * u_{t+1}                       (dividends)

    M4  CRRA        + persistent growth   (control case)
    M5  Epstein-Zin + persistent growth   (Bansal-Yaron)

Solution method (no log-linear approximation): the wealth-consumption ratio
Z(s) and price-dividend ratio V(s) are solved on a grid over the state
s = (x, v), with Gauss-Hermite quadrature for the shocks.

    Z(s)  = beta * ( E_s[ G^(1-gamma) (1 + Z(s'))^theta ] )^(1/theta)
    M     = beta^theta * G^(-gamma) * ((1 + Z(s')) / Z(s))^(theta - 1)
    Rf(s) = 1 / E_s[M]
    V(s)  = E_s[ M * G_d * (1 + V(s')) ]          (a linear system)

With rho = phi = 0 and no stochastic volatility this collapses to the i.i.d.
engine (checked in tests/test_lrr.py).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd
from numpy.polynomial.hermite_e import hermegauss
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.special import logsumexp

_EPS = 1e-6


@dataclass(frozen=True)
class LRRParams:
    beta: float = 0.98
    gamma: float = 10.0
    psi: float | None = 1.5          # None -> CRRA (psi = 1/gamma)
    mu: float = 0.0190               # mean log consumption growth
    sigma: float = 0.0136            # sbar: volatility of the i.i.d. shock
    rho: float = 0.95                # persistence of x
    phi: float = 0.125               # size of x shocks relative to sigma
    nu: float = 0.0                  # persistence of volatility (0 with sigma_w=0 -> constant vol)
    sigma_w: float = 0.0             # volatility-of-volatility (variance units)
    lam: float = 1.0                 # leverage of dividends on consumption
    mu_d: float | None = None        # mean log dividend growth; None -> mu
    phi_d: float = 0.0               # independent dividend noise (multiple of sqrt(v))

    @property
    def is_crra(self) -> bool:
        return self.psi is None

    @property
    def has_sv(self) -> bool:
        return self.sigma_w > 0

    def theta(self) -> float:
        if self.is_crra:
            return 1.0
        gamma = 1 + _EPS if abs(self.gamma - 1) < _EPS else self.gamma
        psi = 1 + _EPS if abs(self.psi - 1) < _EPS else self.psi
        return (1 - gamma) / (1 - 1 / psi)

    def label(self) -> str:
        return ("CRRA" if self.is_crra else "EZ") + " + long-run risk"


def calibrate_to_data(rho: float, sd_g: float = 0.0147, autocorr_g: float = 0.131) -> tuple[float, float]:
    """Choose (sigma, phi) so the model matches the data's volatility and
    first-order autocorrelation of annual consumption growth, for a given rho.

    With constant volatility: Var(g) = Var(x) + sigma^2 and
    Corr(g_t, g_{t+1}) = rho * Var(x) / Var(g).
    """
    var_g = sd_g ** 2
    var_x = autocorr_g * var_g / rho
    if var_x >= var_g:
        raise ValueError("autocorrelation too high for this rho")
    sigma = np.sqrt(var_g - var_x)
    phi = np.sqrt(var_x * (1 - rho ** 2)) / sigma
    return float(sigma), float(phi)


def calibrate_measured(rho: float, sd_m: float, autocorr_m: float) -> tuple[float, float]:
    """Choose (sigma, phi) so that YEAR-AVERAGE consumption growth (as BEA measures it)
    has volatility sd_m and first-order autocorrelation autocorr_m, for a given rho.

    With g_t = mu + x_{t-1} + sigma*eta_t and measured growth m_t (measurement.py),
    Var(m)      = Vx (1 + rho)/2 + sigma^2 * 2/3
    Cov(m, m-1) = Vx (1 + rho)^2 / 4 + sigma^2 / 6
    Averaging alone gives autocorrelation 0.25, so targets below 0.25 leave no room
    for a persistent component (Vx would be negative).
    """
    S = sd_m ** 2
    A = np.array([[(1 + rho) / 2, 2 / 3], [(1 + rho) ** 2 / 4, 1 / 6]])
    Vx, s2 = np.linalg.solve(A, np.array([S, autocorr_m * S]))
    if Vx < 0 or s2 <= 0:
        raise ValueError(f"measured autocorrelation {autocorr_m:.2f} is below what averaging "
                         f"alone produces for rho={rho}; no room for a persistent component")
    sigma = float(np.sqrt(s2))
    phi = float(np.sqrt(Vx * (1 - rho ** 2)) / sigma)
    return sigma, phi



# Grid + quadrature
def _grids(P: LRRParams, n_x: int, n_v: int):
    vbar = P.sigma ** 2
    if P.has_sv:
        sd_v = P.sigma_w / np.sqrt(1 - P.nu ** 2)
        v_grid = np.linspace(max(vbar - 3 * sd_v, vbar * 0.05), vbar + 3 * sd_v, n_v)
    else:
        v_grid = np.array([vbar])
    v_hi = v_grid.max()
    sd_x = P.phi * np.sqrt(v_hi) / np.sqrt(max(1 - P.rho ** 2, 1e-8))
    x_grid = np.linspace(-4 * sd_x, 4 * sd_x, n_x) if sd_x > 0 else np.array([0.0])
    return x_grid, v_grid


def _interp_weights(points: np.ndarray, grid: np.ndarray):
    """Linear interpolation (with clipping): indices lo, hi and weight on hi."""
    if grid.size == 1:
        z = np.zeros(points.shape, dtype=int)
        return z, z, np.zeros(points.shape)
    p = np.clip(points, grid[0], grid[-1])
    hi = np.clip(np.searchsorted(grid, p), 1, grid.size - 1)
    lo = hi - 1
    w = (p - grid[lo]) / (grid[hi] - grid[lo])
    return lo, hi, w


@dataclass
class LRRSolution:
    params: LRRParams
    x_grid: np.ndarray
    v_grid: np.ndarray
    Z: np.ndarray          # wealth-consumption ratio, shape (n_x, n_v)
    V: np.ndarray          # price-dividend ratio
    rf_log: np.ndarray     # log risk-free rate
    ER: np.ndarray         # conditional expected gross stock return
    ERw: np.ndarray        # conditional expected gross wealth return
    valid: bool
    converged: bool = True     # fixed point for Z reached the tolerance
    iterations: int = 0        # iterations used for Z
    last_step: float = 0.0     # max |change in ln Z| at the final iteration

    # --- evaluate solution off-grid -------------------------------------
    def _eval(self, arr: np.ndarray, x: np.ndarray, v: np.ndarray) -> np.ndarray:
        xl, xh, wx = _interp_weights(np.asarray(x), self.x_grid)
        vl, vh, wv = _interp_weights(np.asarray(v), self.v_grid)
        return ((1 - wx) * (1 - wv) * arr[xl, vl] + wx * (1 - wv) * arr[xh, vl]
                + (1 - wx) * wv * arr[xl, vh] + wx * wv * arr[xh, vh])

    def pd(self, x, v):
        return self._eval(self.V, x, v)

    def rf(self, x, v):
        return self._eval(self.rf_log, x, v)

    def expected_premium(self, x, v):
        """Conditional expected arithmetic premium E_t[R] - Rf_t."""
        return self._eval(self.ER, x, v) - np.exp(self._eval(self.rf_log, x, v))

    # --- simulation -------------------------------------------------------
    def simulate(self, T: int, n_paths: int = 1, seed: int = 0, burn: int = 200) -> dict:
        """Simulate annual data. Returns arrays of shape (n_paths, T)."""
        P = self.params
        rng = np.random.default_rng(seed)
        vbar = P.sigma ** 2
        x = np.zeros(n_paths)
        v = np.full(n_paths, vbar)
        out = {k: np.empty((n_paths, T)) for k in
               ["g", "g_d", "x", "v", "rf_log", "r_log", "excess_log", "pd", "exp_premium"]}
        vmin, vmax = self.v_grid[0], self.v_grid[-1]
        for t in range(-burn, T):
            eta, e, w, u = rng.standard_normal((4, n_paths))
            sv = np.sqrt(v)
            pd_now = self.pd(x, v)
            rf_now = self.rf(x, v)
            prem_now = self.expected_premium(x, v)
            g = P.mu + x + sv * eta
            mu_d = P.mu if P.mu_d is None else P.mu_d
            g_d = mu_d + P.lam * x + P.lam * sv * eta + P.phi_d * sv * u
            x_new = P.rho * x + P.phi * sv * e
            v_new = np.clip(vbar + P.nu * (v - vbar) + P.sigma_w * w, vmin, vmax) if P.has_sv else v
            pd_next = self.pd(x_new, v_new)
            r = g_d + np.log1p(pd_next) - np.log(pd_now)
            if t >= 0:
                out["g"][:, t], out["g_d"][:, t] = g, g_d
                out["x"][:, t], out["v"][:, t] = x, v
                out["rf_log"][:, t], out["r_log"][:, t] = rf_now, r
                out["excess_log"][:, t] = r - rf_now
                out["pd"][:, t], out["exp_premium"][:, t] = pd_now, prem_now
            x, v = x_new, v_new
        return out

    def moments(self, T: int = 300, n_paths: int = 500, seed: int = 0) -> dict:
        """Population moments from many simulated paths (same keys as iid_models.solve)."""
        sim = self.simulate(T, n_paths, seed)
        s = {k: a.ravel() for k, a in sim.items()}
        g, ex = s["g"], s["excess_log"]
        ac = float(np.mean([np.corrcoef(p[1:], p[:-1])[0, 1] for p in sim["g"]]))
        return {
            "model": self.params.label(),
            "beta": self.params.beta, "gamma": self.params.gamma,
            "psi": (1 / self.params.gamma) if self.params.is_crra else self.params.psi,
            "theta": self.params.theta(), "rho": self.params.rho, "phi": self.params.phi,
            "lam": self.params.lam,
            "mean_g": g.mean(), "sd_g": g.std(), "autocorr_g": ac,
            "rf_log": s["rf_log"].mean(), "sd_rf": s["rf_log"].std(),
            "mean_r": s["r_log"].mean(), "sd_r": s["r_log"].std(),
            "mean_excess": ex.mean(), "sd_excess": ex.std(),
            "premium_arith": s["exp_premium"].mean(), "sd_exp_premium": s["exp_premium"].std(),
            "sharpe": float(np.mean(np.exp(s["r_log"]) - np.exp(s["rf_log"]))
                            / np.std(np.exp(s["r_log"]) - np.exp(s["rf_log"]))),
            "pd_ratio": s["pd"].mean(), "sd_pd": s["pd"].std(),
            "corr_g_excess": np.corrcoef(g, ex)[0, 1],
            "valid": self.valid,
        }


def solve(P: LRRParams, n_x: int = 41, n_v: int = 9, n_e: int = 9, n_w: int = 7,
          tol: float = 1e-10, max_iter: int = 20_000) -> LRRSolution:
    th, gam = P.theta(), P.gamma
    mu_d = P.mu if P.mu_d is None else P.mu_d
    x_grid, v_grid = _grids(P, n_x, n_v)
    nx, nv = x_grid.size, v_grid.size
    X, Vv = np.meshgrid(x_grid, v_grid, indexing="ij")
    xs, vs = X.ravel(), Vv.ravel()
    n = xs.size

    # quadrature nodes for (e, w)
    ne = n_e if P.phi > 0 else 1
    e_nodes, e_w = hermegauss(ne) if ne > 1 else (np.array([0.0]), np.array([1.0]))
    e_w = e_w / e_w.sum()
    nw = n_w if P.has_sv else 1
    w_nodes, w_w = hermegauss(nw) if nw > 1 else (np.array([0.0]), np.array([1.0]))
    w_w = w_w / w_w.sum()
    E, W = np.meshgrid(e_nodes, w_nodes, indexing="ij")
    qw = np.outer(e_w, w_w).ravel()
    E, W = E.ravel(), W.ravel()
    nq = qw.size
    log_qw = np.log(qw)

    # next-period states for every (state, node) pair, and interpolation matrix
    vbar = P.sigma ** 2
    x_next = P.rho * xs[:, None] + P.phi * np.sqrt(vs)[:, None] * E[None, :]
    v_next = (vbar + P.nu * (vs[:, None] - vbar) + P.sigma_w * W[None, :]) if P.has_sv \
        else np.repeat(vs[:, None], nq, axis=1)
    xl, xh, wx = _interp_weights(x_next.ravel(), x_grid)
    vl, vh, wv = _interp_weights(v_next.ravel(), v_grid)
    rows = np.repeat(np.arange(n * nq), 4)
    cols = np.stack([xl * nv + vl, xh * nv + vl, xl * nv + vh, xh * nv + vh], 1).ravel()
    vals = np.stack([(1 - wx) * (1 - wv), wx * (1 - wv), (1 - wx) * wv, wx * wv], 1).ravel()
    Tm = sparse.csr_matrix((vals, (rows, cols)), shape=(n * nq, n))

    # --- wealth-consumption ratio Z (fixed point, log domain) ------------
    a = (1 - gam) * (P.mu + xs) + 0.5 * (1 - gam) ** 2 * vs      # ln E[G^(1-gamma) | s]
    lnZ = np.full(n, np.log(30.0))
    valid, converged, it, step = True, False, 0, np.inf
    for it in range(1, max_iter + 1):
        L_next = (Tm @ np.log1p(np.exp(lnZ))).reshape(n, nq)    # ln(1 + Z(s'))
        new = np.log(P.beta) + (a + logsumexp(th * L_next + log_qw, axis=1)) / th
        if not np.all(np.isfinite(new)) or new.max() > np.log(1e6):
            valid = False
            break
        step = float(np.max(np.abs(new - lnZ)))
        lnZ = new
        if step < tol:
            converged = True
            break
    if not converged:
        valid = False
    Z = np.exp(lnZ)
    L_next = (Tm @ np.log1p(Z)).reshape(n, nq)

    # --- risk-free rate ---------------------------------------------------
    lnEM = (th * np.log(P.beta) + (1 - th) * lnZ - gam * (P.mu + xs) + 0.5 * gam ** 2 * vs
            + logsumexp((th - 1) * L_next + log_qw, axis=1))
    rf_log = -lnEM

    # --- price-dividend ratio: V = c0 + B V (linear) ----------------------
    ln_fac = (th * np.log(P.beta) + (1 - th) * lnZ - gam * (P.mu + xs) + mu_d + P.lam * xs
              + 0.5 * (P.lam - gam) ** 2 * vs + 0.5 * P.phi_d ** 2 * vs)
    Cq = np.exp(ln_fac[:, None] + (th - 1) * L_next + log_qw[None, :])   # (n, nq)
    c0 = Cq.sum(axis=1)
    B = sparse.csr_matrix(Tm.multiply(Cq.reshape(-1, 1)))
    B = sparse.csr_matrix((B.data, B.indices, B.indptr), shape=(n * nq, n))
    # sum rows over nodes: B_state = S @ B where S aggregates (state, node) rows
    S = sparse.kron(sparse.identity(n), np.ones((1, nq)), format="csr")
    Bs = (S @ B).tocsc()
    try:
        Vflat = spsolve(sparse.identity(n, format="csc") - Bs, c0)
    except Exception:
        Vflat = np.full(n, np.inf)
    if not np.all(np.isfinite(Vflat)) or np.any(Vflat <= 0):
        valid = False
        Vflat = np.where(np.isfinite(Vflat) & (Vflat > 0), Vflat, np.nan)

    # --- conditional expected returns ------------------------------------
    EV_next = (Tm @ np.nan_to_num(Vflat)).reshape(n, nq) @ qw
    ER = np.exp(mu_d + P.lam * xs + 0.5 * (P.lam ** 2 + P.phi_d ** 2) * vs) * (1 + EV_next) / Vflat
    EZ_next = (Tm @ Z).reshape(n, nq) @ qw
    ERw = np.exp(P.mu + xs + 0.5 * vs) * (1 + EZ_next) / Z

    shape = (nx, nv)
    return LRRSolution(P, x_grid, v_grid, Z.reshape(shape), Vflat.reshape(shape),
                       rf_log.reshape(shape), ER.reshape(shape), ERw.reshape(shape), valid,
                       converged, it, step)


def euler_errors(sol: LRRSolution, n_e: int = 15, n_w: int = 9) -> dict:
    """Pricing errors OFF the solution grid (midpoints between grid nodes), using a
    finer quadrature than the solver: E_s[M R_w] - 1, E_s[M R_d] - 1, E_s[M] Rf(s) - 1.
    Small values mean interpolation and quadrature error do not matter."""
    P = sol.params
    th, gam = P.theta(), P.gamma
    mu_d = P.mu if P.mu_d is None else P.mu_d
    xg, vg = sol.x_grid, sol.v_grid
    xm = 0.5 * (xg[1:] + xg[:-1]) if xg.size > 1 else xg
    vm = 0.5 * (vg[1:] + vg[:-1]) if vg.size > 1 else vg
    X, Vv = np.meshgrid(xm, vm, indexing="ij")
    xs, vs = X.ravel(), Vv.ravel()
    en, ew = hermegauss(n_e); ew = ew / ew.sum()
    if P.has_sv:
        wn, ww = hermegauss(n_w); ww = ww / ww.sum()
    else:
        wn, ww = np.array([0.0]), np.array([1.0])
    E_, W_ = np.meshgrid(en, wn, indexing="ij")
    qw = np.outer(ew, ww).ravel(); E_, W_ = E_.ravel(), W_.ravel()
    vbar = P.sigma ** 2
    xn = P.rho * xs[:, None] + P.phi * np.sqrt(vs)[:, None] * E_[None, :]
    vn = np.clip(vbar + P.nu * (vs[:, None] - vbar) + P.sigma_w * W_[None, :], vg[0], vg[-1]) \
        if P.has_sv else np.repeat(vs[:, None], qw.size, axis=1)
    Z0, V0 = sol._eval(sol.Z, xs, vs), sol._eval(sol.V, xs, vs)
    Z1 = sol._eval(sol.Z, xn.ravel(), vn.ravel()).reshape(xn.shape)
    V1 = sol._eval(sol.V, xn.ravel(), vn.ravel()).reshape(xn.shape)
    rf = sol._eval(sol.rf_log, xs, vs)
    # wealth claim: E[M R_w] = beta^th Z0^-th E[G^(1-gam)] E_q[(1+Z1)^th]
    lw = (th * np.log(P.beta) - th * np.log(Z0) + (1 - gam) * (P.mu + xs)
          + 0.5 * (1 - gam) ** 2 * vs)
    err_w = np.exp(lw) * ((1 + Z1) ** th @ qw) - 1
    # stock: E[M R_d]
    ld = (th * np.log(P.beta) + (1 - th) * np.log(Z0) - gam * (P.mu + xs) + mu_d + P.lam * xs
          + 0.5 * (P.lam - gam) ** 2 * vs + 0.5 * P.phi_d ** 2 * vs)
    err_d = np.exp(ld) * (((1 + Z1) ** (th - 1) * (1 + V1)) @ qw) / V0 - 1
    # bond: E[M] Rf
    lm = th * np.log(P.beta) + (1 - th) * np.log(Z0) - gam * (P.mu + xs) + 0.5 * gam ** 2 * vs
    err_f = np.exp(lm) * ((1 + Z1) ** (th - 1) @ qw) * np.exp(rf) - 1
    # "interior": states within 2 stationary s.d. of the centre (where the economy spends ~95%
    # of its time); errors at the outer edge come from truncating the grid.
    sd_x = P.phi * P.sigma / np.sqrt(max(1 - P.rho ** 2, 1e-8))
    sd_v = P.sigma_w / np.sqrt(1 - P.nu ** 2) if P.has_sv else 0.0
    inner = (np.abs(xs) <= 2 * sd_x + 1e-12) & (np.abs(vs - vbar) <= 2 * sd_v + 1e-12)
    out = {}
    for nm, e in [("wealth", err_w), ("stock", err_d), ("bond", err_f)]:
        out[f"max_err_{nm}"] = float(np.max(np.abs(e)))
        out[f"interior_err_{nm}"] = float(np.max(np.abs(e[inner]))) if inner.any() else np.nan
    return out


@lru_cache(maxsize=64)
def solve_cached(P: LRRParams) -> LRRSolution:
    return solve(P)


SD_MEASURED = 0.0147          # volatility of year-average consumption growth, 1948-2025
AC_TARGET = 0.47              # its autocorrelation 1948-2019 (2020-21 crash/rebound excluded;
                              # the full-sample 0.13 is below the 0.25 floor from averaging)


def reference_params(psi: float | None = 1.5, rho: float = 0.95, gamma: float = 10.0,
                     lam: float = 3.0, sv: bool = True, autocorr: float = AC_TARGET,
                     beta: float = 0.98) -> LRRParams:
    """Data-disciplined calibration: sigma and phi make year-average consumption match the
    data's volatility and autocorrelation; volatility persistence follows Bansal-Yaron
    (annualized)."""
    sigma, phi = calibrate_measured(rho, SD_MEASURED, autocorr)
    vbar = sigma ** 2
    return LRRParams(beta=beta, gamma=gamma, psi=psi, sigma=sigma, rho=rho, phi=phi, lam=lam,
                     phi_d=4.5 if lam > 1 else 0.0,
                     nu=0.85 if sv else 0.0, sigma_w=0.5 * vbar if sv else 0.0)


SPECS = {
    "M4": reference_params(psi=None),
    "M5": reference_params(psi=1.5),
}


if __name__ == "__main__":
    rows = {}
    for name, P in SPECS.items():
        sol = solve(P)
        rows[name] = sol.moments()
    df = pd.DataFrame(rows).T
    cols = ["model", "rf_log", "sd_rf", "mean_excess", "premium_arith", "sd_r",
            "pd_ratio", "sd_pd", "autocorr_g", "valid"]
    with pd.option_context("display.float_format", "{:.4f}".format, "display.width", 160):
        print(df[cols])
