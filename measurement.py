"""Measuring model consumption the way the data measure it (task: consistent timing).

BEA annual consumption is the AVERAGE flow over the calendar year, while stock and
T-bill returns run from December to December. Models describe point-in-time
consumption. To compare like with like we convert each simulated path of true
annual growth into the growth of year-average consumption.

Within year t, log consumption moves from c_{t-1} to c_t = c_{t-1} + g_t. Write
g_t = S_t + J_t: a smooth part S_t (drift + Brownian shocks spread evenly over the
year, within-year variance v_t) and a disaster jump J_t that hits at a uniform
random time tau_t. The year-average log level is c_{t-1} + I_t with

    I_t = S_t / 2 + B_t + (1 - tau_t) J_t,   B_t ~ N(0, v_t / 12)   (Brownian bridge)

so measured growth is   m_t = g_{t-1} + I_t - I_{t-1}.

For i.i.d. growth this gives Working's (1960) results: Var(m) = (2/3) Var(g) and a
first-order autocorrelation of 0.25, even though true growth is unpredictable.
Every model moment that is compared with consumption data uses m_t.

Timing conventions (data and models identical):
    same-year:  corr(excess return in year t, m_t)
    next-year:  corr(excess return in year t, m_{t+1})   <- used for gamma-needed
"""

from __future__ import annotations

import numpy as np

AVG_VAR_FACTOR = 2 / 3          # Var(measured) / Var(true) for i.i.d. growth
AVG_AUTOCORR = 0.25             # autocorrelation created by averaging alone


def true_sigma_iid(sd_measured: float) -> float:
    """Volatility of true i.i.d. growth that reproduces the measured volatility."""
    return sd_measured / np.sqrt(AVG_VAR_FACTOR)


def measured_growth(g: np.ndarray, smooth_var: np.ndarray | float, jump: np.ndarray | None = None,
                    seed: int = 11) -> np.ndarray:
    """Year-average consumption growth from true annual growth paths.

    g, jump: arrays (n_paths, T) of true log growth and its disaster component.
    smooth_var: within-year variance of the Brownian part (scalar or array like g).
    Returns m with the same shape; column 0 is NaN (needs the previous year).
    """
    rng = np.random.default_rng(seed)
    g = np.atleast_2d(g)
    J = np.zeros_like(g) if jump is None else np.atleast_2d(jump)
    S = g - J
    var = np.broadcast_to(smooth_var, g.shape)
    B = rng.standard_normal(g.shape) * np.sqrt(var / 12)
    tau = rng.random(g.shape)
    I = 0.5 * S + B + (1 - tau) * J
    m = np.full(g.shape, np.nan)
    m[:, 1:] = g[:, :-1] + I[:, 1:] - I[:, :-1]
    return m


def _corr(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    return np.corrcoef(a[ok], b[ok])[0, 1] if ok.sum() > 3 and np.std(a[ok]) > 0 and np.std(b[ok]) > 0 else np.nan


def path_stats(m: np.ndarray, excess: np.ndarray) -> dict:
    """Consumption-timing statistics for ONE path (or the data), identical definitions."""
    m, ex = np.asarray(m, float), np.asarray(excess, float)
    return {
        "sd_g": np.nanstd(m, ddof=1),
        "autocorr_g": _corr(m[1:], m[:-1]),
        "corr_same": _corr(ex, m),                  # return in t with growth in t
        "corr_next": _corr(ex[:-1], m[1:]),         # return in t with growth in t+1
        "corr_prev": _corr(ex[1:], m[:-1]),         # return in t with growth in t-1
    }


def model_timing_stats(m: np.ndarray, excess: np.ndarray, T: int = 78) -> dict:
    """Distribution of the timing statistics across simulated T-year samples.

    Returns medians plus the 5th/95th percentiles, so the data can be located in
    the model's finite-sample distribution.
    """
    stats = []
    for i in range(m.shape[0]):
        mi, ei = m[i, 1:T + 1], excess[i, 1:T + 1]
        stats.append(path_stats(mi, ei))
    keys = stats[0].keys()
    out = {}
    for k in keys:
        vals = np.array([s[k] for s in stats], float)
        out[k] = float(np.nanmedian(vals))
        out[k + "_p05"] = float(np.nanpercentile(vals, 5))
        out[k + "_p95"] = float(np.nanpercentile(vals, 95))
        out[k + "_draws"] = vals
    return out


def percentile_of(value: float, draws: np.ndarray) -> float:
    """Share of model samples below the data value (0.5 = typical; <0.025 or >0.975 = rejected)."""
    draws = draws[np.isfinite(draws)]
    return float((draws < value).mean())
