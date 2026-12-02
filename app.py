"""MEAP interactive model explorer.

    streamlit run app.py

Each tab: controls on the left (slider + exact value box), chart on the right,
legend along the bottom. All numbers come from the same model code as main.py.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import experiments as E
import iid_models as iid
import lrr
from data import build_annual_table
from predict import PREDICTORS, prediction_table, run_regressions, model_regressions

st.set_page_config(page_title="MEAP · Equilibrium Asset Pricing", layout="wide")

DATA = E.DATA
DATA_PREM_LNER = E.data_premium_lnER()
COLORS = {"data": "#111111", "crra": "#c0392b", "ez": "#1f6fb2", "alt": "#7f8c8d",
          "dis": "#d68910", "lrr": "#7d3c98"}


def _metric_kwargs() -> dict:
    """Hide the up/down arrow on reference labels (Streamlit >= 1.5x supports delta_arrow)."""
    import inspect
    return {"delta_arrow": "off"} if "delta_arrow" in inspect.signature(st.metric).parameters else {}


REF = {"delta_color": "off", **_metric_kwargs()}



# UI helpers
def _grid(segments) -> list[float]:
    vals = set()
    for a, b, step in segments:
        n = int(round((b - a) / step))
        vals.update(round(a + i * step, 6) for i in range(n + 1))
    return sorted(vals)


def control(label: str, key: str, lo: float, hi: float, default: float, step: float,
            fmt: str = "%.2f", help: str | None = None,
            cap: float | None = None, tail_step: float | None = None) -> float:
    """Slider and exact-value box that stay in sync.

    With `cap` (the plausible bound used in the fits, e.g. γ ≤ 10) the slider runs lo..cap in
    steps of `step` and cap..hi in steps of `tail_step`. Every step gets the same width on the
    track, so a coarser tail squeezes the implausible range and gives the plausible range more
    room. A bar under the slider shows where the cap sits. The value box stays exact.
    """
    sk, nk = f"{key}__s", f"{key}__n"
    if key not in st.session_state:
        st.session_state[key] = float(default)
    v = float(st.session_state[key])
    opts = _grid([(lo, cap, step), (cap, hi, tail_step or step)]) if cap is not None else None
    if opts:
        st.session_state[sk] = min(opts, key=lambda o: abs(o - v))
    else:
        st.session_state[sk] = float(np.clip(lo + round((v - lo) / step) * step, lo, hi))
    st.session_state[nk] = v

    def sync(src: str):
        st.session_state[key] = float(st.session_state[src])

    c1, c2 = st.columns([3, 1.25], vertical_alignment="bottom")
    if opts:
        c1.select_slider(label, options=opts, key=sk, format_func=lambda x: f"{x:g}",
                         on_change=sync, args=(sk,), help=help)
    else:
        c1.slider(label, min_value=float(lo), max_value=float(hi), step=float(step), key=sk,
                  on_change=sync, args=(sk,), help=help)
    c2.number_input(label, min_value=float(lo), max_value=float(hi), step=float(step), key=nk,
                    on_change=sync, args=(nk,), format=fmt, label_visibility="collapsed")
    if opts:
        w = 100 * opts.index(round(cap, 6)) / (len(opts) - 1)
        sym = label.split()[-1]
        squeezed = ", compressed" if tail_step and tail_step > step else ""
        over = " · <b style='color:#d35400'>mechanism only</b>" if v > cap + 1e-9 else ""
        b1, _ = st.columns([3, 1.25])
        b1.markdown(
            f"<div style='margin:-0.6rem 0 0.7rem 0'>"
            f"<div style='display:flex;height:6px;border-radius:3px;overflow:hidden'>"
            f"<div style='width:{w:.1f}%;background:#27ae60'></div>"
            f"<div style='flex:1;background:rgba(127,140,141,0.35)'></div></div>"
            f"<div style='display:flex;font-size:0.72rem;opacity:0.85;margin-top:2px'>"
            f"<span style='width:{w:.1f}%'>{sym} ≤ {cap:g}: plausible</span>"
            f"<span>{sym} > {cap:g}{squeezed}{over}</span></div></div>",
            unsafe_allow_html=True)
    return v


def style(fig: go.Figure, x: str, y: str, height: int = 520, xpct=False, ypct=False) -> go.Figure:
    fig.update_layout(
        template="plotly_white", height=height, margin=dict(l=10, r=10, t=30, b=10),
        xaxis_title=x, yaxis_title=y,
        legend=dict(orientation="h", yanchor="top", y=-0.16, xanchor="center", x=0.5),
        hovermode="closest",
    )
    if xpct:
        fig.update_xaxes(tickformat=".0%")
    if ypct:
        fig.update_yaxes(tickformat=".1%")
    return fig


def stretch_gamma(g, cap: float = 10.0, lo: float = 1.0, hi: float = 150.0, share: float = 0.55):
    """Piecewise-linear axis: lo..cap fills `share` of the axis, cap..hi the rest."""
    g = np.asarray(g, dtype=float)
    return np.where(g <= cap, share * (g - lo) / (cap - lo),
                    share + (1 - share) * (g - cap) / (hi - cap))


def pct(x: float, d: int = 2) -> str:
    return "–" if x is None or not np.isfinite(x) else f"{x:.{d}%}"



# Cached computations
@st.cache_data(show_spinner=False)
def frontier(beta: float, mu: float, sigma: float) -> pd.DataFrame:
    P = iid.Params(beta=beta, mu=mu, sigma=sigma)
    return E.e1_tradeoff(gammas=np.arange(1, 150.5, 0.5), P=P)


def make_lrr(gamma, psi, beta, rho, lam, sv, autocorr=lrr.AC_TARGET) -> lrr.LRRParams:
    """sigma and phi chosen so YEAR-AVERAGE consumption matches the data's volatility and
    autocorrelation (see measurement.py)."""
    if rho <= 0:
        sigma, phi = iid.Params().sigma, 0.0
    else:
        sigma, phi = lrr.calibrate_measured(rho, lrr.SD_MEASURED, autocorr)
    vbar = sigma ** 2
    return lrr.LRRParams(beta=beta, gamma=gamma, psi=psi, sigma=sigma, rho=rho, phi=phi,
                         lam=lam, phi_d=4.5 if lam > 1 else 0.0,
                         nu=0.85 if (sv and rho > 0) else 0.0,
                         sigma_w=0.5 * vbar if (sv and rho > 0) else 0.0)


@st.cache_data(show_spinner="Solving the long-run-risk model…")
def lrr_moments(gamma, psi, beta, rho, lam, sv, autocorr=lrr.AC_TARGET) -> dict:
    sol = lrr.solve(make_lrr(gamma, psi, beta, rho, lam, sv, autocorr))
    if not sol.valid:
        return {"valid": False}
    return sol.moments(T=200, n_paths=250)


@st.cache_data(show_spinner="Solving across persistence levels…")
def persistence_sweep(gamma, psi, beta, lam, sv, autocorr) -> pd.DataFrame:
    rows = []
    for rho in [0.0, 0.5, 0.7, 0.8, 0.9, 0.95, 0.975, 0.99]:
        for name, ps in [("CRRA", None), ("Epstein–Zin", psi)]:
            m = lrr_moments(gamma, ps, beta, rho, lam, sv, autocorr)
            rows.append({"rho": rho, "pref": name, **{k: m.get(k, np.nan) for k in
                         ["mean_excess", "premium_arith", "rf_log", "sd_pd", "pd_ratio"]}})
    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False)
def lrr_path(gamma, psi, beta, rho, lam, sv, seed: int, T: int = 78) -> dict:
    sol = lrr.solve(make_lrr(gamma, psi, beta, rho, lam, sv))
    return sol.simulate(T, 1, seed) if sol.valid else {}


@st.cache_data(show_spinner=False)
def disaster_grid(gamma, psi, beta, lam) -> pd.DataFrame:
    P = iid.Params(beta=beta)
    return E.e6_disasters(ps=np.linspace(0, 0.06, 31), bs=np.linspace(0.02, 0.50, 49),
                          gamma=gamma, psi=psi, lam=lam, P=P)


@st.cache_resource(show_spinner="Fitting all six models (first run only, about 2 minutes)…")
def fits():
    import calibrate as C
    f = C.load_or_fit()
    return f, C.fit_table(f), C.timing_percentiles(f)


def fit_button(model: str, mapping: dict, key: str, extra: dict | None = None):
    """Button that sets this tab's controls to the model's best plausible fit (calibrate.py)."""
    P = fits()[0][model]["params"]
    vals = {k: float(np.atleast_1d(getattr(P, a))[0]) for a, k in mapping.items()
            if getattr(P, a, None) is not None}

    def apply():
        st.session_state.update(vals)
        st.session_state.update(extra or {})

    st.button(f"Load {model} fitted values", key=f"fit_{key}", on_click=apply,
              help="Best plausible fit from calibrate.py: γ ≤ 10 and β ≤ 1 chosen to match the mean "
                   "risk-free rate and premium. Disaster models are fitted on disaster-free samples.")
    parts = [f"γ = {P.gamma:.2f}", f"β = {P.beta:.3f}"] + ([f"ψ = {P.psi:g}"] if P.psi else [])
    st.caption(f"{model} fit: " + ", ".join(parts))


@st.cache_data(show_spinner=False)
def annual() -> pd.DataFrame:
    return build_annual_table()


@st.cache_data(show_spinner=False)
def regressions() -> pd.DataFrame:
    return run_regressions()


@st.cache_data(show_spinner="Simulating 500 model histories…")
def model_regs(k: int) -> pd.DataFrame:
    return model_regressions(lrr.solve(lrr.SPECS["M5"]), k=k)



# Header
st.title("Macroeconomics and Equilibrium Asset Pricing")
st.caption("QFIN 602 · Group 2 · Can consumption risk explain a 7% equity premium and a 0.8% "
           "risk-free rate? U.S. data 1948–2025, real, annual.")
h = st.columns(5)
h[0].metric("Consumption growth", pct(DATA["mean_g"]), f"volatility {pct(DATA['sd_g'])}",
            **REF)
h[1].metric("Equity premium (log)", pct(DATA["mean_excess"]), f"volatility {pct(DATA['sd_excess'], 1)}",
            **REF)
h[2].metric("Risk-free rate (log)", pct(DATA["mean_rf"]), f"volatility {pct(DATA['sd_rf'])}",
            **REF)
h[3].metric("Price–dividend ratio", f"{DATA['mean_pd']:.1f}", f"volatility {DATA['sd_pd']:.1f}",
            **REF)
h[4].metric("Market Sharpe ratio", f"{DATA['sharpe_simple']:.2f}", "simple returns", **REF)

tabs = st.tabs(["① Risk-aversion trade-off", "② Model ladder", "③ Epstein–Zin & disasters",
                "④ Long-run risk", "⑤ Expected returns today"])



# Tab 1: trade-off (M0)
with tabs[0]:
    left, right = st.columns([1, 2.1], gap="large")
    with left:
        st.subheader("CRRA baseline (M0)")
        gamma = control("Risk aversion γ", "t1_gamma", 1.0, 150.0, 10.0, 0.25, "%.2f",
                        cap=10.0, tail_step=5.0)
        beta = control("Patience β", "t1_beta", 0.90, 2.40, 0.98, 0.0025, "%.4f",
                       help="Values above 1 mean the future is valued more than the present.",
                       cap=1.0, tail_step=0.05)
        with st.expander("Consumption inputs (from data)"):
            mu = control("Mean growth μ", "t1_mu", 0.0, 0.05, float(DATA["mean_g"]), 0.0005, "%.4f")
            sigma = control("Volatility σ (true)", "t1_sigma", 0.005, 0.06, float(iid.Params().sigma),
                            0.0005, "%.4f",
                            help="Measured 1.47% is year-average consumption; true σ = 1.47% × √(3/2) = 1.80%.")
        fit_button("M0", {"gamma": "t1_gamma", "beta": "t1_beta", "mu": "t1_mu", "sigma": "t1_sigma"},
                   key="t1")
        view = st.radio("View", ["Trade-off curve", "Against risk aversion", "Covariance and prices"],
                        key="t1_view")
        if view == "Against risk aversion":
            stretch = st.toggle("Stretch γ ≤ 10 on the axis (same scale as the slider)", value=True,
                                key="t1_stretch")
        st.latex(r"\ln R_f = -\ln\beta + \gamma\mu - \tfrac12\gamma^2\sigma^2")
        st.latex(r"\ln E[R]-\ln R_f = \gamma\,\mathrm{cov}(g, r)")

    P = iid.Params(beta=beta, gamma=gamma, mu=mu, sigma=sigma)
    s = iid.solve(P)
    fr = frontier(beta, mu, sigma)
    prem_stock_now = gamma * DATA["cov_g_excess"]
    beta_need = iid.beta_for_rf(DATA["mean_rf"], P)

    with right:
        fig = go.Figure()
        if view == "Trade-off curve":
            ok_, hi_ = fr[fr["gamma"] <= 10], fr[fr["gamma"] >= 10]
            fig.add_scatter(x=ok_["rf_log"], y=ok_["premium_stock"], mode="lines",
                            name="Stock market, γ ≤ 10 (plausible)",
                            line=dict(color=COLORS["crra"], width=5),
                            customdata=ok_["gamma"], hovertemplate="γ=%{customdata}<br>Rf=%{x:.1%}<br>premium=%{y:.2%}")
            fig.add_scatter(x=hi_["rf_log"], y=hi_["premium_stock"], mode="lines",
                            name="Stock market, γ > 10 (outside plausible range)",
                            line=dict(color=COLORS["crra"], width=2, dash="dot"), opacity=0.6,
                            customdata=hi_["gamma"], hovertemplate="γ=%{customdata}<br>Rf=%{x:.1%}<br>premium=%{y:.2%}")
            fig.add_scatter(x=fr["rf_log"], y=fr["premium_claim"], mode="lines",
                            name="Claim to consumption (eq. 8)",
                            line=dict(color=COLORS["alt"], dash="dash"),
                            customdata=fr["gamma"], hovertemplate="γ=%{customdata}<br>Rf=%{x:.1%}<br>premium=%{y:.2%}")
            fig.add_scatter(x=[s["rf_log"]], y=[prem_stock_now], mode="markers+text",
                            name=f"Model at γ = {gamma:g}", text=[f"γ={gamma:g}"], textposition="top right",
                            marker=dict(size=14, color=COLORS["crra"], line=dict(color="white", width=2)))
            fig.add_scatter(x=[DATA["mean_rf"]], y=[DATA_PREM_LNER], mode="markers",
                            name="U.S. data 1948–2025", marker=dict(symbol="star", size=20, color=COLORS["data"]))
            if beta > 1:
                fig.add_annotation(xref="paper", yref="paper", x=0.01, y=0.99, showarrow=False,
                                   text="β > 1: the whole curve uses implausible patience",
                                   font=dict(color="#d35400"))
            style(fig, "Risk-free rate (log)", "Equity premium, ln E[R] − ln Rf", xpct=True, ypct=True)
        elif view == "Covariance and prices":
            cv = E.e4_covariance(exposures=np.linspace(-3, 8, 45), gamma=gamma, P=P)
            fig.add_scatter(x=cv["cov_g"], y=cv["premium_log"], name="Risk premium, ln E[R] − ln Rf",
                            line=dict(color=COLORS["crra"], width=3))
            fig.add_scatter(x=cv["cov_g"], y=cv["price"], name="Price of a payoff with expected value $1",
                            line=dict(color=COLORS["ez"], width=3), yaxis="y2")
            fig.update_layout(yaxis2=dict(overlaying="y", side="right", title="Price", showgrid=False))
            fig.add_vline(x=0, line=dict(color=COLORS["alt"], width=1),
                          annotation_text="risk-free: zero covariance")
            style(fig, "Covariance of the payoff with consumption growth", "Risk premium", ypct=True)
        else:
            gmax = float(fr["gamma"].max())
            X = (lambda g: stretch_gamma(g, hi=gmax)) if stretch else (lambda g: np.asarray(g, float))
            hov = "γ=%{customdata}<br>%{y:.2%}<extra></extra>"
            fig.add_scatter(x=X(fr["gamma"]), y=fr["rf_log"], name="Model risk-free rate",
                            line=dict(color=COLORS["ez"], width=3), customdata=fr["gamma"],
                            hovertemplate=hov)
            fig.add_scatter(x=X(fr["gamma"]), y=fr["premium_stock"], name="Model equity premium",
                            line=dict(color=COLORS["crra"], width=3), customdata=fr["gamma"],
                            hovertemplate=hov)
            fig.add_hline(y=DATA["mean_rf"], line=dict(color=COLORS["ez"], dash="dot"),
                          annotation_text="data Rf", annotation_position="bottom right")
            fig.add_hline(y=DATA_PREM_LNER, line=dict(color=COLORS["crra"], dash="dot"),
                          annotation_text="data premium", annotation_position="top left")
            fig.add_vrect(x0=float(X(10.0)), x1=float(X(gmax)), fillcolor=COLORS["alt"], opacity=0.12,
                          line_width=0, layer="below",
                          annotation_text="γ > 10: outside plausible range (mechanism only)"
                                          + (", axis compressed" if stretch else ""),
                          annotation_position="top left")
            fig.add_vline(x=float(X(gamma)), line=dict(color=COLORS["data"], width=1))
            if stretch:
                ticks = [1, 2, 4, 6, 8, 10, 30, 59, 90, 118, gmax]
                fig.update_xaxes(tickvals=X(ticks), ticktext=[f"{t:g}" for t in ticks])
            style(fig, "Risk aversion γ", "Annual rate", ypct=True)
        st.plotly_chart(fig, width="stretch")
        m = st.columns(4)
        m[0].metric("Model risk-free rate", pct(s["rf_log"]), f"data {pct(DATA['mean_rf'])}", **REF)
        m[1].metric("Model premium (stock)", pct(prem_stock_now), f"data {pct(DATA_PREM_LNER)}", **REF)
        m[2].metric("β needed for data Rf", f"{beta_need:.3f}", "plausible only if < 1", **REF)
        m[3].metric("SDF volatility σ(M)/E(M)", f"{s['sdf_vol']:.2f}",
                    f"must exceed Sharpe {DATA['sharpe_simple']:.2f}", **REF)
        if view == "Covariance and prices":
            st.info("Every payoff here has the same expected value ($1). The ones that pay more when "
                    "consumption is high (positive covariance) pay off when an extra dollar is worth "
                    "least, so investors pay less for them today and earn a higher expected return.")
        else:
            st.info("One dial, two targets. Raising γ lifts the premium, but the risk-free rate first "
                    "climbs (people want to borrow against a richer future) to a peak near γ ≈ 59, then "
                    "falls as precautionary saving takes over. It only returns to the data near γ ≈ 118 "
                    "(176 if σ = 1.47%), where the premium overshoots. Below that, matching the rate "
                    "needs β > 1. No plausible γ fixes both.")



# Tab 2: model ladder (Section 5 table)
LADDER = {
    "M0": ("CRRA + normal growth", "iid"), "M1": ("Epstein–Zin + normal growth", "iid"),
    "M2": ("CRRA + rare disasters", "iid"), "M3": ("Epstein–Zin + rare disasters", "iid"),
    "M4": ("CRRA + long-run risk", "lrr"), "M5": ("Epstein–Zin + long-run risk", "lrr"),
}


def ladder_defaults(name):
    P = E.REFERENCE[name]
    d = {"gamma": P.gamma, "beta": P.beta, "lam": P.lam, "psi": P.psi or 1.5,
         "p": getattr(P, "p", 0.0), "b": float(np.atleast_1d(getattr(P, "b", 0.22))[0]) or 0.22,
         "rho": getattr(P, "rho", 0.95)}
    return d


def ladder_moments(name) -> dict:
    kind = LADDER[name][1]
    d = ladder_defaults(name)
    g = st.session_state.get(f"l_{name}_gamma", d["gamma"])
    b_ = st.session_state.get(f"l_{name}_beta", d["beta"])
    lam = st.session_state.get(f"l_{name}_lam", d["lam"])
    ez = name in ("M1", "M3", "M5")
    psi = st.session_state.get(f"l_{name}_psi", d["psi"]) if ez else None
    if kind == "iid":
        dis = name in ("M2", "M3")
        p = st.session_state.get(f"l_{name}_p", d["p"]) if dis else 0.0
        bb = st.session_state.get(f"l_{name}_b", d["b"]) if dis else 0.0
        return iid.solve(iid.Params(gamma=g, beta=b_, psi=psi, lam=lam, p=p, b=bb))
    rho = st.session_state.get(f"l_{name}_rho", d["rho"])
    return lrr_moments(g, psi, b_, rho, lam, True)


with tabs[1]:
    lmode = st.radio("Compare", ["Fitted to the data (γ ≤ 10, β ≤ 1)", "Explore settings (mechanism)"],
                     horizontal=True, key="l_mode")

if lmode.startswith("Fitted"):
  with tabs[1]:
    fit_res, ft, pc = fits()
    left, right = st.columns([1, 2.1], gap="large")
    with left:
        st.subheader("Best plausible fit")
        st.markdown(
            "**Targeted:** mean risk-free rate and mean equity premium. Each model picks γ ≤ 10 and "
            "β ≤ 1 to get as close as it can (equal-weight squared miss).\n\n"
            "**Fixed from outside evidence:** consumption data (μ, σ), leverage λ = 3 and ψ = 1.5 "
            "(Bansal–Yaron), disasters p = 3.5%, b = 22% (Barro–Ursúa), persistence ρ = 0.95.\n\n"
            "**Untargeted (tests):** everything else.\n\n"
            "Disaster models are compared on **disaster-free samples**, like our 1948–2025 data.")
        st.caption("Percentile table: where the U.S. value falls among each model's 1,000 simulated "
                   "78-year samples. Below 2.5% or above 97.5% means the model is rejected on that statistic.")
    with right:
        names_f = list(fit_res)
        rf_v = [DATA["mean_rf"]] + [ft.loc[ft["moment"] == "Mean risk-free rate", n].item() for n in names_f]
        pr_v = [DATA["mean_excess"]] + [ft.loc[ft["moment"].str.startswith("Mean equity premium"), n].item()
                                        for n in names_f]
        labels = ["U.S. data"] + [f"{n} γ={fit_res[n]['params'].gamma:.1f}" for n in names_f]
        fig = go.Figure()
        fig.add_bar(x=labels, y=rf_v, name="Risk-free rate", marker_color=COLORS["ez"],
                    text=[pct(v, 1) for v in rf_v], textposition="outside")
        fig.add_bar(x=labels, y=pr_v, name="Equity premium", marker_color=COLORS["crra"],
                    text=[pct(v, 1) for v in pr_v], textposition="outside")
        fig.update_layout(barmode="group")
        style(fig, "", "Annual rate (log)", height=420, ypct=True)
        st.plotly_chart(fig, width="stretch")
        show = ft.copy()
        for col in ["U.S. data"] + names_f:
            show[col] = [("–" if not np.isfinite(v) else
                          (f"{v:.3f}" if ("ratio" in m.lower() and "Sharpe" not in m) or "γ" in m or "β" in m
                           or "slope" in m.lower() or "Corr" in m or "Autocorr" in m or "Sharpe" in m
                           else f"{v:.2%}"))
                         for v, m in zip(show[col], show["moment"])]
        st.dataframe(show, width="stretch", hide_index=True)
        pcs = pc.copy()
        for col in names_f:
            pcs[col] = pcs[col].map(lambda v: "–" if not np.isfinite(v) else
                                    (f"{v:.0%} ✗" if (v < 0.025 or v > 0.975) else f"{v:.0%}"))
        pcs["data"] = pcs["data"].map(lambda v: f"{v:.3f}")
        st.dataframe(pcs, width="stretch", hide_index=True)

else:
  with tabs[1]:
    left, right = st.columns([1, 2.1], gap="large")
    with left:
        st.subheader("Edit a model (hand-picked settings)")
        name = st.radio("Model", list(LADDER), format_func=lambda k: f"{k} · {LADDER[k][0]}", key="l_sel")
        d = ladder_defaults(name)
        control("Risk aversion γ", f"l_{name}_gamma", 1.0, 30.0, d["gamma"], 0.25, "%.2f",
                cap=10.0, tail_step=1.0)
        control("Patience β", f"l_{name}_beta", 0.90, 1.00, d["beta"], 0.001, "%.3f")
        if name in ("M1", "M3", "M5"):
            control("EIS ψ", f"l_{name}_psi", 0.1, 3.0, d["psi"], 0.05, "%.2f")
        control("Leverage λ", f"l_{name}_lam", 1.0, 5.0, d["lam"], 0.1, "%.1f")
        if name in ("M2", "M3"):
            control("Disaster probability p", f"l_{name}_p", 0.0, 0.08, d["p"], 0.0025, "%.4f")
            control("Disaster size b", f"l_{name}_b", 0.02, 0.6, d["b"], 0.01, "%.2f")
        if name in ("M4", "M5"):
            control("Persistence ρ", f"l_{name}_rho", 0.0, 0.99, d["rho"], 0.01, "%.2f")
        mp = {"gamma": f"l_{name}_gamma", "beta": f"l_{name}_beta", "lam": f"l_{name}_lam"}
        if name in ("M1", "M3", "M5"):
            mp["psi"] = f"l_{name}_psi"
        if name in ("M2", "M3"):
            mp.update(p=f"l_{name}_p", b=f"l_{name}_b")
        if name in ("M4", "M5"):
            mp["rho"] = f"l_{name}_rho"
        fit_button(name, mp, key=f"l_{name}")
        if st.button("Reset this model", key=f"l_{name}_reset"):
            for k in list(st.session_state):
                if k.startswith(f"l_{name}_") and not k.endswith("reset"):
                    del st.session_state[k]
            st.rerun()
        st.caption("Each model keeps its own settings. Defaults: γ=10 (M0, M1, M4, M5), "
                   "Barro–Ursúa disasters p=3.5%, b=22% (M2, M3), leverage 3.")

    results = {k: ladder_moments(k) for k in LADDER}
    with right:
        names = ["U.S. data"] + list(LADDER)
        rf_vals = [DATA["mean_rf"]] + [results[k].get("rf_log", np.nan) for k in LADDER]
        pr_vals = [DATA["mean_excess"]] + [results[k].get("mean_excess", np.nan) for k in LADDER]
        fig = go.Figure()
        fig.add_bar(x=names, y=rf_vals, name="Risk-free rate (log)", marker_color=COLORS["ez"],
                    text=[pct(v, 1) for v in rf_vals], textposition="outside")
        fig.add_bar(x=names, y=pr_vals, name="Equity premium (mean log excess return)",
                    marker_color=COLORS["crra"], text=[pct(v, 1) for v in pr_vals], textposition="outside")
        fig.update_layout(barmode="group")
        style(fig, "", "Annual rate", height=460, ypct=True)
        st.plotly_chart(fig, width="stretch")

        rows = {}
        for key, label in E.ROWS:
            dv = {"rf_log": DATA["mean_rf"], "pd_ratio": DATA["mean_pd"]}.get(key, DATA.get(key, np.nan))
            rows[label] = [dv] + [results[k].get(key, np.nan) for k in LADDER]
        tbl = pd.DataFrame(rows, index=names).T
        fmt = tbl.copy().astype(object)
        for label in tbl.index:
            is_ratio = "price–dividend" in label.lower() or "P/D" in label or "Corr" in label
            fmt.loc[label] = [("–" if not np.isfinite(v) else (f"{v:.2f}" if is_ratio else f"{v:.2%}"))
                              for v in tbl.loc[label]]
        st.dataframe(fmt, width="stretch")



# Tab 3: Epstein-Zin and disasters
with tabs[2]:
    left, right = st.columns([1, 2.1], gap="large")
    with left:
        mode = st.radio("Explore", ["Epstein–Zin: the EIS ψ", "Rare disasters"], key="t3_mode")
        if mode.startswith("Epstein"):
            g3 = control("Risk aversion γ", "t3_gamma", 1.0, 30.0, 10.0, 0.25, "%.2f",
                         cap=10.0, tail_step=1.0)
            psi3 = control("EIS ψ", "t3_psi", 0.05, 3.0, 1.5, 0.05, "%.2f")
            b3 = control("Patience β", "t3_beta", 0.90, 1.00, 0.98, 0.001, "%.3f")
            fit_button("M1", {"gamma": "t3_gamma", "psi": "t3_psi", "beta": "t3_beta"}, key="t3")
            st.latex(r"\ln R_f=-\ln\beta+\frac{\mu}{\psi}-\frac{\sigma^2}{2}\Big[\gamma+\frac{\gamma-1}{\psi}\Big]")
            st.latex(r"\ln E[R_w]-\ln R_f=\gamma\sigma^2\ \ \text{(unchanged by }\psi)")
        else:
            ez3 = st.toggle("Epstein–Zin preferences", value=False, key="t3_ez")
            g3 = control("Risk aversion γ", "t3d_gamma", 1.0, 15.0, 4.0, 0.25, "%.2f",
                         cap=10.0, tail_step=0.25)
            psi3 = control("EIS ψ", "t3d_psi", 0.1, 3.0, 2.0, 0.05, "%.2f") if ez3 else None
            b3 = control("Patience β", "t3d_beta", 0.90, 1.00, 0.98, 0.001, "%.3f")
            lam3 = control("Leverage λ", "t3d_lam", 1.0, 5.0, 3.0, 0.1, "%.1f")
            p3 = control("Disaster probability p", "t3d_p", 0.0, 0.06, 0.035, 0.0025, "%.4f")
            bb3 = control("Average disaster size b", "t3d_b", 0.02, 0.50, 0.22, 0.01, "%.2f")
            sd3 = control("Spread of disaster sizes (s.d.)", "t3d_sd", 0.0, 0.15, 0.0, 0.01, "%.2f",
                          help="Same average size, more variation. Prices depend on E[(1−b)^−γ], "
                               "which is convex, so spread raises the premium.")
            fit_button("M3" if ez3 else "M2",
                       {"gamma": "t3d_gamma", "psi": "t3d_psi", "beta": "t3d_beta", "lam": "t3d_lam",
                        "p": "t3d_p", "b": "t3d_b"},
                       key="t3d", extra={"t3d_sd": 0.0})
            calm3 = st.toggle("Compare on disaster-free samples (like our data)", value=True, key="t3_calm")
            st.latex(r"g=\mu+\sigma\varepsilon+d\ln(1-b),\quad d=1\text{ w.p. }p")
            st.latex(r"\ln R_f=-\ln\beta+\gamma\mu-\tfrac12\gamma^2\sigma^2-\ln\!\big[1-p+p(1-b)^{-\gamma}\big]")

    with right:
        if mode.startswith("Epstein"):
            df = E.e5_ez_psi(psis=np.linspace(0.05, 3.0, 60), gamma=g3, P=iid.Params(beta=b3))
            now = iid.solve(iid.Params(beta=b3, gamma=g3, psi=psi3))
            fig = go.Figure()
            fig.add_scatter(x=df["psi"], y=df["rf_log"], name="Model risk-free rate",
                            line=dict(color=COLORS["ez"], width=3))
            fig.add_scatter(x=df["psi"], y=df["premium"], name="Model equity premium",
                            line=dict(color=COLORS["crra"], width=3))
            fig.add_hline(y=DATA["mean_rf"], line=dict(color=COLORS["ez"], dash="dot"),
                          annotation_text="data Rf", annotation_position="bottom right")
            fig.add_hline(y=DATA["mean_excess"], line=dict(color=COLORS["crra"], dash="dot"),
                          annotation_text="data premium", annotation_position="top right")
            fig.add_vline(x=1 / g3, line=dict(color=COLORS["alt"], dash="dash"),
                          annotation_text="ψ = 1/γ (CRRA)")
            fig.add_scatter(x=[psi3, psi3], y=[now["rf_log"], now["mean_excess"]], mode="markers",
                            name=f"ψ = {psi3:.2f}", marker=dict(size=12, color=COLORS["data"]))
            style(fig, "Elasticity of intertemporal substitution ψ", "Annual rate (log)", ypct=True)
            fig.update_yaxes(range=[-0.03, max(0.25, DATA["mean_excess"] + 0.02)])
            st.plotly_chart(fig, width="stretch")
            m = st.columns(3)
            m[0].metric("Risk-free rate", pct(now["rf_log"]), f"data {pct(DATA['mean_rf'])}", **REF)
            m[1].metric("Equity premium", pct(now["mean_excess"]), f"data {pct(DATA['mean_excess'])}", **REF)
            m[2].metric("Price–dividend", f"{now['pd_ratio']:.1f}", f"data {DATA['mean_pd']:.1f}", **REF)
            st.info("Separating ψ from γ fixes the risk-free rate (higher ψ → lower rate), but with "
                    "i.i.d. growth the premium stays at γσ². Epstein–Zin needs more consumption risk: "
                    "disasters (below) or long-run risk (tab ④).")
        else:
            grid = disaster_grid(g3, psi3, b3, lam3)
            sizes, wts = E.beta_sizes(bb3, sd3) if sd3 > 0 else (np.array([bb3]), np.array([1.0]))
            now = iid.solve(iid.Params(beta=b3, gamma=g3, psi=psi3, lam=lam3, p=p3,
                                       b=tuple(sizes), b_weights=tuple(wts)))
            prem_show = now["mean_excess_calm"] if calm3 else now["mean_excess"]
            sdr_show = lam3 * iid.Params().sigma if calm3 else now["sd_r"]
            piv = grid.pivot(index="p", columns="b", values="premium")
            rfp = grid.pivot(index="p", columns="b", values="rf_log")
            fig = go.Figure()
            fig.add_contour(x=piv.columns, y=piv.index, z=piv.values.clip(-0.02, 0.15),
                            colorscale="Reds", contours=dict(start=0, end=0.15, size=0.01),
                            colorbar=dict(title="Premium", tickformat=".0%"), name="Premium",
                            hovertemplate="b=%{x:.2f}<br>p=%{y:.3f}<br>premium=%{z:.2%}<extra></extra>")
            fig.add_contour(x=piv.columns, y=piv.index, z=piv.values, showscale=False,
                            contours=dict(start=DATA["mean_excess"], end=DATA["mean_excess"], size=1,
                                          coloring="none", showlabels=True),
                            line=dict(color="black", width=3), name="Data premium (7.1%)", showlegend=True)
            fig.add_contour(x=rfp.columns, y=rfp.index, z=rfp.values, showscale=False,
                            contours=dict(start=DATA["mean_rf"], end=DATA["mean_rf"], size=1,
                                          coloring="none", showlabels=True),
                            line=dict(color=COLORS["ez"], width=3, dash="dash"),
                            name="Data risk-free rate (0.8%)", showlegend=True)
            fig.add_scatter(x=[bb3], y=[p3], mode="markers", name="Your setting",
                            marker=dict(size=14, color="white", line=dict(color="black", width=2)))
            fig.add_scatter(x=[0.22], y=[0.035], mode="markers", name="Barro–Ursúa (2008) mean",
                            marker=dict(symbol="x", size=12, color=COLORS["data"]))
            style(fig, "Disaster size b (share of consumption lost)", "Disaster probability p per year")
            fig.update_yaxes(tickformat=".1%")
            st.plotly_chart(fig, width="stretch")
            m = st.columns(5)
            m[0].metric("Risk-free rate", pct(now["rf_log"]), f"data {pct(DATA['mean_rf'])}", **REF)
            m[1].metric("Equity premium" + (" (calm samples)" if calm3 else ""), pct(prem_show),
                        f"data {pct(DATA['mean_excess'])}", **REF)
            m[2].metric("Return volatility" + (" (calm)" if calm3 else ""), pct(sdr_show, 1),
                        f"data {pct(DATA['sd_r'], 1)}", **REF)
            m[3].metric("Price–dividend", f"{now['pd_ratio']:.1f}" if now["valid"] else "∞",
                        f"data {DATA['mean_pd']:.1f}", **REF)
            m[4].metric("Chance of 78 calm years", f"{now['prob_calm_78y']:.0%}",
                        "our sample had no disaster", **REF)
            st.info("Disasters are the states where marginal utility explodes, so a rare crash raises "
                    "the premium and lowers the risk-free rate (precautionary saving). The map uses a "
                    "single disaster size and population averages; the numbers below use your spread "
                    "and, if toggled, samples without a disaster. In a calm sample the premium looks "
                    "higher (the crashes that justify it never arrive) but returns are far too smooth.")



# Tab 4: long-run risk
with tabs[3]:
    left, right = st.columns([1, 2.1], gap="large")
    with left:
        st.subheader("Persistent growth (M4 / M5)")
        g4 = control("Risk aversion γ", "t4_gamma", 2.0, 15.0, 10.0, 0.25, "%.2f",
                     cap=10.0, tail_step=0.25)
        psi4 = control("EIS ψ (Epstein–Zin)", "t4_psi", 0.5, 3.0, 1.5, 0.05, "%.2f")
        b4 = control("Patience β", "t4_beta", 0.95, 1.00, 0.98, 0.001, "%.3f")
        rho4 = control("Persistence ρ", "t4_rho", 0.0, 0.99, 0.95, 0.01, "%.2f")
        lam4 = control("Leverage λ", "t4_lam", 1.0, 5.0, 3.0, 0.1, "%.1f")
        ac4 = control("Measured autocorrelation to match", "t4_ac", 0.26, 0.70,
                      float(lrr.AC_TARGET), 0.01, "%.2f",
                      help="Of year-average consumption growth. Averaging alone gives 0.25, so values "
                           "above 0.25 size the persistent component. Data: 0.47 (1948–2019); 0.13 with "
                           "the 2020–21 crash and rebound, which is below the averaging floor.")
        fit_button("M5", {"gamma": "t4_gamma", "psi": "t4_psi", "beta": "t4_beta", "rho": "t4_rho",
                          "lam": "t4_lam"}, key="t4",
                   extra={"t4_ac": float(lrr.AC_TARGET)})
        sv4 = st.toggle("Stochastic volatility (time-varying uncertainty)", value=True, key="t4_sv")
        view4 = st.radio("View", ["Premium vs persistence", "Simulated P/D vs data"], key="t4_view")
        st.latex(r"g_{t+1}=\mu+x_t+\sigma\eta_{t+1},\quad x_{t+1}=\rho x_t+\varphi\sigma e_{t+1}")
        st.latex(r"M=\beta^{\theta}G^{-\gamma}\Big(\tfrac{1+Z_{t+1}}{Z_t}\Big)^{\theta-1}")

    with right:
        try:
            cur_ez = lrr_moments(g4, psi4, b4, rho4, lam4, sv4, ac4)
            cur_cr = lrr_moments(g4, None, b4, rho4, lam4, sv4, ac4)
        except ValueError as err:
            st.error(f"{err}: lower the autocorrelation or raise ρ.")
            cur_ez = cur_cr = {"valid": False}
        if view4 == "Premium vs persistence":
            try:
                sw = persistence_sweep(g4, psi4, b4, lam4, sv4, ac4)
            except ValueError:
                sw = pd.DataFrame(columns=["rho", "pref", "mean_excess"])
            fig = go.Figure()
            for pref, col in [("CRRA", COLORS["crra"]), ("Epstein–Zin", COLORS["ez"])]:
                s_ = sw[sw["pref"] == pref]
                fig.add_scatter(x=s_["rho"], y=s_["mean_excess"], mode="lines+markers",
                                name=f"{pref}: equity premium", line=dict(color=col, width=3))
            for m_, col, nm in [(cur_cr, COLORS["crra"], "CRRA"), (cur_ez, COLORS["ez"], "EZ")]:
                if m_.get("valid"):
                    fig.add_scatter(x=[rho4], y=[m_["mean_excess"]], mode="markers", showlegend=False,
                                    marker=dict(size=14, color=col, line=dict(color="white", width=2)))
            fig.add_annotation(xref="paper", yref="paper", x=0.01, y=0.98, showarrow=False,
                               align="left", text=f"U.S. data premium: {DATA['mean_excess']:.1%} (above this range)")
            style(fig, "Persistence ρ of the long-run growth component", "Equity premium (mean log excess)", ypct=True)
            st.plotly_chart(fig, width="stretch")
        else:
            path = lrr_path(g4, psi4, b4, rho4, lam4, sv4, seed=st.session_state.get("t4_seed", 7))
            ann = annual()
            fig = go.Figure()
            fig.add_scatter(x=ann["year"], y=ann["pd_ratio"], name="U.S. data (Shiller, December)",
                            line=dict(color=COLORS["data"], width=3))
            if path:
                fig.add_scatter(x=ann["year"], y=path["pd"][0][:len(ann)],
                                name="Model M5: one simulated 78-year history",
                                line=dict(color=COLORS["ez"], width=2))
            style(fig, "Year", "Price–dividend ratio")
            st.plotly_chart(fig, width="stretch")
            if st.button("Draw another history", key="t4_redraw"):
                st.session_state["t4_seed"] = int(np.random.default_rng().integers(1_000_000))
                st.rerun()
        m = st.columns(4)
        m[0].metric("EZ premium", pct(cur_ez.get("mean_excess")), f"CRRA {pct(cur_cr.get('mean_excess'))}", **REF)
        m[1].metric("EZ risk-free rate", pct(cur_ez.get("rf_log")), f"data {pct(DATA['mean_rf'])}", **REF)
        m[2].metric("EZ P/D volatility", f"{cur_ez.get('sd_pd', np.nan):.1f}", f"data {DATA['sd_pd']:.1f}", **REF)
        m[3].metric("EZ return volatility", pct(cur_ez.get("sd_r"), 1), f"data {pct(DATA['sd_r'], 1)}", **REF)
        st.info("A shock to x changes expected growth for many years. Under Epstein–Zin (γ > 1/ψ) "
                "investors price that long-run news: bad news lowers wealth and raises marginal "
                "utility together, so the premium grows with persistence. Under CRRA only next "
                "year's consumption enters the SDF, so persistence barely matters.")



# Tab 5: expected returns today
with tabs[4]:
    left, right = st.columns([1, 2.1], gap="large")
    reg = regressions()
    with left:
        st.subheader("What predicts the premium?")
        k5 = st.radio("Horizon", [1, 5], format_func=lambda k: f"{k} year" + ("s" if k > 1 else ""),
                      horizontal=True, key="t5_k")
        avail = [p for p in PREDICTORS if p in reg["predictor"].unique()]
        pred = st.selectbox("Predictor (observed at year end)", avail,
                            format_func=lambda p: PREDICTORS[p], key="t5_pred")
        st.latex(r"\textstyle\sum_{j=1}^{k}(r_{t+j}-r^f_{t+j}) = a + b\,z_t + \varepsilon")
        row = reg[(reg["horizon"] == k5) & (reg["predictor"] == pred)].iloc[0]
        st.metric("Slope b", f"{row['slope']:.3f}", f"t = {row['t_stat']:.2f} (Newey–West)", **REF)
        st.metric("In-sample R²", f"{row['r2']:.1%}", f"out-of-sample R² {row['oos_r2']:.1%}", **REF)
        st.metric(f"Forecast from Dec {int(row['latest_year'])}", f"{row['forecast_annual']:.1%} / yr",
                  f"historical average {row['hist_mean_annual']:.1%}", **REF)

    with right:
        df = prediction_table(k5).dropna(subset=[pred, f"fut_excess_{k5}"])
        x, y = df[pred], df[f"fut_excess_{k5}"] / k5
        b1, a1 = np.polyfit(x, y, 1)
        xs = np.linspace(min(x.min(), row["latest_value"]), max(x.max(), row["latest_value"]), 50)
        fig = go.Figure()
        fig.add_scatter(x=x, y=y, mode="markers", name="Each year (outcome known)",
                        marker=dict(color=COLORS["alt"], size=8), text=df["year"],
                        hovertemplate="%{text}<br>z=%{x:.3f}<br>future premium=%{y:.1%}<extra></extra>")
        fig.add_scatter(x=xs, y=a1 + b1 * xs, name="Fitted line", line=dict(color=COLORS["crra"], width=3))
        fig.add_vline(x=row["latest_value"], line=dict(color=COLORS["ez"], dash="dash"))
        fig.add_scatter(x=[row["latest_value"]], y=[row["forecast_annual"]], mode="markers",
                        name=f"Today (Dec {int(row['latest_year'])}): {row['forecast_annual']:.1%}/yr",
                        marker=dict(size=16, symbol="diamond", color=COLORS["ez"]))
        style(fig, PREDICTORS[pred], f"Excess return over next {k5} year(s), annualized", ypct=True)
        st.plotly_chart(fig, width="stretch")

        mr = model_regs(k5)
        dp = reg[(reg["horizon"] == k5) & (reg["predictor"] == "log_dp")].iloc[0]
        c = st.columns(3)
        c[0].metric("Dividend-yield slope: data", f"{dp['slope']:.2f}",
                    f"model M5 median {mr['slope'].median():.2f}", **REF)
        c[1].metric("Dividend-yield R²: data", f"{dp['r2']:.1%}",
                    f"model M5 median {mr['r2'].median():.1%}", **REF)
        pct_in = float((mr["slope"] < dp["slope"]).mean())
        c[2].metric("Data slope's percentile in M5", f"{pct_in:.0%}",
                    "500 simulated 78-year samples; <2.5% or >97.5% rejects", **REF)
        with st.expander("All predictors"):
            show = reg[reg["horizon"] == k5][["label", "slope", "t_stat", "r2", "oos_r2", "forecast_annual"]].copy()
            for col, f in {"slope": "{:.3f}", "t_stat": "{:.2f}", "r2": "{:.1%}",
                           "oos_r2": "{:.1%}", "forecast_annual": "{:.1%}"}.items():
                show[col] = show[col].map(f.format)
            show.columns = ["Predictor", "Slope", "t (NW)", "R²", "Out-of-sample R²", "Forecast / yr"]
            st.dataframe(show, width="stretch", hide_index=True)
        st.info("In the i.i.d. models the expected premium is constant, so nothing predicts it. "
                "With time-varying uncertainty (M5) the premium rises when uncertainty is high and "
                "prices fall, so a high dividend yield signals high expected returns. Today's high "
                "valuations point to a below-average premium, but out-of-sample tests warn that "
                "these forecasts are noisy.")
