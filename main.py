"""Run the full MEAP pipeline: data -> models -> experiments -> outputs/.

    python main.py

Writes CSV tables and PNG charts to outputs/ (used in the report and slides).
The interactive version of every chart is in the Streamlit app: streamlit run app.py
"""

from __future__ import annotations

import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import experiments as E
from data import OUT, build_annual, target_moments

warnings.filterwarnings("ignore", category=RuntimeWarning)
plt.rcParams.update({"figure.dpi": 150, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.3, "font.size": 10})
DATA_C, CRRA_C, EZ_C, ALT_C = "#000000", "#c0392b", "#1f6fb2", "#7f8c8d"


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)


def pct(ax, axis="both"):
    from matplotlib.ticker import PercentFormatter
    if axis in ("x", "both"):
        ax.xaxis.set_major_formatter(PercentFormatter(1.0))
    if axis in ("y", "both"):
        ax.yaxis.set_major_formatter(PercentFormatter(1.0))


def main():
    OUT.mkdir(exist_ok=True)
    data = E.DATA

    # ---- data -------------------------------------------------------------
    table = build_annual()
    table.to_csv(OUT / "annual_table.csv", index=False)
    pd.concat([target_moments(table, "next"), target_moments(table, "same")], axis=1) \
        .to_csv(OUT / "target_moments.csv")
    print("data: annual table and target moments")

    # ---- E1-E3: trade-off ---------------------------------------------------
    t = E.e1_tradeoff()
    t.to_csv(OUT / "e1_tradeoff.csv", index=False)
    summary = E.puzzle_summary()
    pd.Series(summary).to_csv(OUT / "puzzle_summary.csv")
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.plot(t["rf_log"], t["premium_stock"], color=CRRA_C, label="Stock market (observed covariance)")
    ax.plot(t["rf_log"], t["premium_claim"], color=ALT_C, ls="--", label="Claim to consumption (eq. 8)")
    for g in [1, 5, 10, 25, 50, 107]:
        r = t.iloc[(t["gamma"] - g).abs().argmin()]
        ax.annotate(f"γ={g}", (r["rf_log"], r["premium_stock"]), fontsize=8,
                    xytext=(4, -10), textcoords="offset points")
        ax.plot(r["rf_log"], r["premium_stock"], "o", color=CRRA_C, ms=3)
    ax.plot(data["mean_rf"], E.data_premium_lnER(), "*", color=DATA_C, ms=14, label="U.S. data 1948–2025")
    ax.set_xlabel("Risk-free rate (log)"); ax.set_ylabel("Equity premium, ln E[R] − ln Rf")
    ax.set_title("E1  Raising risk aversion moves both targets at once (CRRA)")
    ax.set_xlim(-0.02, 0.9); pct(ax)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=False, fontsize=8)
    save(fig, "e1_tradeoff")

    b = E.e2_beta_needed()
    b.to_csv(OUT / "e2_beta_needed.csv", index=False)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(b["gamma"], b["beta_needed"], color=CRRA_C, label="β needed for a 0.82% risk-free rate")
    ax.axhline(1, color=DATA_C, ls=":", label="β = 1 (no impatience)")
    ax.set_xlabel("Risk aversion γ"); ax.set_ylabel("Discount factor β")
    ax.set_title("E2  Matching the risk-free rate needs β > 1 at every γ")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, frameon=False, fontsize=8)
    save(fig, "e2_beta_needed")

    hj = E.e3_hj_bound()
    hj["curve"].to_csv(OUT / "e3_hj_bound.csv", index=False)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(hj["curve"]["gamma"], hj["curve"]["sdf_vol"], color=CRRA_C, label="σ(M)/E(M) under CRRA")
    ax.axhline(hj["sharpe"], color=DATA_C, ls="--", label=f"Market Sharpe ratio {hj['sharpe']:.2f}")
    ax.axvline(hj["gamma_min"], color=ALT_C, ls=":", label=f"Minimum γ ≈ {hj['gamma_min']:.0f}")
    ax.set_xlim(0, 80); ax.set_ylim(0, 1.2)
    ax.set_xlabel("Risk aversion γ"); ax.set_ylabel("SDF volatility")
    ax.set_title("E3  Hansen–Jagannathan bound")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, frameon=False, fontsize=8)
    save(fig, "e3_hj_bound")
    print("E1-E3: trade-off, beta needed, HJ bound")

    # ---- E4: covariance --------------------------------------------------
    c = E.e4_covariance()
    c.to_csv(OUT / "e4_covariance.csv", index=False)
    fig, ax = plt.subplots(1, 2, figsize=(8, 3.6))
    ax[0].plot(c["cov_g"], c["price"], color=CRRA_C); ax[0].set_title("Price of a $1-scale payoff")
    ax[1].plot(c["cov_g"], c["premium_log"], color=CRRA_C); ax[1].set_title("Risk premium (log)")
    pct(ax[1], "y")
    for a in ax:
        a.set_xlabel("Covariance of log payoff with consumption growth")
    fig.suptitle("E4  More covariance with consumption → lower price, higher expected return (γ = 10)")
    save(fig, "e4_covariance")

    # ---- E5: Epstein-Zin -------------------------------------------------
    z = E.e5_ez_psi()
    z.to_csv(OUT / "e5_ez_psi.csv", index=False)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(z["psi"], z["rf_log"], color=EZ_C, label="Risk-free rate")
    ax.plot(z["psi"], z["premium"], color=CRRA_C, label="Equity premium (consumption claim)")
    ax.axhline(data["mean_rf"], color=EZ_C, ls=":", lw=1)
    ax.axhline(data["mean_excess"], color=CRRA_C, ls=":", lw=1)
    ax.axvline(0.1, color=ALT_C, ls="--", lw=1, label="ψ = 1/γ (CRRA)")
    ax.set_xlabel("Elasticity of intertemporal substitution ψ (γ = 10 fixed)")
    ax.set_title("E5  Epstein–Zin lowers the risk-free rate, not the premium (i.i.d.)")
    ax.set_ylim(-0.02, 0.25); pct(ax, "y")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, frameon=False, fontsize=8)
    save(fig, "e5_ez_psi")

    # ---- E6: disasters ---------------------------------------------------
    for tag, kw in [("crra", dict(gamma=4.0)), ("ez", dict(gamma=3.5, psi=2.0))]:
        grid = E.e6_disasters(**kw)
        grid.to_csv(OUT / f"e6_disasters_{tag}.csv", index=False)
        E.e6_matches(grid).to_csv(OUT / f"e6_matches_{tag}.csv", index=False)
    grid = pd.read_csv(OUT / "e6_disasters_crra.csv")
    piv = grid.pivot(index="p", columns="b", values="premium")
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    im = ax.contourf(piv.columns, piv.index, piv.values, levels=np.linspace(0, 0.14, 15), cmap="Reds")
    cs = ax.contour(piv.columns, piv.index, piv.values, levels=[data["mean_excess"]], colors="k")
    ax.clabel(cs, fmt={data["mean_excess"]: "data premium"}, fontsize=8)
    rfp = grid.pivot(index="p", columns="b", values="rf_log")
    cs2 = ax.contour(rfp.columns, rfp.index, rfp.values, levels=[data["mean_rf"]], colors=EZ_C,
                     linestyles="--")
    ax.clabel(cs2, fmt={data["mean_rf"]: "data Rf"}, fontsize=8)
    ax.plot(0.22, 0.035, "x", color="k"); ax.annotate("Barro–Ursúa mean", (0.22, 0.035), fontsize=8,
                                                      xytext=(4, 4), textcoords="offset points")
    fig.colorbar(im, ax=ax, label="Equity premium (log)")
    ax.set_xlabel("Disaster size b"); ax.set_ylabel("Disaster probability p")
    ax.set_title("E6  Disasters (CRRA, γ = 4, leverage 3): where both lines cross")
    save(fig, "e6_disasters")
    print("E4-E6: covariance, Epstein-Zin, disasters")

    # ---- E7: persistence -------------------------------------------------
    p = E.e7_persistence()
    p.to_csv(OUT / "e7_persistence.csv", index=False)
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.8))
    for pref, col in [("CRRA", CRRA_C), ("Epstein-Zin", EZ_C)]:
        s = p[p["preferences"] == pref]
        ax[0].plot(s["rho"], s["premium_arith"], "o-", color=col, label=pref)
        ax[1].plot(s["rho"], s["sd_pd"], "o-", color=col, label=pref)
    ax[0].set_title("Equity premium"); pct(ax[0], "y")
    ax[1].set_title("Volatility of P/D ratio")
    ax[1].axhline(data["sd_pd"], color=DATA_C, ls=":", label="data")
    for a in ax:
        a.set_xlabel("Persistence ρ of the long-run component")
    ax[0].legend(frameon=False, fontsize=8)
    fig.suptitle("E7  Persistence raises the premium only with Epstein–Zin (data-matched consumption)")
    save(fig, "e7_persistence")
    print("E7: persistence")

    # ---- E8: predictability ---------------------------------------------
    pr = E.e8_predictability()
    pr["data"].to_csv(OUT / "e8_regressions_data.csv", index=False)
    pr["model_1y"].describe().to_csv(OUT / "e8_regressions_m5_1y.csv")
    pr["model_5y"].describe().to_csv(OUT / "e8_regressions_m5_5y.csv")
    pd.Series(pr["today"]).to_csv(OUT / "e8_today.csv")
    from predict import prediction_table
    df5 = prediction_table(5).dropna(subset=["fut_excess_5"])
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.scatter(df5["log_dp"], df5["fut_excess_5"] / 5, s=12, color=ALT_C, label="Each year 1948–2020")
    xs = np.linspace(df5["log_dp"].min() - 0.3, df5["log_dp"].max(), 50)
    tdy = pr["today"]
    b1 = tdy["slope"]; a1 = (df5["fut_excess_5"] / 5).mean() - b1 / 5 * df5["log_dp"].mean()
    ax.plot(xs, a1 + b1 / 5 * xs, color=CRRA_C, label=f"Fit (slope {b1:.2f}, R² {tdy['r2']:.2f})")
    ax.axvline(-np.log(tdy["pd_ratio"]), color=EZ_C, ls="--",
               label=f"Dec 2025: P/D {tdy['pd_ratio']:.0f} → {tdy['forecast_annual']:.1%}/yr")
    ax.set_xlabel("Log dividend yield ln(D/P) at year end")
    ax.set_ylabel("Next 5 years' excess return (annualized)"); pct(ax, "y")
    ax.set_title("E8  Valuations and the expected premium")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=False, fontsize=8)
    save(fig, "e8_dividend_yield")
    print("E8: predictability")

    # ---- Section 5 table -------------------------------------------------
    sec5 = E.section5_table()
    sec5.to_csv(OUT / "section5_table.csv")
    E.reference_settings().to_csv(OUT / "reference_settings.csv", index=False)
    with pd.option_context("display.float_format", "{:.4f}".format, "display.width", 200):
        print(sec5)
    print(f"\nPuzzle: gamma needed {summary['gamma_needed_stock']:.0f}, "
          f"Rf at that gamma {summary['rf_at_gamma_needed']:.1%}, "
          f"beta needed {summary['beta_needed_at_gamma_needed']:.2f}, "
          f"HJ minimum gamma {summary['gamma_min_hj']:.0f}")
    print(f"Today (Dec {tdy['year']}): P/D {tdy['pd_ratio']:.1f} -> expected premium "
          f"{tdy['forecast_annual']:.1%}/yr over 5 years (history {tdy['hist_mean_annual']:.1%})")
    print(f"\nAll outputs written to {OUT}")


if __name__ == "__main__":
    main()
