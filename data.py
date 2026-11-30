"""Data processing module (first step of the pipeline).

Turns the four raw public data files in data/raw/ into:
  1. an annual table (one row per year, 1948-2025 by default), and
  2. the target moments the models are graded against (Section 5 of the proposal).

Sources (see README for download instructions):
  consumption_fredgraph.csv  BEA via FRED: real PCE per capita, nondurable goods
                             (A796RX0Q048SBEA) and services (A797RX0Q048SBEA),
                             chained 2017 dollars, annual averages.
  pce_price_index.csv        BEA via FRED: PCE chain-type price index (DPCERG3A086NBEA).
  ff_research_factors.csv    Kenneth French Data Library: Fama/French 3 Factors,
                             "Annual Factors" table (Mkt-RF, RF in percent).
  shiller_ie_data.xls        Robert Shiller: monthly S&P Composite price P and
                             12-month dividends D (sheet "Data").

Conventions:
  - All rates are decimals (0.019 = 1.9%).
  - "log" columns are continuously compounded: ln(1 + simple rate).
  - Real return = (1 + nominal) / (1 + inflation) - 1.
  - P/D uses the December price over the 12-month dividend of that year.

Run `python data.py` to print the table summary and target moments.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "outputs"

START_YEAR = 1948   # first growth rate available from the per-capita series (1947 base)
END_YEAR = 2025     # last complete year


# ---------------------------------------------------------------------------
# Loaders: one function per raw file
# ---------------------------------------------------------------------------

def load_consumption(path: Path = RAW / "consumption_fredgraph.csv") -> pd.DataFrame:
    """Real per-capita consumption of nondurables + services, and its growth."""
    df = pd.read_csv(path, parse_dates=["observation_date"]).dropna()
    df = df.rename(columns={"A796RX0Q048SBEA": "nondurables", "A797RX0Q048SBEA": "services"})
    df["year"] = df["observation_date"].dt.year
    # Summing chained-dollar series is an approximation (noted in the report).
    df["consumption"] = df["nondurables"] + df["services"]
    df["g"] = np.log(df["consumption"]).diff()            # log growth
    df["g_simple"] = df["consumption"].pct_change()       # simple growth
    return df[["year", "nondurables", "services", "consumption", "g", "g_simple"]]


def load_inflation(path: Path = RAW / "pce_price_index.csv") -> pd.DataFrame:
    """Annual PCE price index and inflation."""
    df = pd.read_csv(path, parse_dates=["observation_date"])
    df = df.rename(columns={"DPCERG3A086NBEA": "pce_index"})
    df["year"] = df["observation_date"].dt.year
    df["inflation"] = df["pce_index"].pct_change()
    return df[["year", "pce_index", "inflation"]]


def load_french(path: Path = RAW / "ff_research_factors.csv") -> pd.DataFrame:
    """Annual market excess return and T-bill rate (nominal, decimals).

    The CSV stacks a monthly table and an annual table; we read the annual one.
    """
    lines = path.read_text().splitlines()
    start = next(i for i, line in enumerate(lines) if "Annual Factors" in line)
    rows = []
    for line in lines[start + 2:]:
        cells = [c.strip() for c in line.split(",")]
        if len(cells) < 5 or not cells[0].isdigit():
            break
        rows.append([int(cells[0])] + [float(c) / 100 for c in cells[1:5]])
    df = pd.DataFrame(rows, columns=["year", "mkt_rf", "smb", "hml", "rf_nominal"])
    df["mkt_nominal"] = df["mkt_rf"] + df["rf_nominal"]
    return df[["year", "mkt_nominal", "rf_nominal", "mkt_rf"]]


def load_shiller(path: Path = RAW / "shiller_ie_data.xls") -> pd.DataFrame:
    """December S&P Composite price, 12-month dividend, P/D ratio and 10-year yield."""
    raw = pd.read_excel(path, sheet_name="Data", header=None)
    header_row = raw.index[raw.iloc[:, 0].astype(str).str.strip() == "Date"][0]
    df = raw.iloc[header_row + 1:, [0, 1, 2, 6]].copy()
    df.columns = ["date", "price", "dividend", "gs10"]
    df = df[pd.to_numeric(df["date"], errors="coerce").notna()].astype(float)
    # Dates are year.month, e.g. 1871.01 = Jan, 1871.1 = Oct, 1871.12 = Dec.
    df["year"] = np.floor(df["date"]).astype(int)
    df["month"] = ((df["date"] - df["year"]) * 100).round().astype(int)
    dec = df[(df["month"] == 12) & df["dividend"].notna()].copy()
    dec["pd_ratio"] = dec["price"] / dec["dividend"]
    dec["gs10"] = dec["gs10"] / 100                      # 10-year Treasury yield, decimal
    return dec[["year", "price", "dividend", "pd_ratio", "gs10"]]


# ---------------------------------------------------------------------------
# Annual table
# ---------------------------------------------------------------------------

def build_annual(start: int = START_YEAR, end: int = END_YEAR) -> pd.DataFrame:
    """Merge the four sources into one real, annual table."""
    df = (
        load_consumption()
        .merge(load_inflation(), on="year")
        .merge(load_french(), on="year")
        .merge(load_shiller(), on="year")
    )
    df["mkt_real"] = (1 + df["mkt_nominal"]) / (1 + df["inflation"]) - 1
    df["rf_real"] = (1 + df["rf_nominal"]) / (1 + df["inflation"]) - 1
    df["excess"] = df["mkt_real"] - df["rf_real"]                    # simple premium
    df["r_log"] = np.log1p(df["mkt_real"])
    df["rf_log"] = np.log1p(df["rf_real"])
    df["excess_log"] = df["r_log"] - df["rf_log"]                    # log premium
    df["g_next"] = df["g"].shift(-1)                                 # next-year growth (timing)
    df["log_pd"] = np.log(df["pd_ratio"])
    df["log_dp"] = -df["log_pd"]                                     # dividend yield (log)
    df["cvol"] = df["g"].rolling(5).std()                            # macro uncertainty, 5-yr window
    return df[(df["year"] >= start) & (df["year"] <= end)].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Target moments
# ---------------------------------------------------------------------------

def target_moments(df: pd.DataFrame | None = None, timing: str = "next") -> pd.Series:
    """Statistics the models must reproduce (log, real, annual).

    timing: "next" pairs each year's return with next year's consumption growth,
            "same" pairs it with the same year's growth.
    """
    if df is None:
        df = build_annual()
    gcol = "g_next" if timing == "next" else "g"
    pair = df[["excess_log", gcol]].dropna()
    cov = np.cov(pair["excess_log"], pair[gcol], ddof=1)[0, 1]
    m = {
        "mean_g": df["g"].mean(),
        "sd_g": df["g"].std(),
        "mean_r": df["r_log"].mean(),
        "sd_r": df["r_log"].std(),
        "mean_rf": df["rf_log"].mean(),
        "sd_rf": df["rf_log"].std(),
        "mean_excess": df["excess_log"].mean(),
        "sd_excess": df["excess_log"].std(),
        "mean_excess_simple": df["excess"].mean(),
        "sd_excess_simple": df["excess"].std(),
        "sharpe_simple": df["excess"].mean() / df["excess"].std(),
        "mean_pd": df["pd_ratio"].mean(),
        "sd_pd": df["pd_ratio"].std(),
        "corr_g_excess": pair["excess_log"].corr(pair[gcol]),
        "cov_g_excess": cov,
        "autocorr_g": df["g"].autocorr(lag=1),
        "n_years": len(df),
    }
    return pd.Series(m, name=f"data ({timing}-year timing)")


def gamma_needed_from_data(m: pd.Series) -> float:
    """CRRA risk aversion that matches the log premium given the observed covariance.

    Lognormal pricing: E[r - rf] + 0.5 Var(r - rf) = gamma * cov(g, r - rf).
    """
    return (m["mean_excess"] + 0.5 * m["sd_excess"] ** 2) / m["cov_g_excess"]


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    table = build_annual()
    table.to_csv(OUT / "annual_table.csv", index=False)
    moments = pd.concat([target_moments(table, "next"), target_moments(table, "same")], axis=1)
    moments.to_csv(OUT / "target_moments.csv")
    print(f"Annual table: {table['year'].min()}-{table['year'].max()}, {len(table)} rows "
          f"-> outputs/annual_table.csv")
    with pd.option_context("display.float_format", "{:.4f}".format):
        print(moments)
    print(f"gamma needed (next-year timing): {gamma_needed_from_data(moments.iloc[:, 0]):.1f}")
