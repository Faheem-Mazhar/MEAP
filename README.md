# MEAP — Macroeconomics and Equilibrium Asset Pricing

QFIN 602 (Financial Economics), Group 2 — Question 2: *Aggregate Macroeconomics and Equilibrium Asset Prices*.

Can a consumption-based equilibrium model explain why U.S. stocks earned about 7% a year more than
T-bills (1948–2025) while the risk-free rate stayed below 1%? We build one model framework and add
components step by step:

| | Normal i.i.d. growth | + rare disasters | + persistent growth (long-run risk) |
|---|---|---|---|
| **CRRA** | **M0** Mehra–Prescott (1985) | **M2** Barro (2006) | **M4** control case |
| **Epstein–Zin** | **M1** Weil (1989) | **M3** Barro–Ursúa (2008) | **M5** Bansal–Yaron (2004) |

Every model prices assets with the same equation, `1 = E[M R]`; each step changes either the
preferences (the formula for the SDF `M`) or the consumption-growth process.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```bash
python main.py               # full pipeline: data -> models -> experiments E1-E8 -> outputs/ (~5 s)
streamlit run app.py         # interactive explorer in your browser (local only)
python tests/test_iid.py     # closed forms vs Monte Carlo
python tests/test_lrr.py     # long-run-risk solver checks   (or: python -m pytest tests/)
```

Each module also runs on its own (`python data.py`, `python iid_models.py`, `python lrr.py`,
`python predict.py`) and prints its key results.

## Files

| File | Purpose |
|---|---|
| `data.py` | Raw files → annual table (1948–2025) → target moments |
| `iid_models.py` | M0–M3: closed-form Rf, premium, volatility, P/D, SDF volatility; inverse helpers (γ for a premium, β for a risk-free rate) |
| `lrr.py` | M4–M5: persistent growth + stochastic volatility, exact grid solution and simulation; calibration to the data's autocorrelation |
| `predict.py` | Predictive regressions of future excess returns (data and simulated M5), Newey–West, out-of-sample R² |
| `experiments.py` | Experiments E1–E8 and the Section 5 model-vs-data table |
| `main.py` | Runs everything; writes CSV tables and PNG charts to `outputs/` |
| `app.py` | Streamlit app: one tab per part of the analysis, sliders on the left, chart on the right |
| `tests/` | Verification: closed forms vs Monte Carlo; long-run-risk solver vs i.i.d. engine and Euler equation |
| `docs/derivations.md` | Derivation of every equation used, mapped to the code |

## Experiments

| | Question | Model |
|---|---|---|
| E1 | Does raising risk aversion fix the premium? What happens to the risk-free rate? | M0 |
| E2 | What patience β would bring the risk-free rate back down? | M0 |
| E3 | Hansen–Jagannathan bound: minimum SDF volatility | M0 |
| E4 | How does covariance with consumption affect prices? | M0 |
| E5 | Epstein–Zin: what does the EIS ψ change? | M1 |
| E6 | Disasters: which probabilities and sizes match both targets? | M2, M3 |
| E7 | Persistence: does long-run risk raise the premium, and only with Epstein–Zin? | M4, M5 |
| E8 | What do macro and valuation variables say about the expected premium today? | data, M5 |

## Headline results (from `python main.py`)

- Matching the 7.1% premium under CRRA needs γ ≈ 107; at that γ the risk-free rate is ≈ 82%, and
  restoring 0.82% would need β ≈ 2.2. The HJ bound alone forces γ ≥ 34.
- Epstein–Zin with i.i.d. growth lowers the risk-free rate but leaves the premium at γσ².
- Disasters (CRRA, γ = 4, leverage 3) match both targets with rarer, larger disasters
  (p ≈ 1–1.75%, b ≈ 38–45%).
- Persistence raises the premium only under Epstein–Zin (about 3×), and makes P/D volatile.
- A high P/D (86 in Dec 2025) predicts a below-average premium (~2.1%/yr over 5 years), but the
  forecast fails out of sample; M5 generates a dividend-yield regression close to the data's.

## Data (`data/raw/`)

| File | Source | Used for |
|---|---|---|
| `consumption_fredgraph.csv` | BEA via FRED: real PCE per capita, nondurables (`A796RX0Q048SBEA`) + services (`A797RX0Q048SBEA`), annual averages | Model input: μ, σ of consumption growth |
| `pce_price_index.csv` | BEA via FRED: PCE chain-type price index (`DPCERG3A086NBEA`) | Converts returns to real |
| `ff_research_factors.csv` | [Kenneth French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html), Fama/French 3 Factors (annual) | Target: market return, T-bill rate |
| `shiller_ie_data.xls` | [Robert Shiller, online data](http://www.econ.yale.edu/~shiller/data.htm) | Target: price–dividend ratio |

Disaster parameters (p ≈ 3.5%/yr, mean size ≈ 22%) come from Barro, R. J., and J. F. Ursúa (2008),
"Macroeconomic Crises since 1870", *Brookings Papers on Economic Activity* ([NBER w13940](https://www.nber.org/papers/w13940)).
The paper itself is not included in the repo.

## Optional data

`predict.py` also uses the term and default spreads if you add `data/raw/fred_rates.csv`:
on FRED, add series `GS10`, `TB3MS`, `BAA`, `AAA` to one graph and download the CSV.

## Conventions

- Annual frequency; all rates are decimals; "log" = continuously compounded.
- Real return = (1 + nominal) / (1 + inflation) − 1, using the PCE price index.
- Leverage `lam` scales dividend *shocks*, not average dividend growth (Bansal–Yaron convention).
- Disasters are absent from the post-war U.S. sample, so μ and σ are treated as normal-times growth.
