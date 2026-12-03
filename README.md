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
| `measurement.py` | Converts model consumption into year-average growth, as BEA measures it; timing statistics |
| `iid_models.py` | M0–M3: closed-form Rf, premium, volatility, P/D, SDF volatility; simulation; inverse helpers |
| `lrr.py` | M4–M5: persistent growth + stochastic volatility; exact grid solution with convergence and Euler-error checks; simulation |
| `calibrate.py` | Fit comparison: each model's best plausible fit (γ ≤ 10, β ≤ 1) to the risk-free rate and premium; untargeted tests and percentiles (cached in `outputs/fits.pkl`; refit with `python calibrate.py --refit`) |
| `predict.py` | Predictive regressions of future excess returns (data and simulated M5), Newey–West, out-of-sample R² |
| `experiments.py` | Mechanism experiments E1–E8, disaster samples and size distribution, robustness, accuracy tables |
| `main.py` | Runs everything; writes CSV tables and PNG charts to `outputs/` |
| `app.py` | Streamlit app: sliders on the left, chart on the right; fitted and explore modes |
| `tests/` | Closed forms vs Monte Carlo; long-run-risk solver vs i.i.d. engine and Euler equation |

## Two kinds of evidence

- **Mechanism experiments (E1–E7):** parameters fixed, one dial moved, to show *why*.
- **Fit comparison (`calibrate.py`):** outside evidence fixes μ, σ, persistence, leverage (λ = 3),
  EIS (ψ = 1.5) and disasters (p = 3.5%, b = 22%). Each model then chooses γ ≤ 10 and β ≤ 1 to hit
  the **two targeted moments** (mean risk-free rate and premium). Everything else is an
  **untargeted test**, with the data located in each model's distribution of 78-year samples.

## Experiments

| | Question | Model |
|---|---|---|
| E1 | Raising risk aversion: what happens to the premium and the risk-free rate? | M0 |
| E2 | What patience β would match the risk-free rate? | M0 |
| E3 | Hansen–Jagannathan bound: minimum SDF volatility | M0 |
| E4 | Same expected payoff, different covariance with consumption: how do prices differ? | M0 |
| E5 | Epstein–Zin: what does the EIS ψ change? | M1 |
| E6 | Disasters: probability and size, disaster-free samples, size distribution | M2, M3 |
| E7 | Persistence: does long-run risk raise the premium, and only with Epstein–Zin? | M4, M5 |
| E8 | What do macro and valuation variables say about the expected premium today? | data, M5 |

## Write-up

Results and interpretation, derivations of every equation, and the oral-defence answers are in the
group's Claude Doc (tabs: Results, Assumptions, Derivations, Defence Q&A, Walkthrough): https://claude.ai/artifact/7oXY4hVEKQSy1k18r5PdgC

## Headline results (from `python main.py`)

- **The trade-off:** matching the 7.1% premium under CRRA needs γ ≈ 107. The risk-free rate first rises
  with γ (peak ≈ 58% at γ ≈ 59), then falls, returning to the data only at γ ≈ 118, where the premium
  overshoots. Below that, matching the rate needs β > 1. The HJ bound alone requires γ ≥ 28.
- **Best plausible fits (γ ≤ 10, β ≤ 1):**
  - CRRA gives up the premium (≈ 0%).
  - Epstein–Zin with i.i.d. growth: 0.8%.
  - Disasters hit both targets (γ = 5.45), but only in a disaster-free sample, which has a 6% chance,
    and with 5% return volatility instead of 17%.
  - Epstein–Zin + long-run risk: risk-free rate exact, premium 4.5%, P/D level and predictability
    right, return volatility too low (rejected).
- **Persistence raises the premium only with Epstein–Zin** (0.6% → 2.5% at fixed parameters).
- **Disaster pricing depends on the size distribution:** same 22% mean, more spread → premium 4.5% → 9.4%.
- **Expected premium today:** December 2025's P/D of 86 implies ≈ 2.1% a year over five years
  (history 6.7%), but such forecasts fail out of sample.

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
- **Consumption timing:** BEA consumption is a year average. Models are simulated and their
  consumption measured the same way (`measurement.py`). True σ = 1.80% gives the measured 1.47%.
  γ-needed uses next-year growth (same-plus-next-year: 117).
- Leverage `lam` scales dividend *shocks*, not average dividend growth (Bansal–Yaron convention).
- Disasters are absent from the post-war U.S. sample, so μ and σ describe normal times, and disaster
  models are compared with the data on disaster-free samples.

## Scope

The proposal's 1929–2025 robustness sample is **out of scope**: it needs annual BEA per-capita data
back to 1929, which we did not obtain. Heterogeneous agents and habit formation are discussed, not
modelled.
