# MEAP: Macroeconomics and Equilibrium Asset Pricing
## 1. Setup and running

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

| Command | What it does | Time |
|---|---|---|
| `python calibrate.py --refit` | Refits all six models (γ ≤ 10, β ≤ 1) and saves `outputs/fits.pkl`. Optional: the fits are already included. | ~2 min |
| `python main.py` | Data → six models → experiments E1–E8 → every table and chart in `outputs/` | ~5 s |
| `streamlit run app.py` | Interactive app at `localhost:8501` | |
| `python -m pytest tests/` | Eight pricing checks (closed forms vs Monte Carlo, grid solver vs i.i.d. formulas, Euler equation) | ~1 min |

**To reproduce the report:** `calibrate.py --refit` → `main.py` → `pytest`.

**The app, tab by tab and model breakdown**:

| | Normal i.i.d. growth | + Rare disasters | + Persistent growth (long-run risk) |
|---|---|---|---|
| **CRRA** (one γ for risk and time) | **M0** Mehra–Prescott (1985) | **M2** Barro (2006) | **M4** control case |
| **Epstein–Zin** (separate γ and ψ) | **M1** Weil (1989) | **M3** Barro–Ursúa (2008) | **M5** Bansal–Yaron (2004) |


| Tab | Models | Shows |
|---|---|---|
| ① Risk-aversion trade-off | M0 | Covariance and prices; the CRRA trade-off between premium and risk-free rate; β needed |
| ② Epstein–Zin & disasters | M1, M2, M3 | Effect of ψ; disaster probability × size map; disaster-free samples; size spread |
| ③ Long-run risk | M4, M5 | Premium vs persistence, CRRA vs Epstein–Zin |
| ④ Model ladder | M0–M5 | Fitted comparison, untargeted tests and percentiles; explore mode |
| ⑤ Expected returns today | data, M5 | Predictive regressions and today's forecast |


---

## 2. Files

| File | Purpose |
|---|---|
| `data.py` | Raw files → annual table (1948–2025) → target moments |
| `measurement.py` | Turns model consumption into year-average growth, as BEA measures it; timing statistics |
| `iid_models.py` | M0–M3: closed-form risk-free rate, premium, volatility, P/D, SDF volatility; simulation; inverse helpers (`beta_for_rf`, `gamma_for_premium`) |
| `lrr.py` | M4–M5: persistent growth + stochastic volatility, solved exactly on a state grid; simulation; Euler-error checks |
| `calibrate.py` | Fits each model to the two targets; untargeted tests and percentiles in 1,000 simulated 78-year histories |
| `predict.py` | Predictive regressions (data and simulated M5); Newey–West errors; out-of-sample R² |
| `experiments.py` | Experiments E1–E8, robustness and accuracy tables |
| `main.py` | Runs everything; writes CSV and PNG files to `outputs/` |
| `app.py` | Streamlit app |
| `tests/` | `test_iid.py`, `test_lrr.py` |
| `outputs/` | All results. Key files: `fit_table.csv`, `fit_percentiles.csv`, `e6_peso.csv`, `e8_regressions_data.csv`, `fits.pkl` |

---

## 3. Data

**Sample:** 78 annual U.S. observations, 1948–2025, real, log returns unless stated.

| File (`data/raw/`) | Source | Used for |
|---|---|---|
| `consumption_fredgraph.csv` | BEA via FRED: real per-capita nondurables (`A796RX0Q048SBEA`) + services (`A797RX0Q048SBEA`) | Consumption growth: mean 1.90%, measured s.d. 1.47% |
| `pce_price_index.csv` | BEA via FRED: PCE chain-type price index (`DPCERG3A086NBEA`) | Deflates returns to real |
| `ff_research_factors.csv` | Kenneth French Data Library, Fama/French factors (annual) | Market return (Mkt−RF + RF) and 1-month T-bill |
| `shiller_ie_data.xls` | Robert Shiller, online data | December price ÷ annual dividends = P/D |
| `2008a_bpea_barro.pdf` | Barro and Ursúa (2008), *Brookings Papers on Economic Activity* | Disaster probability (3.5%/yr) and sizes (mean 22%, Table C1) |

**Construction choices:**
- Durables are excluded: they provide services over many years. Adding chained-dollar components is an approximation.
- The ex-post real T-bill return carries inflation and reinvestment risk; it stands in for the risk-free rate.
- Shiller's S&P Composite and French's market are different stock universes, so P/D is a valuation proxy.
- **Three ways to state the premium:** 7.10% (mean log), 8.85% (mean simple), 8.5% (ln E[R] − ln Rf, the formula's units). The standard error of the mean is about 1.9 points.

---

## 4. Experiments

**Two kinds of evidence:**
- **Mechanism experiments (E1–E8):** parameters fixed, one dial moved, to show *why*. These may go past plausible values.
- **Fit comparison (`calibrate.py`):** each model's best plausible attempt. Fixed from outside evidence: μ, σ, λ = 3, ψ = 1.5, p = 3.5%, b = 22%, persistence ρ = 0.95. Each model picks γ ≤ 10 and β between 0.90 and 1 to minimise (Rf − 0.82)² + (premium − 7.10)². Everything else is an untargeted test.

| | Question | Model | Key result |
|---|---|---|---|
| E1 | Raise risk aversion: what happens to the premium and the risk-free rate? | M0 | Premium needs γ ≈ 107. Rf peaks ≈ 58% at γ ≈ 59 and is back at the data only at γ ≈ 118 |
| E2 | What patience β matches the risk-free rate? | M0 | β ≈ 1.18 at γ = 10 (above 1) |
| E3 | Hansen–Jagannathan bound | M0 | Sharpe ratio 0.52 needs γ ≥ 28 |
| E4 | Same expected payoff, different covariance with consumption | M0 | Exposure b from −2 to +6: price falls $0.829 → $0.808, premium rises |
| E5 | What does the EIS ψ change? | M1 | ψ 0.1 → 1.5: Rf 19.40% → 3.03%; premium unchanged at 0.83% |
| E6 | Disasters: probability, size, disaster-free samples, size spread | M2, M3 | Calm sample: 6.21% chance; premium 7.08% calm vs 4.47% population |
| E7 | Does persistence raise the premium, and only with Epstein–Zin? | M4, M5 | ρ 0 → 0.95: EZ premium 0.57% → 2.46%; CRRA 0.57% → 0.08% |
| E8 | What do valuations say about the premium today? | data, M5 | D/P slope 0.076 (1 yr); Dec 2025 → 2.14%/yr over 5 years |

---

## 5. Summary of Findings

### Findings

- **Smooth consumption means little premium.** With normal growth, Epstein–Zin lowers the risk-free rate from 19.40% to 3.03%, but the premium on levered equity stays at 0.83%.
- **Rare disasters can match both average returns.** A 3.5% annual chance of a 22% loss matches the population premium and risk-free rate at γ = 6.88. But P/D is 11.1 against 39.5 in the data, and it never moves.
- **Long-run risk with Epstein–Zin does best:** 4.50% premium, 0.80% risk-free rate, moving valuations. Its weakness is the *size* of those movements: U.S. P/D volatility is above every one of 1,000 simulated 78-year histories.
- **What investors fear ≠ what moves prices.** A crash can earn a premium even in years it never arrives. For valuations to move, investors also need news that changes how they value future dividends.

### Comparing the six fitted models

| Model | Stock | Safe | Premium | Excess vol. | Mean P/D |
|---|---|---|---|---|---|
| U.S. data | 7.92% | 0.82% | 7.10% | 16.82% | 39.48 |
| M0 · CRRA, i.i.d. | 1.93% | 1.98% | −0.04% | 5.38% | 2,994 |
| M1 · EZ, i.i.d. | 2.42% | 1.59% | 0.83% | 5.38% | 192.40 |
| M2 · CRRA, disasters | 7.89% | 0.82% | 7.08% | 5.38% | 16.19 |
| M3 · EZ, disasters | 7.89% | 0.82% | 7.08% | 5.38% | 16.19 |
| M4 · CRRA, long-run risk | 3.39% | 3.74% | −0.35% | 9.76% | 67.49 |
| M5 · EZ, long-run risk | 5.30% | 0.80% | 4.50% | 12.18% | 30.47 |

Annual mean log returns. Disaster rows condition on no disaster during the 78 years; prices still reflect the chance of one. Source: `fit_table.csv`.

- **M0 fails twice.** The fit hits the caps (β = 1, γ = 1.05) and gives up the premium to get closer on the rate. P/D of 2,994 shows the other cost: when discounted growth nears one, distant dividends dominate the price.
- **M1** (γ = 10, β ≈ 0.994) fixes the rate but still misses the premium by 6.27 points.
- **M2 = M3.** With i.i.d. growth both SDFs have the form K·G^−γ. Once the risk-free rate fixes E[M], it fixes K. Average returns can't tell these preferences apart.
- **M4 isolates persistence under CRRA.** Next-year consumption correlation 0.30 and moving P/D, but a slightly negative premium. M5's extra 4.85 points over M4 include refitted preferences; E7 isolates the persistence channel itself.

### Which premium the disaster model targets

| Fit | γ | β (CRRA / EZ) | Population premium | Calm premium | P/D |
|---|---|---|---|---|---|
| Project fit · fixed 22% | 5.45 | 0.9947 / 0.9810 | 4.47% | 7.08% | 16.19 |
| Population fit · fixed 22% | 6.88 | 0.9683 / 0.9719 | 7.10% | 9.71% | 11.10 |
| Population fit · historical sizes | 3.59 | 0.9560 / 0.9571 | 7.10% | 9.88% | 10.88 |

All rows: λ = 3, p = 3.5%, 0.82% risk-free rate. Rows 2–3 are supplementary recalibrations with the same pricing engine.

- **Row 1** asks what a no-crash history would show. Its chance is (1 − 0.035)^78 = 6.21% (6.205% in 20,000 simulations). Calm volatility is about 5.4% against 16.8%.
- **Row 2** fits the full return distribution instead. It works within the caps, but predicts a higher calm premium and lower valuations. *The target you choose changes the risk aversion you infer.*
- **Row 3** uses Barro–Ursúa's 95 historical loss sizes (mean 21.92%) instead of one fixed size. Crash marginal utility (1 − b)^−γ is convex, so deep crashes carry extra weight, and the γ needed falls from 6.88 to 3.59.
- **All three predict a constant P/D:** neither disaster risk nor the growth distribution changes over time.

### Long-run risk and the limits of the fit

- **P/D:** M5's mean of 30.47 is much closer to 39.48 than the disaster model's 16.19. But the middle 95% of M5 histories has P/D volatility of 2.88–10.34, against 18.80 observed. Excess-return volatility is at the 99.4th percentile.
- **Timing:** M5's median same-year and next-year consumption correlations are 0.21 and 0.26. The U.S. next-year value of 0.32 is plausible on its own, but the jump from −0.03 to 0.32 is at the 98.8th percentile.
- **Persistence is decisive and hard to identify.** Averaging alone gives autocorrelation of 0.25. Measured U.S. growth has 0.47 through 2019 and 0.13 through 2025; we use 0.47. Persistence of 0.95 means a 13½-year half-life, so the result depends on investors treating growth news as long-lived.

### Interpretation

- **Average returns can't identify the mechanism.** Disasters (fear of a big loss now) and long-run risk (news about future consumption) can both match the averages. Valuation movements and consumption timing tell them apart: a constant P/D rules out i.i.d. disasters as a full account, and observed P/D volatility is extreme even under M5.
- **In-sample fit ≠ good forecasts.** The 1-year dividend-yield slope (0.076) is near M5's median. December 2025 valuations imply 2.14%/yr over five years, but the out-of-sample R² is −67.6% against the historical average.
- **Next step:** let the perceived disaster probability move over time, and test it on P/D volatility using evidence that doesn't come from the equity premium.
- **Scope:** one representative household, U.S. 1948–2025; longer history enters only through disaster sizes. The proposal's 1929 sample was dropped (no annual BEA per-capita data back to 1929). Heterogeneous households and habit formation are discussed, not modelled.

### References

- Bansal, R., and A. Yaron (2004). Risks for the long run. *Journal of Finance* 59, 1481–1509.
- Barro, R. J., and J. F. Ursúa (2008). Macroeconomic crises since 1870. *Brookings Papers on Economic Activity*, Spring, 255–335.
- Epstein, L. G., and S. E. Zin (1989). Substitution, risk aversion, and the temporal behavior of consumption and asset returns. *Econometrica* 57, 937–969.
- Hansen, L. P., and R. Jagannathan (1991). Implications of security market data for models of dynamic economies. *Journal of Political Economy* 99, 225–262.
- Mehra, R., and E. C. Prescott (1985). The equity premium: a puzzle. *Journal of Monetary Economics* 15, 145–161.
- Weil, P. (1989). The equity premium puzzle and the risk-free rate puzzle. *Journal of Monetary Economics* 24, 401–421.
- Working, H. (1960). Note on the correlation of first differences of averages in a random chain. *Econometrica* 28, 916–918.
