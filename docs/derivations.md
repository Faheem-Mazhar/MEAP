# Derivations

Every result in the project comes from one equation, $1 = E_t[M_{t+1}R_{t+1}]$. Each model changes
only one of two ingredients: **preferences** (the formula for the SDF $M$) or the **consumption
process** (the distribution of growth $G = C_{t+1}/C_t$). Equation numbers match the proposal.
The last section maps each result to the code.

**Notation.** $g = \ln G$ is log consumption growth; $\beta$ patience; $\gamma$ relative risk
aversion; $\psi$ elasticity of intertemporal substitution (EIS); log rates are continuously
compounded.

---

## 1. The spine (Lectures 2–3)

**Household optimality.** Give up one unit of consumption today ($u'(C_t)$ utils) to buy an asset
that pays $R_{t+1}$ next year (worth $\beta u'(C_{t+1})R_{t+1}$ utils). At the optimum the trade
cannot raise utility:

$$
u'(C_t) = \beta E_t\big[u'(C_{t+1})R_{t+1}\big].
$$

**SDF and pricing equation.** Divide by $u'(C_t)$:

$$
1 = E_t[M_{t+1}R_{t+1}], \qquad M_{t+1} = \beta\frac{u'(C_{t+1})}{u'(C_t)}.
$$

With CRRA utility $u(C) = C^{1-\gamma}/(1-\gamma)$, $u'(C) = C^{-\gamma}$, so
$M_{t+1} = \beta G_{t+1}^{-\gamma}$ — **equation (3)**.

**Risk-free rate.** $R_f$ is known in advance, so $1 = R_f E_t[M]$:

$$
R_f = \frac{1}{E_t[M]}.
$$

**Risk premium (equation 6).** Expand $1 = E[MR] = E[M]E[R] + \mathrm{cov}(M,R)$ and use
$E[M] = 1/R_f$:

$$
E[R] - R_f = -R_f\,\mathrm{cov}(M, R).
$$

An asset that pays off when $M$ is low (good times, high consumption) has negative covariance
with $M$, so it must offer a higher expected return.

**Hansen–Jagannathan bound (experiment E3).** Since $|\mathrm{cov}(M,R)| \le \sigma(M)\sigma(R)$,

$$
\frac{|E[R]-R_f|}{\sigma(R)} \le \frac{\sigma(M)}{E[M]}.
$$

The market's Sharpe ratio (0.52) is a lower bound on the volatility of *any* valid SDF. No model
is needed for this step.

---

## 2. The one tool: lognormal expectations

If $X \sim N(m, s^2)$ then $E[e^X] = e^{m + s^2/2}$. With $g \sim N(\mu, \sigma^2)$:

$$
E[G^x] = E[e^{xg}] = e^{x\mu + \frac12 x^2\sigma^2}.
$$

Almost every closed form below is this formula applied to a power of $G$.

---

## 3. M0 — CRRA with i.i.d. normal growth

**Risk-free rate (equation 5).** $E[M] = \beta E[G^{-\gamma}] = \beta e^{-\gamma\mu + \frac12\gamma^2\sigma^2}$, so

$$
\ln R_f = -\ln\beta + \gamma\mu - \tfrac12\gamma^2\sigma^2.
$$

Three terms: impatience ($-\ln\beta$), consumption smoothing ($\gamma\mu$: people expect to be richer
and want to borrow; the rate must rise to stop them), and precautionary saving
($-\frac12\gamma^2\sigma^2$: risk makes people save, pushing the rate down).

**Premium on any lognormal asset.** Apply $1 = E[MR]$ to an asset with $\ln R = r$ and to the
risk-free asset, and take logs:

$$
\ln E[R] - \ln R_f = \gamma\,\mathrm{cov}(g, r).
$$

For a claim to consumption itself, $r$ moves one-for-one with $g$, so $\mathrm{cov}(g,r) = \sigma^2$
and the premium is $\gamma\sigma^2$ — **equation (8)**. With $\sigma = 1.47\%$ this is only 0.02% per
unit of $\gamma$.

**Price of the consumption claim (equation 7).** The claim pays $C_{t+1} + P_{t+1}$, so
$P_t = E_t[M(C_{t+1} + P_{t+1})]$. Divide by $C_t$:

$$
\frac{P_t}{C_t} = E_t\Big[M\,G\Big(1 + \frac{P_{t+1}}{C_{t+1}}\Big)\Big].
$$

With i.i.d. growth tomorrow looks like today, so guess a constant ratio $k$:
$k = \beta E[G^{1-\gamma}](1+k)$, giving $k = \dfrac{\beta E[G^{1-\gamma}]}{1-\beta E[G^{1-\gamma}]}$.
A constant ratio is why i.i.d. models cannot produce a volatile P/D.

**The trade-off (experiments E1–E2).** Matching the premium with the observed covariance
requires $\gamma = (\text{premium} + \tfrac12\mathrm{Var})/\mathrm{cov} \approx 107$. The same
$\gamma$ enters equation (5) through $\gamma\mu$, giving $\ln R_f \approx 82\%$. Solving equation (5)
for the patience that would restore a 0.82% rate:

$$
\ln\beta = -\ln R_f^{\text{data}} + \gamma\mu - \tfrac12\gamma^2\sigma^2 \;\Rightarrow\; \beta \approx 2.2 \text{ at } \gamma = 107,
$$

and $\beta > 1$ at every $\gamma$. **The cause:** under CRRA, one parameter is both risk aversion and
the inverse of the EIS ($\psi = 1/\gamma$), so raising $\gamma$ to fix the premium also makes people
desperate to smooth consumption, which raises the risk-free rate.

**HJ bound under CRRA.** $\sigma(M)/E(M) = \sqrt{e^{\gamma^2\sigma^2}-1} \approx \gamma\sigma$, so the
bound needs $\gamma \ge 0.52/0.0147 \approx 35$ (34 with the exact formula) even if stocks were perfectly correlated with
consumption.

**Levered stock.** Dividends follow $g_d = \mu_d + \lambda(g - \mu)$: leverage $\lambda$ scales
shocks but not average growth. Writing $G_d = e^{g_d}$, the stock's price–dividend ratio is
$q/(1-q)$ with $q = E[M G_d]$, and $\ln E[R] - \ln R_f = \gamma\lambda\sigma^2$.

---

## 4. M1 — Epstein–Zin with i.i.d. normal growth

**Preferences (equation 9).**

$$
U_t = \Big[(1-\beta)C_t^{1-1/\psi} + \beta\big(E_t[U_{t+1}^{1-\gamma}]\big)^{\frac{1-1/\psi}{1-\gamma}}\Big]^{\frac{1}{1-1/\psi}}.
$$

$\gamma$ governs attitudes to risk across states; $\psi$ governs substitution across time. With
$\psi = 1/\gamma$ this is CRRA.

**SDF (equation 10).** Differentiating the recursion (Epstein and Zin, 1989) gives

$$
M = \beta^\theta G^{-\theta/\psi} R_w^{\theta-1}, \qquad \theta = \frac{1-\gamma}{1-1/\psi},
$$

where $R_w$ is the return on total wealth (the consumption claim). CRRA is $\theta = 1$.

**Solving with i.i.d. growth.** Guess $R_w = A\,G$ with $A$ constant. The wealth claim must satisfy
its own pricing equation:

$$1 = E[M R_w] = \beta^\theta A^\theta E\big[G^{\theta(1-1/\psi)}\big] = \beta^\theta A^\theta E[G^{1-\gamma}]
\;\Rightarrow\; A = \frac{1}{\beta\,E[G^{1-\gamma}]^{1/\theta}}.$$

Substituting back, $M = \beta^\theta A^{\theta-1}G^{-\gamma} \equiv K G^{-\gamma}$ (using
$-\theta/\psi + \theta - 1 = -\gamma$).

**Risk-free rate (equation 11).** $\ln R_f = -\ln K - \ln E[G^{-\gamma}]$. With the lognormal tool:

$$
\ln R_f = -\ln\beta + \frac{\mu}{\psi} - \frac{\sigma^2}{2}\Big[\gamma + \frac{\gamma-1}{\psi}\Big].
$$

Smoothing now enters as $\mu/\psi$, not $\gamma\mu$: a high EIS lowers the rate whatever $\gamma$ is.

**Premium.** $\ln E[R_w] - \ln R_f = \ln A + \ln E[G] + \ln K + \ln E[G^{-\gamma}]$. Since
$\ln A + \ln K = -\ln E[G^{1-\gamma}]$, this is
$\ln E[G] - \ln E[G^{1-\gamma}] + \ln E[G^{-\gamma}] = \gamma\sigma^2$, **the same as CRRA**.
So with i.i.d. growth, Epstein–Zin fixes the risk-free rate but not the premium (experiment E5).

---

## 5. M2, M3 — rare disasters

**Growth (equation 12).** $g = \mu + \sigma\varepsilon + d\ln(1-b)$ with $d = 1$ with probability
$p$. Normal times and the disaster are independent, so

$$
E[G^x] = e^{x\mu + \frac12x^2\sigma^2}\Big[1 - p + p\,E\big[(1-b)^x\big]\Big] \qquad\text{(equation 16)}.
$$

This is the only change. Every M0/M1 formula carries over with this $E[G^x]$.

**CRRA risk-free rate (equation 13).**

$$
\ln R_f = -\ln\beta + \gamma\mu - \tfrac12\gamma^2\sigma^2 - \ln\big[1 - p + p\,E(1-b)^{-\gamma}\big].
$$

$(1-b)^{-\gamma}$ is huge (for $b = 0.3$, $\gamma = 4$: about 4.2), so the last term is a large
precautionary-saving effect that pushes the rate down.

**Premium (equation 14).** For the consumption claim,
$\ln E[R] - \ln R_f = \ln E[G] + \ln E[G^{-\gamma}] - \ln E[G^{1-\gamma}]$. The normal parts give
$\gamma\sigma^2$; the disaster parts give $\ln\frac{(1-p+pE[1-b])(1-p+pE[(1-b)^{-\gamma}])}{1-p+pE[(1-b)^{1-\gamma}]}$.
Using $\ln(1+z) \approx z$ for small $p$:

$$
\ln E[R] - \ln R_f \approx \gamma\sigma^2 + p\,E\big[b\big((1-b)^{-\gamma} - 1\big)\big].
$$

A disaster is exactly when marginal utility $(1-b)^{-\gamma}$ explodes and the stock loses $b$, so a
small $p$ carries a large premium. Because $(1-b)^{-\gamma}$ is convex, large disasters matter far
more than their share. That is why a single average size understates the effect.

**M3** combines both: use the Epstein–Zin formulas of section 4 with equation (16):

$$R_f = \frac{1}{\beta\,E[G^{1-\gamma}]^{(1-\theta)/\theta}\,E[G^{-\gamma}]}, \qquad
E[R_w] = \frac{E[G]}{\beta\,E[G^{1-\gamma}]^{1/\theta}} \qquad\text{(equation 15)}.$$

---

## 6. M4, M5 — long-run risk (Bansal and Yaron, 2004)

**Growth with a persistent component.**

$$
g_{t+1} = \mu + x_t + \sigma_t\eta_{t+1}, \qquad x_{t+1} = \rho x_t + \varphi\sigma_t e_{t+1},
$$

$$\sigma_{t+1}^2 = \bar\sigma^2 + \nu(\sigma_t^2 - \bar\sigma^2) + \sigma_w w_{t+1}, \qquad
g_{d,t+1} = \mu_d + \lambda x_t + \lambda\sigma_t\eta_{t+1} + \varphi_d\sigma_t u_{t+1}.$$

$x$ is small, so annual growth looks almost i.i.d. (autocorrelation 0.13 in our data), but a shock
to $x$ moves expected growth for many years. We pick $\sigma$ and $\varphi$ so the model matches our
data's volatility and autocorrelation for any $\rho$:
$\mathrm{Var}(g) = \mathrm{Var}(x) + \sigma^2$ and $\mathrm{corr}(g_t, g_{t+1}) = \rho\,\mathrm{Var}(x)/\mathrm{Var}(g)$.

**Exact solution (what the code does).** Let $Z(s) = W/C$ be the wealth–consumption ratio in state
$s = (x, \sigma^2)$, so $R_w = G\,(1 + Z(s'))/Z(s)$. Putting this into $1 = E[MR_w]$ with the
Epstein–Zin SDF:

$$Z(s) = \beta\Big(E_s\big[G^{1-\gamma}(1 + Z(s'))^\theta\big]\Big)^{1/\theta},
\qquad M = \beta^\theta G^{-\gamma}\Big(\frac{1+Z(s')}{Z(s)}\Big)^{\theta-1}.$$

The code solves for $Z$ on a grid, then gets $R_f(s) = 1/E_s[M]$ and the price–dividend ratio
from the linear equation $V(s) = E_s[M\,G_d\,(1 + V(s'))]$. With $\rho = \varphi = 0$ this reproduces
section 4 exactly (checked in `tests/test_lrr.py`).

**Why persistence matters only with Epstein–Zin (log-linear intuition).** Approximate
$r_w \approx \kappa_0 + \kappa_1 z_{t+1} - z_t + g_{t+1}$ with $z = \ln Z = A_0 + A_1 x$. Matching
coefficients gives

$$
A_1 = \frac{1 - 1/\psi}{1 - \kappa_1\rho}.
$$

With $\psi > 1$, good news about growth raises wealth relative to consumption. The surprise in the
log SDF is then

$$
m_{t+1} - E_t m_{t+1} = -\gamma\sigma\eta_{t+1} \;-\; \Big(\gamma - \tfrac1\psi\Big)\frac{\kappa_1\varphi\sigma}{1-\kappa_1\rho}\,e_{t+1}.
$$

- The second term is the **price of long-run risk**. It is zero under CRRA ($\gamma = 1/\psi$), which
  is why M4 barely responds to persistence. It is large when $\gamma > 1/\psi$ (a preference for
  early resolution of uncertainty), and it grows as $\rho \to 1$ through $1/(1-\kappa_1\rho)$.
- The stock's exposure to the same shock is $\kappa_1\dfrac{\lambda - 1/\psi}{1-\kappa_1\rho}\varphi\sigma$,
  so its premium is approximately

$$
E[r - r_f] + \tfrac12\mathrm{Var} \approx \gamma\lambda\sigma^2 + \Big(\gamma - \tfrac1\psi\Big)\Big(\lambda - \tfrac1\psi\Big)\Big(\frac{\kappa_1\varphi\sigma}{1-\kappa_1\rho}\Big)^2.
$$

- **Valuations move.** $\ln(P/D)$ depends on $x$ and $\sigma_t^2$, so P/D is no longer constant (E7).
- **The premium varies over time.** Both terms scale with $\sigma_t^2$. When uncertainty is high the
  expected premium is high and prices are low, so a high dividend yield predicts high returns (E8).

---

## 7. Expected returns today (experiment E8)

The conditional premium $E_t[R_{t+1}] - R_{f,t}$ is constant in M0–M3: nothing observable
predicts it. In M5 it rises with $\sigma_t^2$. We test this with predictive regressions:

$$
\sum_{j=1}^{k}\big(r_{t+j} - r^f_{t+j}\big) = a + b\,z_t + \varepsilon_{t+k},
$$

with $z_t$ the log dividend yield, consumption volatility, consumption growth or the 10-year
yield; Newey–West standard errors for overlapping horizons; and the out-of-sample $R^2$ of Campbell
and Thompson (2008):
$R^2_{OOS} = 1 - \sum(y - \hat y)^2/\sum(y - \bar y_{\text{hist}})^2$, using only data available at
each date. The same regression run on M5's simulated 78-year histories shows what a researcher
living inside the model would find.

---

## 8. Where each result lives in the code

| Result | Code |
|---|---|
| Data moments, $\gamma$ needed from the data | `data.target_moments`, `data.gamma_needed_from_data` |
| $E[G^x]$ (equations 16, lognormal tool) | `iid_models.mgf` |
| $A$, $K$, $R_f$, premium, P/D (sections 3–5, equations 5, 7, 8, 11, 13–15) | `iid_models.solve` |
| $\beta$ needed, $\gamma$ needed | `iid_models.beta_for_rf`, `iid_models.gamma_for_premium` |
| Trade-off, HJ bound, covariance (E1–E4) | `experiments.e1_tradeoff` … `e4_covariance` |
| Long-run risk $Z$, $V$, $R_f(s)$ (section 6) | `lrr.solve`, `lrr.calibrate_to_data` |
| Predictive regressions (section 7) | `predict.run_regressions`, `predict.model_regressions` |
| Checks: closed forms vs Monte Carlo, LRR vs i.i.d. | `tests/test_iid.py`, `tests/test_lrr.py` |
