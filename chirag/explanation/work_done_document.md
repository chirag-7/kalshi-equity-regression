# Work Done Document — Technology Sector Analysis

**Project:** Do Prediction Markets Capture Information Relevant to Equity Returns? Evidence from Kalshi's Federal Reserve Rate Expectations  
**Course:** STAT GU4205 / GR5205 — Linear Regression Models (Fall 2026)  
**Author:** Chirag Mahaveer Chivate (`cc5556`)  
**Code:** [`code/tech_analysis.py`](../code/tech_analysis.py) | **Processed Panel:** [`data/processed/tech_daily_panel.csv`](../data/processed/tech_daily_panel.csv)

---

## 1. Overview: Scope, Data, Factors, and Models

### What I Did
My part repeats the team's small-cap analysis for the **technology sector** (`XLK` vs. `SPY`) using standard STAT GU4205/GR5205 linear regression methods:
- Built a matched **1,143-day tech panel** on the exact same sample as Aanchal's small-cap panel.
- Produced all **tech descriptive statistics, CPI comparisons, Pearson correlation tests, and plots**.
- Estimated all **4 nested OLS models**, Extra Sums of Squares / General Linear $F$-tests, linear-combination test, model selection ($R^2$, $\text{Adj } R^2$, $AIC_p$, Mallows' $C_p$), diagnostics (including **Normal Q-Q plot**, VIF, Breusch-Pagan, Shapiro-Wilk, Cook's $D$, DFFITS, DFBETAS), and chronological **MSPR vs. MSE** validation.

### Data, Period, and Timestamp Check
- **Tech ETF:** **`XLK`** ($Y_t^{\text{tech}} = R_{XLK,t} - R_{SPY,t}$), matching our submitted Project Description PDF.
- **Controls & Events:** Market excess return (`Mkt-RF`, Fama-French), 2-year Treasury yield (`DGS2`, FRED), VIX (`VIXCLS`, FRED), Kalshi daily implied Fed rate (Diercks–Katz–Wright archive), and BLS CPI / FOMC dates.
- **Sample:** **Dec 2, 2021 – Sep 30, 2026** (**1,143 trading days**, **40 FOMC meeting cycles**, **54 CPI days**, **1,089 non-CPI days**). Ends Sep 30, 2026 due to the Fama-French file; excludes 39 FOMC decision days and 29 days with missing pairs/controls.
- **Cross-Check:** Zero missing or duplicate dates across `SPY`, `IWM`, `XLK`; recomputed `SPY` returns match `daily_eda_candidate.csv` within $1.8 \times 10^{-15}$; `meeting_date > date` holds for every row.
- **Timestamp Caveat (`timestamp_aligned = False`):** The source Kalshi daily series uses **UTC days** rather than **16:00 ET equity closes**. All results are observational daily associations, not intraday-synchronized causal effects.

### Factors & Model Choice (Why Not Fewer, Why Not More?)
- **Outcome:** $Y_t^{\text{tech}} = R_{XLK,t} - R_{SPY,t}$ (daily tech outperformance over the S&P 500, in percentage points).
- **Controls:**
  - $M_t$ (`market_excess_pct`): Controls for tech's higher market beta relative to SPY.
  - $\Delta T_t$ (`yield2_change_bps`): 2-year Treasury yield change — the standard bond-market rate benchmark, testing if Kalshi adds anything *extra*.
  - $\Delta V_t$ (`vix_change_points`): Controls for daily volatility shocks.
- **Variables of Interest:** $C_t$ (`kalshi_easing_bps`, positive = lower expected Fed rate for the same next FOMC meeting), $D_t$ (`cpi_day`, 1 on CPI days), and $C_t D_t$ (interaction).
- **Why not fewer?** Regressing $Y_t^{\text{tech}}$ on $C_t$ alone creates omitted variable bias from market moves ($M_t$), bond yields ($\Delta T_t$), and volatility ($\Delta V_t$).
- **Why not more?** Extra style factors (like `SMB`/`HML`) overlap with the outcome itself, and with 54 CPI days and correlated controls ($r(M, \Delta V) = -0.781$, $r(C, \Delta T) = -0.471$), adding more variables inflates VIFs and risks overfitting.

---

## 2. Descriptive Statistics

*(Tables: `results/tables/01`–`03`; Figures: `01_tech_cumulative_performance.png`, `02_tech_kalshi_scatter_cpi.png`, `03_tech_correlation_heatmap.png`)*

### Summary Statistics ($N = 1,143$)

| Statistic | $Y_t^{\text{tech}}$ (`XLK-SPY`, pp) | $Y_t^{\text{small}}$ (`IWM-SPY`, pp) | $C_t$ (Kalshi, bp) | $M_t$ (Mkt-RF, %) | $\Delta T_t$ (2Y, bp) | $\Delta V_t$ (VIX, pts) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Mean** | **0.026** | -0.020 | -0.044 | 0.033 | 0.422 | -0.001 |
| **SD** | **0.789** | 0.746 | 1.784 | 1.118 | 7.012 | 1.724 |
| **Median** | **0.054** | -0.035 | 0.000 | 0.030 | 0.000 | -0.120 |
| **Minimum** | **-4.082** | -2.737 | -15.306 | -5.920 | -57.000 | -18.710 |
| **5th pctl** | **-1.255** | -1.167 | -2.296 | -1.726 | -10.000 | -2.256 |
| **25th pctl** | **-0.411** | -0.508 | -0.510 | -0.510 | -3.000 | -0.730 |
| **75th pctl** | **0.477** | 0.436 | 0.510 | 0.650 | 4.000 | 0.600 |
| **95th pctl** | **1.226** | 1.195 | 2.296 | 1.760 | 11.000 | 2.559 |
| **Maximum** | **3.823** | 4.457 | 11.990 | 9.650 | 34.000 | 15.290 |
| **Skewness** | **-0.075** | 0.536 | -0.329 | 0.182 | -0.589 | 0.332 |
| **Excess Kurtosis** | **2.268** | 2.053 | 16.390 | 6.839 | 6.105 | 25.046 |

- **Cumulative Returns (Dec 1, 2021 – Sep 30, 2026):** `XLK` **+144.1%**, `SPY` **+81.0%**, `IWM` **+38.6%**.
- **CPI vs. Non-CPI Days:** On CPI days ($N = 54$), mean $|C_t|$ more than doubles (**2.178** vs. **0.898 bp**). Tech's average relative return is higher (**+0.240** vs. **+0.015 pp**, Welch $p = 0.061$), while tech SD barely changes (**0.844** vs. **0.785 pp**, Levene $p = 0.720$) — unlike small caps, whose SD jumps from **0.722** to **1.131 pp**.
- **Pearson Correlations with $Y_t^{\text{tech}}$ ($t = r\sqrt{n-2}/\sqrt{1-r^2}$):** Strong with market excess return ($r = +0.527$, $t = 20.95$, $p < 10^{-81}$) and VIX change ($r = -0.384$, $t = -14.05$, $p < 10^{-40}$); near-zero with Kalshi ($r = -0.028$, $t = -0.96$, $p = 0.336$) and 2Y yield ($r = +0.015$, $t = 0.50$, $p = 0.619$).

---

## 3. Model-by-Model Sequential OLS Results

All 4 nested models are fit by standard OLS on the exact same sample ($N = 1,143$). Full OLS output tables are saved in `results/tables/ols_summary_model_1.txt`–`4.txt`.

---

### Model 1 — Controls Only

$$Y_t^{\text{tech}} = \alpha + \beta_M M_t + \beta_T \Delta T_t + \beta_V \Delta V_t + \varepsilon_t$$

- **Tested:** Overall significance of conventional controls ($H_0: \beta_M = \beta_T = \beta_V = 0$).

| Term | Estimate | SE | $t$-stat | $p$-value | 95% CI |
| :--- | ---: | ---: | ---: | ---: | :---: |
| Intercept ($\alpha$) | 0.0114 | 0.0199 | 0.57 | 0.566 | $[-0.0276,\; 0.0504]$ |
| Market excess return ($M_t$) | **0.4136** | 0.0286 | **14.47** | **$1.12 \times 10^{-43}$** | $[0.3575,\; 0.4697]$ |
| 2-year yield change ($\Delta T_t$) | 0.0023 | 0.0029 | 0.80 | 0.421 | $[-0.0033,\; 0.0079]$ |
| VIX change ($\Delta V_t$) | 0.0345 | 0.0186 | 1.85 | 0.064 | $[-0.0020,\; 0.0710]$ |

- **Fit:** $p = 4$, $SSE = 511.917$, $MSE = 0.4494$, $R^2 = 0.2802$, $\text{Adj } R^2 = 0.2783$, $AIC_p = -910.11$, Mallows' $C_p = 6.34$, Overall $F(3, 1139) = 147.79$ ($p = 6.9 \times 10^{-81}$).
- **Result:** Market excess return ($M_t$) drives almost all of the 28.0% explained variance (+0.414 pp per +1% market return). Neither 2Y yield changes nor VIX changes are significant at 5%.

---

### Model 2 — Add Kalshi Repricing ($C_t$)

$$Y_t^{\text{tech}} = \alpha + \beta_M M_t + \beta_T \Delta T_t + \beta_V \Delta V_t + \eta C_t + \varepsilon_t$$

- **Tested (M1 $\to$ M2):** Does Kalshi add explanatory power beyond controls? ($H_0: \eta = 0$).

| Term | Estimate | SE | $t$-stat | $p$-value | 95% CI |
| :--- | ---: | ---: | ---: | ---: | :---: |
| Intercept ($\alpha$) | 0.0114 | 0.0199 | 0.57 | 0.567 | $[-0.0276,\; 0.0504]$ |
| Market excess return ($M_t$) | **0.4157** | 0.0287 | **14.49** | **$8.94 \times 10^{-44}$** | $[0.3594,\; 0.4720]$ |
| 2-year yield change ($\Delta T_t$) | 0.0010 | 0.0032 | 0.32 | 0.747 | $[-0.0053,\; 0.0074]$ |
| VIX change ($\Delta V_t$) | 0.0364 | 0.0188 | 1.94 | 0.052 | $[-0.0004,\; 0.0732]$ |
| **Kalshi easing ($C_t$, $\eta$)** | **-0.0109** | **0.0127** | **-0.86** | **0.391** | **$[-0.0358,\; 0.0140]$** |

- **General Linear $F$-test (M1 $\to$ M2):** Extra $SSR = 0.331$, $F(1, 1138) = 0.74$ ($p = 0.391$).
- **Fit:** $p = 5$, $SSE = 511.586$, $MSE = 0.4495$, $R^2 = 0.2807$, $\text{Adj } R^2 = 0.2781$ ($\Delta = -0.0002$), $AIC_p = -908.85$, Mallows' $C_p = 7.60$.
- **Result:** **Fail to reject $H_0: \eta = 0$.** Adding Kalshi does not improve fit ($\text{Adj } R^2$ falls slightly and $AIC_p$ / $C_p$ worsen).

---

### Model 3 — Add CPI Announcement-Day Indicator ($D_t$)

$$Y_t^{\text{tech}} = \alpha + \beta_M M_t + \beta_T \Delta T_t + \beta_V \Delta V_t + \eta C_t + \delta D_t + \varepsilon_t$$

- **Tested (M2 $\to$ M3):** Does average tech relative return shift on CPI release days? ($H_0: \delta = 0$).

| Term | Estimate | SE | $t$-stat | $p$-value | 95% CI |
| :--- | ---: | ---: | ---: | ---: | :---: |
| Intercept ($\alpha$) | 0.0019 | 0.0204 | 0.09 | 0.924 | $[-0.0380,\; 0.0419]$ |
| Market excess return ($M_t$) | **0.4178** | 0.0287 | **14.57** | **$3.14 \times 10^{-44}$** | $[0.3615,\; 0.4740]$ |
| 2-year yield change ($\Delta T_t$) | 0.0011 | 0.0032 | 0.36 | 0.722 | $[-0.0052,\; 0.0074]$ |
| VIX change ($\Delta V_t$) | **0.0387** | 0.0188 | **2.06** | **0.039\*** | $[0.0019,\; 0.0755]$ |
| Kalshi easing ($C_t$, $\eta$) | -0.0102 | 0.0127 | -0.80 | 0.422 | $[-0.0351,\; 0.0147]$ |
| **CPI day ($D_t$, $\delta$)** | **+0.1986** | **0.0935** | **+2.12** | **0.034\*** | **$[0.0151,\; 0.3822]$** |

- **General Linear $F$-test (M2 $\to$ M3):** Extra $SSR = 2.020$, $F(1, 1137) = 4.51$ ($p = 0.034$).
- **Fit:** $p = 6$, $SSE = 509.565$, $MSE = 0.4482$ (**lowest**), $R^2 = 0.2835$, $\text{Adj } R^2 = 0.2803$ (**highest**), $AIC_p = -911.38$ (**best**), Mallows' $C_p = 5.09$ (**best**, below $p = 6$).
- **Result:** **Reject $H_0: \delta = 0$ at 5%.** Tech outperforms SPY by **+0.20 pp** on CPI days after controlling for market returns, 2Y yields, VIX, and Kalshi. **Model 3 is the preferred model** by $\text{Adj } R^2$, $AIC_p$, and Mallows' $C_p$.

---

### Model 4 — Add Kalshi $\times$ CPI Interaction ($C_t D_t$)

$$Y_t^{\text{tech}} = \alpha + \beta_M M_t + \beta_T \Delta T_t + \beta_V \Delta V_t + \eta C_t + \delta D_t + \lambda (C_t \cdot D_t) + \varepsilon_t$$

- **Tested:**
  1. Interaction (M3 $\to$ M4): Does the Kalshi slope differ on CPI days? ($H_0: \lambda = 0$).
  2. Linear combination ($\psi = \mathbf{c}^T\boldsymbol{\beta} = \eta + \lambda$): Is the total Kalshi slope on CPI days non-zero? ($H_0: \eta + \lambda = 0$).
  3. Joint test (M1 $\to$ M4): $H_0: \eta = \delta = \lambda = 0$.

| Term | Estimate | SE | $t$-stat | $p$-value | 95% CI |
| :--- | ---: | ---: | ---: | ---: | :---: |
| Intercept ($\alpha$) | 0.0019 | 0.0204 | 0.09 | 0.926 | $[-0.0381,\; 0.0419]$ |
| Market excess return ($M_t$) | **0.4172** | 0.0287 | **14.52** | **$5.74 \times 10^{-44}$** | $[0.3609,\; 0.4736]$ |
| 2-year yield change ($\Delta T_t$) | 0.0011 | 0.0032 | 0.35 | 0.729 | $[-0.0052,\; 0.0074]$ |
| VIX change ($\Delta V_t$) | **0.0388** | 0.0188 | **2.07** | **0.039\*** | $[0.0020,\; 0.0757]$ |
| Kalshi easing, non-CPI ($\eta$) | -0.0120 | 0.0139 | -0.86 | 0.391 | $[-0.0393,\; 0.0154]$ |
| **CPI day ($D_t$, $\delta$)** | **+0.2009** | **0.0939** | **+2.14** | **0.033\*** | **$[0.0167,\; 0.3851]$** |
| **Kalshi $\times$ CPI ($\lambda$)** | **+0.0088** | **0.0286** | **+0.31** | **0.759** | **$[-0.0473,\; 0.0648]$** |

- **General Linear $F$-test (M3 $\to$ M4):** Extra $SSR = 0.042$, $F(1, 1136) = 0.094$ ($p = 0.759$).
- **Linear Combination Test ($\psi = \eta + \lambda$, Total CPI-Day Slope):** $\hat{\psi} = -0.0032$ pp/bp, SE $= 0.0261$, $t = -0.12$ ($df = 1136$), **$p = 0.903$**, 95% CI $[-0.0545,\; +0.0481]$.
- **Joint $F$-test (M1 $\to$ M4):** Extra $SSR = 2.394$, $F(3, 1136) = 1.78$ ($p = 0.149$).
- **Fit:** $p = 7$, $SSE = 509.523$, $MSE = 0.4485$, $R^2 = 0.2836$, $\text{Adj } R^2 = 0.2798$, $AIC_p = -909.47$, Mallows' $C_p = 7.00$.
- **Result:** **Fail to reject $H_0: \lambda = 0$ and $H_0: \eta + \lambda = 0$.** There is no evidence of a different or non-zero Kalshi slope on CPI days; the +0.20 pp CPI intercept shift stays significant.

---

## 4. Diagnostics, Influential Observations, and Validation (MSPR vs. MSE)

*(Tables: `results/tables/05`–`08`; Diagnostic Panel: `results/figures/04_tech_model4_diagnostics.png`)*

### Regression Diagnostics (Model 4)
- **Linearity & Constant Variance:** Residuals vs. Fitted and Scale-Location plots show no curvature or funneling; **Breusch-Pagan** $LM = 2.40$ ($p = 0.880$) confirms constant variance. Because constant variance holds and daily returns take negative values, **no Box-Cox transformation** is applied to $Y_t^{\text{tech}}$.
- **Normality (Normal Q-Q Plot & Shapiro-Wilk):** The **Normal Q-Q plot** (`04_tech_model4_diagnostics.png`, panel b) follows the straight line closely in the center with symmetric **heavy tails** (Shapiro-Wilk $W = 0.978$, $p = 4.5 \times 10^{-12}$; excess kurtosis $= 2.15$), which is typical of daily stock returns. With $N = 1,143$, OLS $t$- and $F$-inference remains reliable by the Central Limit Theorem.
- **Multicollinearity (VIF):** `vix_change_points` = `2.67`, `market_excess_pct` = `2.63`, `kalshi_easing_bps` = `1.57`, `yield2_change_bps` = `1.29`, `kalshi_cpi_interaction` = `1.27`, `cpi_day` = `1.01`. All VIFs $< 3$ — no multicollinearity issue.
- **Influential Observations (Leverage, Cook's $D$, DFFITS, DFBETAS):** 62 days exceed $D_i > 4/n = 0.0035$, with **max Cook's $D = 0.0541$** (`2026-06-05`, well below the 0.5 severe-influence benchmark). Refitting Model 4 without those 62 days ($N = 1,081$) leaves all conclusions unchanged: $\hat{\eta} = -0.0058$ ($p = 0.675$), $\hat{\lambda} = +0.0418$ ($p = 0.539$), CPI total slope $= +0.0359$ ($p = 0.593$), and CPI-day intercept $\hat{\delta} = +0.2681$ ($p = 0.014$).

### Model Validation: Chronological MSPR vs. MSE (32 Train / 8 Test FOMC Cycles)

| Model | Train $MSE$ ($N=922$) | Test $MSPR$ ($N=221$) | $MSPR / MSE$ | Test $RMSE$ (pp) | Out-of-Sample $R^2$ |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Model 1 (Controls) | 0.3333 | 0.9481 | 2.84 | 0.974 | 0.2192 |
| Model 2 (+ Kalshi) | 0.3334 | 0.9479 | 2.84 | 0.974 | 0.2194 |
| Model 3 (+ CPI) | **0.3319** | 0.9465 | 2.85 | 0.973 | 0.2205 |
| Model 4 (+ Interaction) | 0.3323 | **0.9465** | 2.85 | 0.973 | 0.2205 |

- **Interpretation:** Training on `2021-12-02` to `2025-10-28` and testing on `2025-10-30` to `2026-09-30` gives an out-of-sample $R^2$ of **22.1%** (vs. 28.4% full-sample). The $MSPR / MSE = 2.85$ ratio is driven by a **2.53× jump in tech return variance** during late 2025–2026 ($\text{Var}(Y_{\text{test}}) = 1.217$ vs. $\text{Var}(Y_{\text{train}}) = 0.481$), not model overfitting. Adding Kalshi barely changes MSPR ($0.9481 \to 0.9465$).

---

## 5. Conclusion & Interpretation

1. **Main Finding:** Daily Kalshi Fed-rate repricing has **no statistically significant incremental association** with tech-sector relative returns (`XLK - SPY`) on regular days ($\hat{\eta} = -0.0120$, $p = 0.391$) or CPI days ($\hat{\eta} + \hat{\lambda} = -0.0032$, $p = 0.903$) once market returns, 2-year yields, and VIX are controlled for. Removing influential days does not change this result.
2. **What Matters Instead:** Tech relative returns are driven primarily by **market beta** ($M_t$: $+0.417$ pp per +1% market move, $p < 10^{-43}$) plus a significant **+0.20 pp average outperformance on CPI days** ($\hat{\delta} = +0.1986$, $p = 0.034$), making **Model 3** the best specification by $\text{Adj } R^2$, $AIC_p$, and Mallows' $C_p$.
3. **Why Null & Key Caveat:** Economically, `XLK` overlaps heavily with `SPY` and responds more to broad equity risk/earnings than marginal next-meeting rate odds. Methodologically, because the daily Kalshi data uses UTC days (`timestamp_aligned = False`) instead of 16:00 ET equity closes, timing mismatch may attenuate the estimated slope toward zero.
