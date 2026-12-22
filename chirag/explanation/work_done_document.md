# Work Done Document — Technology Sector Analysis

**Project:** Do Prediction Markets Capture Information Relevant to Equity Returns? Evidence from Kalshi's Federal Reserve Rate Expectations  
**Course:** STAT GU4205 / GR5205 — Linear Regression Models (Fall 2026)  
**Author:** Chirag Mahaveer Chivate (`cc5556`)  
**Code:** [`code/tech_analysis.py`](../code/tech_analysis.py) | **Processed Panel:** [`data/processed/tech_daily_panel.csv`](../data/processed/tech_daily_panel.csv)

---

## 1. Overview: Scope, Data, Factors, and Models

### What I Did
My part repeats the team's small-cap analysis for the **technology sector** to test whether daily changes in Kalshi's Fed-rate expectations explain tech returns relative to the S&P 500 — and whether that relationship changes on CPI release days.
- Built a matched **1,143-day tech panel** on the exact same sample as Aanchal's small-cap panel.
- Produced all **tech descriptive statistics, CPI comparisons, correlations, and plots**.
- Estimated all **4 nested OLS models** with FOMC-clustered SEs, classical $F$-tests, diagnostics, chronological MSPR validation, and robustness checks.

### Data, Period, and Timestamp Check
- **Tech ETF:** **`XLK`** ($Y_t^{\text{tech}} = R_{XLK,t} - R_{SPY,t}$), matching our Project Description PDF. **`QQQ`** (from Karthic's branch) is also tested as a robustness check.
- **Controls & Events:** Market excess return (`Mkt-RF`, Fama-French), 2-year Treasury yield (`DGS2`, FRED), VIX (`VIXCLS`, FRED), Kalshi daily implied Fed rate (Diercks–Katz–Wright archive), and BLS CPI / FOMC dates.
- **Sample:** **Dec 2, 2021 – Sep 30, 2026** (**1,143 trading days**, **40 FOMC meeting cycles**, **54 CPI days**, **1,089 non-CPI days**). Ends Sep 30, 2026 due to the Fama-French file; excludes 39 FOMC decision days and 29 days with missing pairs/controls.
- **Cross-Check:** Zero missing/duplicate dates across `SPY`, `IWM`, `XLK`, `QQQ`; recomputed `SPY` returns match `daily_eda_candidate.csv` within $1.8 \times 10^{-15}$; `meeting_date > date` holds for every row.
- **Timestamp Caveat (`timestamp_aligned = False`):** The source Kalshi daily series uses **UTC days** rather than **16:00 ET equity closes**. All estimates are observational daily UTC-panel associations, not intraday-synchronized causal effects.

### Factors & Model Choice (Why Not Fewer, Why Not More?)
- **Outcome:** $Y_t^{\text{tech}} = R_{XLK,t} - R_{SPY,t}$ (daily tech outperformance over S&P 500, in percentage points).
- **Controls:**
  - $M_t$ (`market_excess_pct`): Controls for tech's higher market beta relative to SPY.
  - $\Delta T_t$ (`yield2_change_bps`): 2-year Treasury yield change — the standard bond-market rate benchmark, testing if Kalshi adds anything *extra*.
  - $\Delta V_t$ (`vix_change_points`): Controls for daily volatility shocks.
- **Variables of Interest:** $C_t$ (`kalshi_easing_bps`, positive = lower expected Fed rate for the same next FOMC meeting), $D_t$ (`cpi_day`, 1 on CPI days), and $C_t D_t$ (interaction).
- **Why not fewer?** Regressing $Y_t^{\text{tech}}$ on $C_t$ alone creates omitted variable bias from market moves ($M_t$), bond yields ($\Delta T_t$), and volatility ($\Delta V_t$).
- **Why not more?** Factors like `SMB`/`HML` overlap with the outcome itself (so `HML`, `RMW`, `CMA` are kept as sensitivity checks only), and with 40 FOMC clusters / 54 CPI days, adding extra correlated macro variables inflates VIFs and risks overfitting.

---

## 2. Descriptive Statistics

*(Tables: `results/tables/01`–`03`; Figures: `01_tech_cumulative_performance.png`, `02_tech_kalshi_scatter_cpi.png`, `03_tech_correlation_heatmap.png`)*

### Summary Statistics ($N = 1,143$)

| Statistic | $Y_t^{\text{tech}}$ (`XLK-SPY`, pp) | $Y_t^{\text{QQQ}}$ (`QQQ-SPY`, pp) | $Y_t^{\text{small}}$ (`IWM-SPY`, pp) | $C_t$ (Kalshi, bp) | $M_t$ (Mkt-RF, %) | $\Delta T_t$ (2Y, bp) | $\Delta V_t$ (VIX, pts) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Mean** | **0.026** | 0.006 | -0.020 | -0.044 | 0.033 | 0.422 | -0.001 |
| **SD** | **0.789** | 0.539 | 0.746 | 1.784 | 1.118 | 7.012 | 1.724 |
| **Median** | **0.054** | 0.028 | -0.035 | 0.000 | 0.030 | 0.000 | -0.120 |
| **Minimum** | **-4.082** | -2.219 | -2.737 | -15.306 | -5.920 | -57.000 | -18.710 |
| **5th pctl** | **-1.255** | -0.902 | -1.167 | -2.296 | -1.726 | -10.000 | -2.256 |
| **25th pctl** | **-0.411** | -0.305 | -0.508 | -0.510 | -0.510 | -3.000 | -0.730 |
| **75th pctl** | **0.477** | 0.325 | 0.436 | 0.510 | 0.650 | 4.000 | 0.600 |
| **95th pctl** | **1.226** | 0.838 | 1.195 | 2.296 | 1.760 | 11.000 | 2.559 |
| **Maximum** | **3.823** | 2.133 | 4.457 | 11.990 | 9.650 | 34.000 | 15.290 |
| **Skewness** | **-0.075** | -0.120 | 0.536 | -0.329 | 0.182 | -0.589 | 0.332 |
| **Excess Kurtosis** | **2.268** | 0.971 | 2.053 | 16.390 | 6.839 | 6.105 | 25.046 |

- **Cumulative Returns (Dec 1, 2021 – Sep 30, 2026):** `XLK` **+144.1%**, `QQQ` **+96.9%**, `SPY` **+81.0%**, `IWM` **+38.6%**.
- **CPI vs. Non-CPI Days:** On CPI days ($N = 54$), mean $|C_t|$ more than doubles (**2.178** vs. **0.898 bp**). Tech's average relative return is higher (**+0.240** vs. **+0.015 pp**, Welch $p = 0.061$), while tech SD barely changes (**0.844** vs. **0.785 pp**, Levene $p = 0.720$) — unlike small caps, whose SD jumps from **0.722** to **1.131 pp**.
- **Correlations with $Y_t^{\text{tech}}$:** Strong with `QQQ - SPY` ($r = +0.846$), market excess return ($r = +0.527$, $p < 10^{-81}$), and VIX change ($r = -0.384$, $p < 10^{-40}$); near-zero with Kalshi ($r = -0.028$, $p = 0.336$) and 2Y yield ($r = +0.015$, $p = 0.619$).

---

## 3. Model-by-Model Regression Results

All 4 models use the same sample ($N = 1,143$). Primary SEs are **clustered by FOMC meeting cycle** (40 clusters, $df = 39$); classical OLS $F$-tests and HAC(5) SEs confirm the same results.

---

### Model 1 — Controls Only

$$Y_t^{\text{tech}} = \alpha + \beta_M M_t + \beta_T \Delta T_t + \beta_V \Delta V_t + \varepsilon_t$$

- **Tested:** Baseline fit of conventional controls ($H_0: \beta_M = \beta_T = \beta_V = 0$).

| Term | Estimate | Clustered SE | Clustered $t$ | Clustered $p$ | 95% CI (Clustered) | OLS $p$ |
| :--- | ---: | ---: | ---: | ---: | :---: | ---: |
| Intercept ($\alpha$) | 0.0114 | 0.0213 | 0.54 | 0.595 | $[-0.0316,\; 0.0545]$ | 0.566 |
| Market excess return ($M_t$) | **0.4136** | 0.0407 | **10.15** | **$1.66 \times 10^{-12}$** | $[0.3312,\; 0.4960]$ | $1.12 \times 10^{-43}$ |
| 2-year yield change ($\Delta T_t$) | 0.0023 | 0.0045 | 0.51 | 0.611 | $[-0.0068,\; 0.0114]$ | 0.421 |
| VIX change ($\Delta V_t$) | 0.0345 | 0.0230 | 1.50 | 0.143 | $[-0.0121,\; 0.0811]$ | 0.064 |

- **Fit:** $SSE = 511.917$, $MSE = 0.4494$, $R^2 = 0.2802$, $\text{Adj } R^2 = 0.2783$, $AIC_p = -910.11$, $C_p = 6.34$, $F(3,1139) = 147.79$ ($p = 6.9 \times 10^{-81}$).
- **Result:** Market beta ($M_t$) drives almost all of the 28.0% explained variance (+0.414 pp per +1% market return). Neither 2Y yields nor VIX are significant once $M_t$ is controlled for.

---

### Model 2 — Add Kalshi Repricing ($C_t$)

$$Y_t^{\text{tech}} = \alpha + \beta_M M_t + \beta_T \Delta T_t + \beta_V \Delta V_t + \eta C_t + \varepsilon_t$$

- **Tested (M1 $\to$ M2):** Does Kalshi add explanatory power beyond controls? ($H_0: \eta = 0$).

| Term | Estimate | Clustered SE | Clustered $t$ | Clustered $p$ | 95% CI (Clustered) | OLS $p$ |
| :--- | ---: | ---: | ---: | ---: | :---: | ---: |
| Intercept ($\alpha$) | 0.0114 | 0.0214 | 0.53 | 0.597 | $[-0.0318,\; 0.0546]$ | 0.567 |
| Market excess return ($M_t$) | **0.4157** | 0.0417 | **9.97** | **$2.75 \times 10^{-12}$** | $[0.3314,\; 0.5000]$ | $8.94 \times 10^{-44}$ |
| 2-year yield change ($\Delta T_t$) | 0.0010 | 0.0051 | 0.20 | 0.840 | $[-0.0093,\; 0.0114]$ | 0.747 |
| VIX change ($\Delta V_t$) | 0.0364 | 0.0230 | 1.58 | 0.122 | $[-0.0101,\; 0.0830]$ | 0.052 |
| **Kalshi easing ($C_t$, $\eta$)** | **-0.0109** | **0.0153** | **-0.71** | **0.480** | **$[-0.0418,\; 0.0200]$** | **0.391** |

- **Nested Test (M1 $\to$ M2):** Extra $SSR = 0.331$, $F(1,1138) = 0.74$ ($p = 0.391$), Clustered $t = -0.71$ ($p = 0.480$), HAC(5) $p = 0.406$.
- **Fit:** $SSE = 511.586$, $MSE = 0.4495$, $R^2 = 0.2807$, $\text{Adj } R^2 = 0.2781$ ($\Delta = -0.0002$), $AIC_p = -908.85$, $C_p = 7.60$.
- **Result:** **Fail to reject $H_0: \eta = 0$.** Kalshi adds no significant explanatory power and slightly worsens $\text{Adj } R^2$ and $AIC_p$.

---

### Model 3 — Add CPI Announcement-Day Indicator ($D_t$)

$$Y_t^{\text{tech}} = \alpha + \beta_M M_t + \beta_T \Delta T_t + \beta_V \Delta V_t + \eta C_t + \delta D_t + \varepsilon_t$$

- **Tested (M2 $\to$ M3):** Does average tech relative return shift on CPI days? ($H_0: \delta = 0$).

| Term | Estimate | Clustered SE | Clustered $t$ | Clustered $p$ | 95% CI (Clustered) | OLS $p$ |
| :--- | ---: | ---: | ---: | ---: | :---: | ---: |
| Intercept ($\alpha$) | 0.0019 | 0.0223 | 0.09 | 0.932 | $[-0.0433,\; 0.0471]$ | 0.924 |
| Market excess return ($M_t$) | **0.4178** | 0.0415 | **10.07** | **$2.12 \times 10^{-12}$** | $[0.3338,\; 0.5017]$ | $3.14 \times 10^{-44}$ |
| 2-year yield change ($\Delta T_t$) | 0.0011 | 0.0051 | 0.22 | 0.824 | $[-0.0092,\; 0.0115]$ | 0.722 |
| VIX change ($\Delta V_t$) | 0.0387 | 0.0227 | 1.71 | 0.096 | $[-0.0071,\; 0.0845]$ | 0.039 |
| Kalshi easing ($C_t$, $\eta$) | -0.0102 | 0.0157 | -0.65 | 0.520 | $[-0.0420,\; 0.0216]$ | 0.422 |
| **CPI day ($D_t$, $\delta$)** | **+0.1986** | **0.0963** | **+2.06** | **0.046\*** | **$[0.0037,\; 0.3935]$** | **0.034\*** |

- **Nested Test (M2 $\to$ M3):** Extra $SSR = 2.020$, $F(1,1137) = 4.51$ ($p = 0.034$), Clustered $t = +2.06$ ($p = 0.046$), HAC(5) $p = 0.028$.
- **Fit:** $SSE = 509.565$, $MSE = 0.4482$ (**lowest**), $R^2 = 0.2835$, $\text{Adj } R^2 = 0.2803$ (**highest**), $AIC_p = -911.38$ (**best**), $C_p = 5.09$ (**best**).
- **Result:** **Reject $H_0: \delta = 0$ at 5%.** Tech outperforms SPY by **+0.20 pp** on CPI days after controls. **Model 3 is the best model** by $\text{Adj } R^2$, $AIC_p$, and Mallows' $C_p$.

---

### Model 4 — Add Kalshi $\times$ CPI Interaction ($C_t D_t$)

$$Y_t^{\text{tech}} = \alpha + \beta_M M_t + \beta_T \Delta T_t + \beta_V \Delta V_t + \eta C_t + \delta D_t + \lambda (C_t \cdot D_t) + \varepsilon_t$$

- **Tested:** (1) Does the Kalshi slope differ on CPI days? ($H_0: \lambda = 0$); (2) Is the total CPI-day Kalshi slope non-zero? ($H_0: \eta + \lambda = 0$); (3) Joint test M1 $\to$ M4 ($H_0: \eta = \delta = \lambda = 0$).

| Term | Estimate | Clustered SE | Clustered $t$ | Clustered $p$ | 95% CI (Clustered) | OLS $p$ |
| :--- | ---: | ---: | ---: | ---: | :---: | ---: |
| Intercept ($\alpha$) | 0.0019 | 0.0224 | 0.09 | 0.933 | $[-0.0433,\; 0.0471]$ | 0.926 |
| Market excess return ($M_t$) | **0.4172** | 0.0414 | **10.07** | **$2.09 \times 10^{-12}$** | $[0.3334,\; 0.5010]$ | $5.74 \times 10^{-44}$ |
| 2-year yield change ($\Delta T_t$) | 0.0011 | 0.0051 | 0.22 | 0.829 | $[-0.0092,\; 0.0114]$ | 0.729 |
| VIX change ($\Delta V_t$) | 0.0388 | 0.0227 | 1.71 | 0.095 | $[-0.0071,\; 0.0847]$ | 0.039 |
| Kalshi easing, non-CPI ($\eta$) | -0.0120 | 0.0166 | -0.72 | 0.476 | $[-0.0456,\; 0.0217]$ | 0.391 |
| **CPI day ($D_t$, $\delta$)** | **+0.2009** | **0.0954** | **+2.11** | **0.042\*** | **$[0.0080,\; 0.3938]$** | **0.033\*** |
| **Kalshi $\times$ CPI ($\lambda$)** | **+0.0088** | **0.0260** | **+0.34** | **0.738** | **$[-0.0439,\; 0.0614]$** | **0.759** |

- **Nested Test (M3 $\to$ M4):** Extra $SSR = 0.042$, $F(1,1136) = 0.094$ ($p = 0.759$), Clustered $t = +0.34$ ($p = 0.738$).
- **Total CPI-Day Slope ($\psi = \eta + \lambda$):** $\hat{\psi} = -0.0032$ pp/bp, Clustered SE $= 0.0254$, $t = -0.13$, **$p = 0.901$**, 95% CI $[-0.0545,\; +0.0481]$.
- **Joint Test (M1 $\to$ M4):** $F(3,1136) = 1.78$ ($p = 0.149$), Clustered Wald $= 1.60$ ($p = 0.204$).
- **Fit:** $SSE = 509.523$, $MSE = 0.4485$, $R^2 = 0.2836$, $\text{Adj } R^2 = 0.2798$, $AIC_p = -909.47$, $C_p = 7.00$.
- **Result:** **Fail to reject $H_0: \lambda = 0$ and $H_0: \eta + \lambda = 0$.** No evidence of a different or non-zero Kalshi slope on CPI days; the +0.20 pp CPI intercept shift remains significant.

---

## 4. Diagnostics, Validation (MSPR vs. MSE), and Robustness

*(Tables: `results/tables/05`–`09`; Figures: `04_tech_model4_diagnostics.png`, `05_tech_robustness_coefficients.png`)*

### Diagnostics (Model 4)
- **Multicollinearity (VIF):** All VIFs are low (`1.01` to `2.67`) — no multicollinearity issue.
- **Homoskedasticity:** Breusch-Pagan $LM = 2.40$ ($p = 0.880$) — constant variance holds.
- **Autocorrelation:** Durbin-Watson $= 2.012$ — no lag-1 serial correlation.
- **Normality:** Shapiro-Wilk $W = 0.978$ ($p = 4.5 \times 10^{-12}$), excess kurtosis $= 2.14$ — symmetric heavy tails (expected for daily returns; addressed via clustered/HAC SEs and Huber regression).
- **Influential Days:** 62 days exceed $D_i > 4/n = 0.0035$, with **max Cook's $D = 0.0541$** (`2026-06-05`), well below severe thresholds ($0.5$). Dropping those 62 days ($N = 1,081$) leaves $\hat{\eta}$ null ($p = 0.671$) and $\hat{\lambda}$ insignificant at 5% ($+0.0418$, $p = 0.084$).

### Chronological Validation: MSPR vs. MSE (32 Train / 8 Test FOMC Cycles)
- **Train (`2021-12-02` to `2025-10-28`, $N = 922$):** Model 4 $\text{MSE} = 0.3323$.
- **Test (`2025-10-30` to `2026-09-30`, $N = 221$):** Model 4 $\text{MSPR} = 0.9465$, **Out-of-Sample $R^2 = 22.1\%$** (Model 1 $\text{MSPR} = 0.9481$).
- **Why $\text{MSPR}/\text{MSE} = 2.85$ is not overfitting:** Tech return variance jumped **2.53×** in late 2025–2026 ($\text{Var}(Y_{\text{test}}) = 1.217$ vs. $\text{Var}(Y_{\text{train}}) = 0.481$). The model still explains 22.1% of out-of-sample variance, and adding Kalshi barely moves MSPR.

### Robustness Checks (All Confirm the Null Kalshi Result)

| Specification | $N$ | $\hat{\eta}$ (Non-CPI) | $p(\eta)$ | $\hat{\lambda}$ (Interaction) | $p(\lambda)$ | CPI Slope ($\hat{\eta}+\hat{\lambda}$) | $p(\text{CPI})$ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Baseline `XLK - SPY` (Clustered SE)** | 1,143 | -0.0120 | 0.476 | +0.0088 | 0.738 | -0.0032 | 0.901 |
| **Alternative ETF: `QQQ - SPY`** | 1,143 | -0.0024 | 0.817 | +0.0127 | 0.538 | +0.0103 | 0.562 |
| **Excl. High Cook's $D$ ($D_i > 4/n$)** | 1,081 | -0.0058 | 0.671 | +0.0418 | 0.084 | +0.0359 | 0.072 |
| **Huber Robust Regression (RLM)** | 1,143 | -0.0089 | 0.480 | +0.0168 | 0.518 | +0.0078 | — |
| **Active Kalshi Volume ($>0$ both days)** | 1,077 | -0.0125 | 0.463 | +0.0086 | 0.744 | -0.0039 | 0.879 |
| **+ Fama-French `HML`, `RMW`, `CMA`** | 1,143 | -0.0163 | 0.337 | +0.0090 | 0.704 | -0.0073 | 0.741 |

- **Leave-One-Meeting-Out (40 cycles):** $\hat{\eta} \in [-0.0175, -0.0023]$, $\hat{\lambda} \in [-0.0020, +0.0285]$ — stable across all cycles.
- **Asymmetric Easing vs. Tightening:** No significant difference between easing and tightening moves ($t = 1.06$, $p = 0.296$).

---

## 5. Conclusion & Interpretation

1. **Main Finding:** Daily Kalshi Fed-rate repricing has **no statistically significant incremental association** with tech-sector relative returns (`XLK - SPY`) on regular days ($\hat{\eta} = -0.0120$, $p = 0.476$) or CPI days ($\hat{\eta} + \hat{\lambda} = -0.0032$, $p = 0.901$) once market returns, 2-year yields, and VIX are controlled for. This holds across `QQQ` and all robustness checks.
2. **What Matters Instead:** Tech relative returns are driven primarily by **market beta** ($M_t$: $+0.417$ pp per +1% market move, $p < 10^{-11}$) plus a significant **+0.20 pp average outperformance on CPI days** ($\hat{\delta} = +0.1986$, $p = 0.046$), making **Model 3** the preferred specification.
3. **Why Null & Key Caveat:** Economically, `XLK` overlaps heavily with `SPY` and responds more to broad equity risk/earnings than marginal next-meeting rate odds. Methodologically, because the daily Kalshi data uses UTC days (`timestamp_aligned = False`) instead of 16:00 ET equity closes, timing mismatch may attenuate the estimated slope toward zero.
