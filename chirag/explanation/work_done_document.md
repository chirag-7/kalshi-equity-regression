# Work Done Document — Technology Sector Analysis

**Project:** Do Prediction Markets Capture Information Relevant to Equity Returns? Evidence from Kalshi's Federal Reserve Rate Expectations  
**Course:** STAT GU4205 / GR5205 — Linear Regression Models (Fall 2026)  
**Author:** Chirag Mahaveer Chivate (`cc5556`)  
**Assigned Scope:** Technology stocks — descriptive statistics and regression analysis (ready to integrate into the final report alongside Aanchal's small-cap analysis)  
**Reproducible Code:** [`code/tech_analysis.py`](../code/tech_analysis.py)  
**Processed Panel:** [`data/processed/tech_daily_panel.csv`](../data/processed/tech_daily_panel.csv)

---

## 1. Overview: What I Did, What Data, What Models, Which Factors, and Why

### What I Did
My part of the project tests the exact same research question as the main small-cap study, but for the **technology sector** relative to the broader US equity market:
1. Built a clean, verified **1,143-trading-day technology-sector panel** (`2021-12-02` through `2026-09-30`) matched 1-to-1 with the team's small-cap panel (`daily_eda_candidate.csv`) so the tech and small-cap results are directly comparable on the identical sample.
2. Computed the full suite of **descriptive statistics, CPI vs. non-CPI comparisons, Pearson correlation tests, and EDA figures** for technology relative returns.
3. Estimated the **four pre-specified nested OLS regression models** with FOMC-meeting-cycle clustered standard errors (primary), classical OLS standard errors, and Newey-West HAC(5) standard errors, along with nested General Linear $F$-tests, Extra Sums of Squares, linear-combination tests, and model-selection metrics ($R^2$, $\text{Adj } R^2$, $AIC_p$, $BIC$, Mallows' $C_p$).
4. Executed all **STAT GU4205/GR5205 diagnostics, influential-observation checks, chronological MSPR vs. MSE validation, and nine robustness/sensitivity checks** (including `QQQ` as an alternative tech ETF, Huber robust regression, active-volume filtering, Fama-French factor additions, leave-one-meeting-out stability, and asymmetric easing vs. tightening).

### What Data & Period Were Used
- **Primary Tech ETF (`XLK`):** Technology Select Sector SPDR Fund, matching our submitted Project Description PDF ($Y_t^{\text{tech}} = R_{XLK,t} - R_{SPY,t}$). Downloaded from the exact same Yahoo Finance dividend-adjusted close endpoint and date window (`2021-12-01` to `2026-11-03`) as `IWM` and `SPY`.
- **Alternative Tech ETF (`QQQ`):** Invesco QQQ Trust (Nasdaq-100), taken from Karthic's `parquet-and-intraday-data` branch and run as a full robustness check ($Y_t^{\text{QQQ}} = R_{QQQ,t} - R_{SPY,t}$).
- **Conventional Controls & Event Calendar:** Broad equity market excess return (`Mkt-RF`, Kenneth French daily factors), 2-year Treasury yield (`DGS2`, FRED), implied equity volatility (`VIXCLS`, FRED), Kalshi daily implied expected Fed rate (Diercks–Katz–Wright research archive), and official BLS CPI release dates + FOMC decision dates (`config/event_calendar.json`).
- **Sample Window:** **2 December 2021 – 30 September 2026** (**1,143 trading days**, **40 FOMC target meeting cycles**, **54 CPI release days**, **1,089 non-CPI days**). The end date is fixed by the collected Kenneth French daily factors file. Exclusions match the small-cap pipeline exactly: 39 FOMC decision days, 15 days lacking a same-meeting Kalshi pair, and 14 days with missing FRED/French controls.

### Timestamp & Data Cross-Check
Before running regressions, the entire pipeline was audited:
- **ETF Trading-Date Alignment:** `SPY`, `IWM`, `XLK`, and `QQQ` have **1,236 identical trading dates** (`2021-12-01` to `2026-11-03`) with **0 missing values** and **0 duplicate dates**.
- **Return Consistency:** Recomputed `SPY` returns across `previous_equity_date` $\to$ `date` match `daily_eda_candidate.csv` to machine precision (max absolute difference $= 1.78 \times 10^{-15}$).
- **No Look-Ahead on FOMC Meetings:** Verified `meeting_date > date` for all 1,143 rows and all 39 FOMC decision days are excluded.
- **Explicit Timestamp Caveat (`timestamp_aligned = False`):** Every row retains `timestamp_aligned = False` from `daily_eda_candidate.csv` because the Diercks–Katz–Wright daily Kalshi series uses **UTC calendar days** rather than synchronized **16:00 ET US equity closes** (and full historical Kalshi hourly candles across all 40 meetings have not been pulled). Accordingly, all results below are documented transparently as **observational daily UTC-panel associations**, not intraday-synchronized causal effects.

### Which Factors & Why These 4 Models (Why Not Fewer, Why Not More?)
- **Outcome ($Y_t^{\text{tech}}$):** $R_{XLK,t} - R_{SPY,t}$ (in percentage points) — measures daily technology-sector outperformance over the S&P 500.
- **Control Factors ($M_t, \Delta T_t, \Delta V_t$):**
  1. $M_t$ (`market_excess_pct`): Controls for broad equity market risk. Tech has a higher market beta than SPY, so subtracting SPY does not eliminate market exposure.
  2. $\Delta T_t$ (`yield2_change_bps`, 2-year Treasury yield change in bps): The standard bond-market benchmark for near-term Fed policy expectations. Including $\Delta T_t$ tests whether Kalshi provides *incremental* information beyond Treasury yields.
  3. $\Delta V_t$ (`vix_change_points`, VIX change in points): Controls for daily shifts in market uncertainty/fear.
- **Key Explanatory & Event Variables ($C_t, D_t, C_t D_t$):**
  4. $C_t$ (`kalshi_easing_bps`): $100[E_{t-1}(r_F) - E_t(r_F)]$ for the **same next FOMC meeting** (in bps; positive = shift toward lower expected Fed rates / easing).
  5. $D_t$ (`cpi_day`): Indicator equal to 1 on BLS CPI release days, 0 otherwise.
  6. $C_t D_t$ (`kalshi_cpi_interaction`): Allows the Kalshi–return slope to differ on CPI announcement days.
- **Why NOT fewer variables?** Regressing $Y_t^{\text{tech}}$ on $C_t$ alone would suffer from omitted variable bias — we could not separate Kalshi's rate expectations from overall stock market moves ($M_t$), bond-market rate repricing ($\Delta T_t$), or volatility shocks ($\Delta V_t$).
- **Why NOT more variables (e.g., all 5 Fama-French factors, 10Y yields, credit spreads)?**
  1. Style factors like `SMB` (size) and `HML` (value vs. growth) overlap mechanically with the left-hand side (`IWM - SPY` or `XLK - SPY`), absorbing the outcome we want to study. Per `docs/methodology.md`, `HML`, `RMW`, and `CMA` belong only in **sensitivity checks**, not the baseline model.
  2. With 40 FOMC clusters and 54 CPI days — and already strong control correlations ($r(M, \Delta V) = -0.781$, $r(C, \Delta T) = -0.471$) — adding extra correlated macro variables inflates VIFs, reduces precision on the interaction term, and risks overfitting/p-hacking.

---

## 2. Descriptive Statistics & Exploratory Findings

*(Full tables: `results/tables/01_tech_descriptive_statistics.csv`, `02_tech_cpi_comparison.csv`, `03_tech_correlation_matrix.csv`; Figures: `01_tech_cumulative_performance.png`, `02_tech_kalshi_scatter_cpi.png`, `03_tech_correlation_heatmap.png`)*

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

- **Cumulative Performance (Dec 1, 2021 – Sep 30, 2026):** `XLK` gained **+144.1%**, `QQQ` **+96.9%**, `SPY` **+81.0%**, and `IWM` **+38.6%**.
- **CPI vs. Non-CPI Days:** On CPI days ($N = 54$), mean absolute Kalshi repricing $|C_t|$ more than doubles (**2.178 bp** vs. **0.898 bp** on non-CPI days). Tech's mean relative return is higher on CPI days (**+0.240 pp** vs. **+0.015 pp**; Welch $t = 1.91$, $p = 0.061$), while tech relative volatility rises only slightly (**0.844** vs. **0.785 pp**, Levene $p = 0.720$) — unlike small caps, whose relative SD jumps sharply from **0.722** to **1.131 pp**.
- **Unconditional Correlations with $Y_t^{\text{tech}}$:** Strongly positive with market excess return ($r = +0.527$, $p = 1.0 \times 10^{-82}$) and `QQQ - SPY` ($r = +0.846$), strongly negative with VIX change ($r = -0.384$, $p = 1.8 \times 10^{-41}$), and near-zero with Kalshi repricing ($r = -0.028$, $p = 0.336$) and 2-year yield change ($r = +0.015$, $p = 0.619$).

---

## 3. Model-by-Model Sequential Regression Analysis

All four models are estimated on the exact same complete sample ($N = 1,143$). Primary inference uses **OLS with standard errors clustered by FOMC target meeting cycle** (40 clusters, $t$-distribution with $df = 39$). Classical OLS $F$-tests, Extra Sums of Squares, and Newey-West HAC(5) SEs are reported alongside for full alignment with STAT GU4205/GR5205.

---

### Model 1 — Baseline Market Controls Only

**Equation:**
$$Y_t^{\text{tech}} = \alpha + \beta_M M_t + \beta_T \Delta T_t + \beta_V \Delta V_t + \varepsilon_t$$

**What Is Being Tested:**
- Establishes how much of daily tech relative return (`XLK - SPY`) is explained by conventional market controls alone ($M_t, \Delta T_t, \Delta V_t$) before introducing prediction-market data.
- Overall significance test: $H_0: \beta_M = \beta_T = \beta_V = 0$.

**Results:**

| Term | Estimate | Clustered SE | Clustered $t$ | Clustered $p$ | 95% CI (Clustered) | OLS $p$ |
| :--- | ---: | ---: | ---: | ---: | :---: | ---: |
| Intercept ($\alpha$) | 0.0114 | 0.0213 | 0.54 | 0.595 | $[-0.0316,\; 0.0545]$ | 0.566 |
| Market excess return ($M_t$) | **0.4136** | 0.0407 | **10.15** | **$1.66 \times 10^{-12}$** | $[0.3312,\; 0.4960]$ | $1.12 \times 10^{-43}$ |
| 2-year yield change ($\Delta T_t$) | 0.0023 | 0.0045 | 0.51 | 0.611 | $[-0.0068,\; 0.0114]$ | 0.421 |
| VIX change ($\Delta V_t$) | 0.0345 | 0.0230 | 1.50 | 0.143 | $[-0.0121,\; 0.0811]$ | 0.064 |

- **Fit Metrics:** $p = 4$, $SSE = 511.917$, $MSE = 0.4494$, $R^2 = 0.2802$, $\text{Adj } R^2 = 0.2783$, $AIC_p = -910.11$, Mallows' $C_p = 6.34$, Overall $F(3, 1139) = 147.79$ ($p = 6.9 \times 10^{-81}$).

**Interpretation:**
- Conventional controls explain **28.0%** of daily variation in `XLK - SPY`, driven almost entirely by broad market excess return ($M_t$): a +1 percentage point market excess return is associated with tech outperforming SPY by **+0.414 percentage points** (reflecting tech's high market beta).
- Neither 2-year Treasury yield changes ($\Delta T_t$, $p = 0.611$) nor VIX changes ($\Delta V_t$, $p = 0.143$) are statistically significant once $M_t$ is controlled for.

---

### Model 2 — Adding Kalshi Rate Repricing ($C_t$)

**Equation:**
$$Y_t^{\text{tech}} = \alpha + \beta_M M_t + \beta_T \Delta T_t + \beta_V \Delta V_t + \eta C_t + \varepsilon_t$$

**What Is Being Tested:**
- **Primary research question:** Does daily Kalshi Fed-rate repricing ($C_t$) add incremental explanatory power for tech relative returns beyond $M_t, \Delta T_t, \Delta V_t$?
- Null hypothesis (M1 $\to$ M2): $H_0: \eta = 0$ vs. $H_A: \eta \neq 0$.

**Results:**

| Term | Estimate | Clustered SE | Clustered $t$ | Clustered $p$ | 95% CI (Clustered) | OLS $p$ |
| :--- | ---: | ---: | ---: | ---: | :---: | ---: |
| Intercept ($\alpha$) | 0.0114 | 0.0214 | 0.53 | 0.597 | $[-0.0318,\; 0.0546]$ | 0.567 |
| Market excess return ($M_t$) | **0.4157** | 0.0417 | **9.97** | **$2.75 \times 10^{-12}$** | $[0.3314,\; 0.5000]$ | $8.94 \times 10^{-44}$ |
| 2-year yield change ($\Delta T_t$) | 0.0010 | 0.0051 | 0.20 | 0.840 | $[-0.0093,\; 0.0114]$ | 0.747 |
| VIX change ($\Delta V_t$) | 0.0364 | 0.0230 | 1.58 | 0.122 | $[-0.0101,\; 0.0830]$ | 0.052 |
| **Kalshi easing ($C_t$, $\eta$)** | **-0.0109** | **0.0153** | **-0.71** | **0.480** | **$[-0.0418,\; 0.0200]$** | **0.391** |

- **Nested Comparison (M1 $\to$ M2):** Extra $SSR = 0.331$, General Linear $F(1, 1138) = 0.74$ ($p = 0.391$), Clustered $t = -0.71$ ($p = 0.480$), HAC(5) $p = 0.406$.
- **Fit Metrics:** $p = 5$, $SSE = 511.586$, $MSE = 0.4495$, $R^2 = 0.2807$, $\text{Adj } R^2 = 0.2781$ ($\Delta = -0.0002$), $AIC_p = -908.85$ (worsens), Mallows' $C_p = 7.60$.

**Interpretation:**
- **Fail to reject $H_0: \eta = 0$.** Adding Kalshi repricing does not improve model fit ($\text{Adj } R^2$ slightly falls and $AIC_p$ worsens). On average across all trading days, Kalshi Fed-rate revisions show **no statistically detectable incremental association** with `XLK - SPY` returns.

---

### Model 3 — Adding the CPI Announcement-Day Indicator ($D_t$)

**Equation:**
$$Y_t^{\text{tech}} = \alpha + \beta_M M_t + \beta_T \Delta T_t + \beta_V \Delta V_t + \eta C_t + \delta D_t + \varepsilon_t$$

**What Is Being Tested:**
- Does the **average** daily tech relative return shift on CPI inflation announcement days ($D_t = 1$), holding market returns, yields, VIX, and Kalshi repricing constant?
- Null hypothesis (M2 $\to$ M3): $H_0: \delta = 0$ vs. $H_A: \delta \neq 0$.

**Results:**

| Term | Estimate | Clustered SE | Clustered $t$ | Clustered $p$ | 95% CI (Clustered) | OLS $p$ |
| :--- | ---: | ---: | ---: | ---: | :---: | ---: |
| Intercept ($\alpha$) | 0.0019 | 0.0223 | 0.09 | 0.932 | $[-0.0433,\; 0.0471]$ | 0.924 |
| Market excess return ($M_t$) | **0.4178** | 0.0415 | **10.07** | **$2.12 \times 10^{-12}$** | $[0.3338,\; 0.5017]$ | $3.14 \times 10^{-44}$ |
| 2-year yield change ($\Delta T_t$) | 0.0011 | 0.0051 | 0.22 | 0.824 | $[-0.0092,\; 0.0115]$ | 0.722 |
| VIX change ($\Delta V_t$) | 0.0387 | 0.0227 | 1.71 | 0.096 | $[-0.0071,\; 0.0845]$ | 0.039 |
| Kalshi easing ($C_t$, $\eta$) | -0.0102 | 0.0157 | -0.65 | 0.520 | $[-0.0420,\; 0.0216]$ | 0.422 |
| **CPI day ($D_t$, $\delta$)** | **+0.1986** | **0.0963** | **+2.06** | **0.046\*** | **$[0.0037,\; 0.3935]$** | **0.034\*** |

- **Nested Comparison (M2 $\to$ M3):** Extra $SSR = 2.020$, General Linear $F(1, 1137) = 4.51$ ($p = 0.034$), Clustered $t = +2.06$ ($p = 0.046$), HAC(5) $p = 0.028$.
- **Fit Metrics:** $p = 6$, $SSE = 509.565$, $MSE = 0.4482$ (**lowest**), $R^2 = 0.2835$, $\text{Adj } R^2 = 0.2803$ (**highest**, $\Delta = +0.0022$), $AIC_p = -911.38$ (**best**), Mallows' $C_p = 5.09$ (**best**, below $p = 6$).

**Interpretation:**
- **Reject $H_0: \delta = 0$ at $\alpha = 0.05$** across all three SE methods (clustered $p = 0.046$, OLS $p = 0.034$, HAC $p = 0.028$). On CPI announcement days, `XLK` outperformed `SPY` by approximately **+0.20 percentage points** on average even after controlling for market excess return, 2-year yields, VIX, and Kalshi repricing.
- **Model 3 is the preferred parsimonious model** across all standard model-selection criteria ($\text{Adj } R^2$, $AIC_p$, Mallows' $C_p$).

---

### Model 4 — Full Model with Kalshi $\times$ CPI Interaction ($C_t D_t$)

**Equation:**
$$Y_t^{\text{tech}} = \alpha + \beta_M M_t + \beta_T \Delta T_t + \beta_V \Delta V_t + \eta C_t + \delta D_t + \lambda (C_t \cdot D_t) + \varepsilon_t$$

**What Is Being Tested:**
1. **Interaction test (M3 $\to$ M4):** Does the slope of tech relative returns on Kalshi repricing *differ* on CPI release days compared with non-CPI days? ($H_0: \lambda = 0$).
2. **Linear combination test (Equation Sheet §5):** What is the *total* Kalshi slope on CPI days ($\psi = \eta + \lambda$)? ($H_0: \eta + \lambda = 0$).
3. **Joint test (M1 $\to$ M4):** Do Kalshi, CPI day, and their interaction jointly add explanatory power beyond conventional controls? ($H_0: \eta = \delta = \lambda = 0$).

**Results:**

| Term | Estimate | Clustered SE | Clustered $t$ | Clustered $p$ | 95% CI (Clustered) | OLS $p$ |
| :--- | ---: | ---: | ---: | ---: | :---: | ---: |
| Intercept ($\alpha$) | 0.0019 | 0.0224 | 0.09 | 0.933 | $[-0.0433,\; 0.0471]$ | 0.926 |
| Market excess return ($M_t$) | **0.4172** | 0.0414 | **10.07** | **$2.09 \times 10^{-12}$** | $[0.3334,\; 0.5010]$ | $5.74 \times 10^{-44}$ |
| 2-year yield change ($\Delta T_t$) | 0.0011 | 0.0051 | 0.22 | 0.829 | $[-0.0092,\; 0.0114]$ | 0.729 |
| VIX change ($\Delta V_t$) | 0.0388 | 0.0227 | 1.71 | 0.095 | $[-0.0071,\; 0.0847]$ | 0.039 |
| Kalshi easing, non-CPI ($\eta$) | -0.0120 | 0.0166 | -0.72 | 0.476 | $[-0.0456,\; 0.0217]$ | 0.391 |
| **CPI day ($D_t$, $\delta$)** | **+0.2009** | **0.0954** | **+2.11** | **0.042\*** | **$[0.0080,\; 0.3938]$** | **0.033\*** |
| **Kalshi $\times$ CPI ($\lambda$)** | **+0.0088** | **0.0260** | **+0.34** | **0.738** | **$[-0.0439,\; 0.0614]$** | **0.759** |

- **Nested Comparison (M3 $\to$ M4):** Extra $SSR = 0.042$, General Linear $F(1, 1136) = 0.094$ ($p = 0.759$), Clustered $t = +0.34$ ($p = 0.738$).
- **Linear Combination Test ($\psi = \eta + \lambda$, Total CPI-Day Kalshi Slope):** $\hat{\psi} = -0.0032$ pp/bp, Clustered SE $= 0.0254$, $t = -0.13$, **$p = 0.901$**, 95% CI $[-0.0545,\; +0.0481]$.
- **Joint Test (M1 $\to$ M4, $H_0: \eta = \delta = \lambda = 0$):** Extra $SSR = 2.394$, General Linear $F(3, 1136) = 1.78$ ($p = 0.149$), Clustered Wald $= 1.60$ ($p = 0.204$).
- **Fit Metrics:** $p = 7$, $SSE = 509.523$, $MSE = 0.4485$, $R^2 = 0.2836$, $\text{Adj } R^2 = 0.2798$ ($\Delta = -0.0006$), $AIC_p = -909.47$, Mallows' $C_p = 7.00$.

**Interpretation:**
- **Fail to reject $H_0: \lambda = 0$ and fail to reject $H_0: \eta + \lambda = 0$.** There is no evidence that the Kalshi–tech return slope differs on CPI days or is non-zero on CPI days. The positive CPI-day intercept shift ($\hat{\delta} = +0.2009$ pp, $p = 0.042$) persists unchanged.

---

## 4. Diagnostics, Validation (MSPR vs. MSE), & Robustness Checks

*(Full outputs in `results/tables/05`–`09`; Figures: `04_tech_model4_diagnostics.png`, `05_tech_robustness_coefficients.png`)*

### Regression Diagnostics (Model 4)
- **Multicollinearity (VIF):** `vix_change_points` = `2.67`, `market_excess_pct` = `2.63`, `kalshi_easing_bps` = `1.57`, `yield2_change_bps` = `1.29`, `kalshi_cpi_interaction` = `1.27`, `cpi_day` = `1.01`. All VIFs $< 3$ — **no harmful multicollinearity**.
- **Homoskedasticity (Breusch-Pagan):** $LM = 2.40$ ($p = 0.880$) — **no evidence of linear heteroskedasticity**.
- **Autocorrelation (Durbin-Watson):** $DW = 2.012$ — **no lag-1 residual serial correlation**.
- **Normality (Shapiro-Wilk / Jarque-Bera):** $W = 0.978$ ($p = 4.5 \times 10^{-12}$), $JB = 221.6$ ($p < 10^{-48}$), residual skew $= -0.15$, total kurtosis $= 5.14$ (excess $= 2.14$). Residuals are symmetric with **heavy tails**, which is standard for daily equity returns and is handled via clustered/HAC SEs and Huber regression rather than nonlinear transformation of $Y$.
- **Influential Observations (Cook's $D$, Leverage, DFFITS):** 62 days exceed the sensitive screening rule $D_i > 4/n = 0.0035$, but **max Cook's $D = 0.0541$** (`2026-06-05`, $Y = -4.08$ pp) is far below severe influence thresholds ($0.5$ or $1.0$). Refitting Model 4 without those 62 days ($N = 1,081$) keeps $\hat{\eta}$ null (`-0.0058`, $p = 0.671$) and nudges the interaction to $\hat{\lambda} = +0.0418$ ($p = 0.084$) and CPI slope to $+0.0359$ ($p = 0.072$) — still insignificant at $\alpha = 0.05$.

### Chronological Validation: MSPR vs. MSE (32 Train Cycles / 8 Test Cycles)
- **Train (`2021-12-02` to `2025-10-28`, $N = 922$):** Model 4 $\text{MSE}_{\text{train}} = 0.3323$.
- **Test (`2025-10-30` to `2026-09-30`, $N = 221$):** Model 4 $\text{MSPR}_{\text{test}} = 0.9465$, **Out-of-Sample $R^2 = 22.1\%$** (Model 3 $\text{MSPR} = 0.9465$, Model 1 $\text{MSPR} = 0.9481$).
- **Why $\text{MSPR} / \text{MSE} = 2.85$ is NOT overfitting:** Baseline volatility of `XLK - SPY` jumped **2.53×** in the late-2025/2026 test window ($\text{Var}(Y_{\text{test}}) = 1.217$ vs. $\text{Var}(Y_{\text{train}}) = 0.481$). Despite that volatility regime shift, the linear model retains 22.1% out-of-sample explanatory power, and adding Kalshi barely changes MSPR ($0.9481 \to 0.9465$).

### Robustness & Sensitivity Checks (All Confirm the Null Kalshi Result)

| Specification | $N$ | $\hat{\eta}$ (Non-CPI) | $p(\eta)$ | $\hat{\lambda}$ (Interaction) | $p(\lambda)$ | CPI Slope ($\hat{\eta}+\hat{\lambda}$) | $p(\text{CPI})$ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Baseline `XLK - SPY` (Clustered SE)** | 1,143 | -0.0120 | 0.476 | +0.0088 | 0.738 | -0.0032 | 0.901 |
| **Alternative Tech ETF: `QQQ - SPY`** | 1,143 | -0.0024 | 0.817 | +0.0127 | 0.538 | +0.0103 | 0.562 |
| **Excl. High Cook's $D$ ($D_i > 4/n$)** | 1,081 | -0.0058 | 0.671 | +0.0418 | 0.084 | +0.0359 | 0.072 |
| **Huber Robust Regression (RLM)** | 1,143 | -0.0089 | 0.480 | +0.0168 | 0.518 | +0.0078 | — |
| **Active Kalshi Volume ($>0$ both days)** | 1,077 | -0.0125 | 0.463 | +0.0086 | 0.744 | -0.0039 | 0.879 |
| **+ Fama-French `HML`, `RMW`, `CMA`** | 1,143 | -0.0163 | 0.337 | +0.0090 | 0.704 | -0.0073 | 0.741 |

- **Leave-One-Meeting-Out (40 cycles):** $\hat{\eta} \in [-0.0175,\; -0.0023]$ and $\hat{\lambda} \in [-0.0020,\; +0.0285]$ — no single FOMC cycle drives the result.
- **Asymmetric Easing vs. Tightening:** Easing slope ($C_t > 0$: $+0.0062$, $p = 0.761$) vs. tightening slope ($C_t < 0$: $-0.0256$, $p = 0.285$); difference test $t = 1.06$, $p = 0.296$.

---

## 5. Final Conclusion & Economic Interpretation

1. **Answer to the Research Question (Tech Sector):** Across 1,143 trading days (Dec 2021 – Sep 2026), **daily changes in Kalshi's implied Fed policy rate do not exhibit a statistically significant incremental association with technology-sector relative returns (`XLK - SPY`)**, either on regular trading days ($\hat{\eta} = -0.0120$, $p = 0.476$) or on CPI announcement days ($\hat{\eta} + \hat{\lambda} = -0.0032$, $p = 0.901$), once broad equity market returns, 2-year Treasury yields, and VIX are controlled for. This null result is completely robust across `QQQ - SPY`, Huber regression, active-volume filtering, Fama-French controls, influential-point trimming, and leave-one-meeting-out resampling.
2. **What *Does* Drive Tech Relative Returns?**
   - **Market beta ($M_t$)** accounts for virtually all of the model's ~28% explanatory power ($\hat{\beta}_M = +0.417$, $p < 10^{-11}$).
   - **CPI announcement days ($D_t$)** show a statistically significant **+0.20 pp** average tech outperformance over `SPY` ($\hat{\delta} = +0.1986$, $p = 0.046$ in Model 3), making **Model 3** the best specification by $\text{Adj } R^2$, $AIC_p$, and Mallows' $C_p$.
3. **Why Might the Kalshi Slope Be Null Here?**
   - *Economic reason:* Both Kalshi Fed contracts and 2-year Treasury yields react to the same macro rate news, and large-cap tech stocks (`XLK`/`QQQ`) are heavily represented inside `SPY` itself (~30% weight) and driven primarily by broad equity risk appetite and earnings expectations rather than marginal next-meeting Fed-rate probability shifts.
   - *Measurement caveat:* Because the daily Kalshi series uses UTC calendar days (`timestamp_aligned = False`) rather than synchronized 16:00 ET equity closes, timing mismatch can introduce attenuation bias toward zero. Full intraday synchronization of Kalshi hourly candles at 16:00 ET remains the natural next step if future work extends this study.
