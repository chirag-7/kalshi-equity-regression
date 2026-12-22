"""STAT GU4205/GR5205 Project — Tech Sector Analysis (Chirag Mahaveer Chivate, cc5556).

Reproducible pipeline for the technology-sector extension:
  1. Builds the matched tech-sector daily panel (XLK - SPY primary; QQQ - SPY robustness)
     on the identical 1,143-day sample (2021-12-02 to 2026-09-30, 40 FOMC cycles, 54 CPI days)
     used in the team's small-cap analysis.
  2. Produces descriptive statistics, CPI vs. non-CPI comparisons, and correlation tables.
  3. Estimates the four pre-specified nested OLS models with FOMC-meeting-cycle clustered SEs,
     classical OLS SEs, and Newey-West HAC SEs, plus nested F-tests, linear-combination tests,
     and model-selection metrics (Adj R^2, AIC_p, BIC, Mallows' C_p).
  4. Runs regression diagnostics (VIF, Breusch-Pagan, Shapiro-Wilk, Jarque-Bera, Durbin-Watson,
     leverage, Cook's distance, DFFITS, DFBETAS) and refits excluding high-Cook's-D days.
  5. Runs robustness checks (QQQ alternative ETF, Huber RLM, active-volume filter,
     Fama-French HML/RMW/CMA controls, leave-one-meeting-out stability, asymmetric repricing).
  6. Computes chronological MSPR vs. MSE validation across complete FOMC meeting cycles.
  7. Generates five labeled figures for the final report and appendix.

Note on timestamp alignment:
  Every row inherits timestamp_aligned=False from daily_eda_candidate.csv because the source
  Kalshi daily series uses UTC calendar days rather than 16:00 ET equity closes. All results
  are clearly labeled as daily UTC-panel estimates pending full intraday alignment.
"""
from pathlib import Path
import json
import os
import warnings

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
PROC = ROOT / "data/processed"
TABLES = ROOT / "results/tables"
FIGURES = ROOT / "results/figures"
os.environ.setdefault("MPLCONFIGDIR", "/tmp/kalshi_tech_mplcache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.stattools import durbin_watson, jarque_bera

warnings.filterwarnings("ignore", category=FutureWarning)

BASE_CONTROLS = ["market_excess_pct", "yield2_change_bps", "vix_change_points"]
MODEL_SPECS = {
    "Model 1 (Controls)": BASE_CONTROLS,
    "Model 2 (+ Kalshi)": BASE_CONTROLS + ["kalshi_easing_bps"],
    "Model 3 (+ CPI)": BASE_CONTROLS + ["kalshi_easing_bps", "cpi_day"],
    "Model 4 (+ Interaction)": BASE_CONTROLS + ["kalshi_easing_bps", "cpi_day", "kalshi_cpi_interaction"],
}


def load_yahoo_adjclose(ticker: str) -> pd.Series:
    chart = json.loads((RAW / f"{ticker.lower()}_daily.json").read_text())["chart"]["result"][0]
    dates = pd.to_datetime(chart["timestamp"], unit="s", utc=True).strftime("%Y-%m-%d")
    return pd.Series(chart["indicators"]["adjclose"][0]["adjclose"], index=dates, name=ticker.upper()).dropna()


def build_tech_panel() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Merge XLK and QQQ dividend-adjusted returns and Fama-French factors onto the 1,143-day panel."""
    panel = pd.read_csv(RAW / "daily_eda_candidate.csv").sort_values("date").reset_index(drop=True)
    px = pd.concat([load_yahoo_adjclose(t) for t in ("SPY", "IWM", "XLK", "QQQ")], axis=1).sort_index()
    assert not px.isna().any().any(), "Unexpected NaN in Yahoo adjusted prices"

    # Cross-check SPY returns against the team's frozen daily_eda_candidate.csv
    spy_check = 100.0 * (px["SPY"].loc[panel["date"]].to_numpy() / px["SPY"].loc[panel["previous_equity_date"]].to_numpy() - 1.0)
    assert np.allclose(spy_check, panel["spy_return_pct"].to_numpy(), atol=1e-12), "SPY return mismatch"

    xlk_ret = 100.0 * (px["XLK"].loc[panel["date"]].to_numpy() / px["XLK"].loc[panel["previous_equity_date"]].to_numpy() - 1.0)
    qqq_ret = 100.0 * (px["QQQ"].loc[panel["date"]].to_numpy() / px["QQQ"].loc[panel["previous_equity_date"]].to_numpy() - 1.0)

    panel["xlk_return_pct"] = xlk_ret
    panel["tech_relative_return_pp"] = panel["xlk_return_pct"] - panel["spy_return_pct"]
    panel["qqq_return_pct"] = qqq_ret
    panel["qqq_relative_return_pp"] = panel["qqq_return_pct"] - panel["spy_return_pct"]
    panel["kalshi_cpi_interaction"] = panel["kalshi_easing_bps"] * panel["cpi_day"]

    # Merge Fama-French extra factors for sensitivity checks
    ff = pd.read_csv(RAW / "equity_factors_daily.csv")
    panel = panel.merge(ff[["date", "SMB", "HML", "RMW", "CMA", "RF"]], on="date", how="left", validate="one_to_one")
    assert not panel[["tech_relative_return_pp", "qqq_relative_return_pp", "HML", "RMW", "CMA"]].isna().any().any()
    assert not panel["date"].duplicated().any()
    assert len(panel) == 1143

    PROC.mkdir(parents=True, exist_ok=True)
    panel.to_csv(PROC / "tech_daily_panel.csv", index=False)
    px.loc["2021-12-01":"2026-09-30"].to_csv(PROC / "etf_adjusted_prices_with_tech.csv", index_label="date")
    return panel, px.loc["2021-12-01":"2026-09-30"]


def compute_descriptive_stats(panel: pd.DataFrame) -> dict:
    """Replicate the exact descriptive tables from the Project Description for tech stocks."""
    cols = {
        "tech_relative_return_pp": "Y_tech (XLK - SPY, pp)",
        "qqq_relative_return_pp": "Y_QQQ (QQQ - SPY, pp)",
        "relative_return_pp": "Y_smallcap (IWM - SPY, pp)",
        "kalshi_easing_bps": "C (Kalshi easing, bp)",
        "market_excess_pct": "M (Market excess, %)",
        "yield2_change_bps": "dT (2Y yield change, bp)",
        "vix_change_points": "dV (VIX change, pts)",
    }
    rows = []
    for col, label in cols.items():
        s = panel[col]
        rows.append({
            "Variable": col,
            "Label": label,
            "N": int(s.count()),
            "Mean": s.mean(),
            "SD": s.std(ddof=1),
            "Median": s.median(),
            "Minimum": s.min(),
            "P05": s.quantile(0.05),
            "P25": s.quantile(0.25),
            "P75": s.quantile(0.75),
            "P95": s.quantile(0.95),
            "Maximum": s.max(),
            "Skewness": s.skew(),
            "Excess_Kurtosis": s.kurt(),  # Fisher excess kurtosis
        })
    desc = pd.DataFrame(rows)
    desc.to_csv(TABLES / "01_tech_descriptive_statistics.csv", index=False)

    # CPI vs Non-CPI comparison
    cpi_rows = []
    for flag, name in [(0, "Non-CPI days"), (1, "CPI days")]:
        sub = panel[panel["cpi_day"] == flag]
        cpi_rows.append({
            "Day_Type": name,
            "N": len(sub),
            "Mean_Abs_C_bps": sub["kalshi_easing_bps"].abs().mean(),
            "Median_Abs_C_bps": sub["kalshi_easing_bps"].abs().median(),
            "P95_Abs_C_bps": sub["kalshi_easing_bps"].abs().quantile(0.95),
            "Mean_Y_tech_pp": sub["tech_relative_return_pp"].mean(),
            "SD_Y_tech_pp": sub["tech_relative_return_pp"].std(ddof=1),
            "Mean_Y_QQQ_pp": sub["qqq_relative_return_pp"].mean(),
            "SD_Y_QQQ_pp": sub["qqq_relative_return_pp"].std(ddof=1),
            "SD_Y_smallcap_pp": sub["relative_return_pp"].std(ddof=1),
        })
    cpi_df = pd.DataFrame(cpi_rows)
    cpi_df.to_csv(TABLES / "02_tech_cpi_comparison.csv", index=False)

    # Welch t-test & Levene test for Y_tech on CPI vs non-CPI days
    y0 = panel.loc[panel["cpi_day"] == 0, "tech_relative_return_pp"]
    y1 = panel.loc[panel["cpi_day"] == 1, "tech_relative_return_pp"]
    t_mean, p_mean = stats.ttest_ind(y1, y0, equal_var=False)
    lev_stat, lev_p = stats.levene(y1, y0)

    # Correlation matrix + p-values (Equation Sheet §6: t = r*sqrt(n-2)/sqrt(1-r^2))
    corr_cols = [
        "tech_relative_return_pp",
        "qqq_relative_return_pp",
        "kalshi_easing_bps",
        "market_excess_pct",
        "yield2_change_bps",
        "vix_change_points",
    ]
    corr = panel[corr_cols].corr()
    corr.to_csv(TABLES / "03_tech_correlation_matrix.csv")

    n = len(panel)
    corr_tests = []
    for col in corr_cols[1:]:
        r = panel["tech_relative_return_pp"].corr(panel[col])
        t_val = r * np.sqrt(n - 2) / np.sqrt(1 - r ** 2)
        p_val = 2 * stats.t.sf(abs(t_val), df=n - 2)
        corr_tests.append({"Variable": col, "Pearson_r_with_Y_tech": r, "t_stat": t_val, "p_value": p_val})
    pd.DataFrame(corr_tests).to_csv(TABLES / "03b_tech_correlation_tests.csv", index=False)

    return {
        "cpi_mean_welch_t": float(t_mean),
        "cpi_mean_welch_p": float(p_mean),
        "cpi_var_levene_stat": float(lev_stat),
        "cpi_var_levene_p": float(lev_p),
    }


def fit_nested_models(panel: pd.DataFrame, y_col: str, prefix: str) -> dict:
    """Fit Models 1–4 with clustered SEs (primary), classical OLS SEs, and HAC SEs."""
    y = panel[y_col]
    n = len(panel)
    groups = panel["event"]

    ols_fits = {}
    cl_fits = {}
    hac_fits = {}
    coef_rows = []
    sel_rows = []

    # First fit Model 4 (full) to get MSE_full for Mallows' C_p
    X_full = sm.add_constant(panel[MODEL_SPECS["Model 4 (+ Interaction)"]], has_constant="add")
    full_ols = sm.OLS(y, X_full).fit()
    mse_full = full_ols.mse_resid

    for idx, (name, cols) in enumerate(MODEL_SPECS.items(), 1):
        X = sm.add_constant(panel[cols], has_constant="add")
        assert np.linalg.matrix_rank(X) == X.shape[1], f"{name} rank-deficient"
        fit_ols = sm.OLS(y, X).fit()
        fit_cl = sm.OLS(y, X).fit(
            cov_type="cluster",
            cov_kwds={"groups": groups, "use_correction": True},
            use_t=True,
        )
        fit_hac = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": 5}, use_t=True)
        ols_fits[idx] = fit_ols
        cl_fits[idx] = fit_cl
        hac_fits[idx] = fit_hac

        p = X.shape[1]
        sse = float(fit_ols.ssr)
        mse = float(fit_ols.mse_resid)
        # Kutner / Equation Sheet §12 AIC_p = n*log(SSE_p) - n*log(n) + 2*p
        aic_kutner = n * np.log(sse) - n * np.log(n) + 2 * p
        cp = sse / mse_full - (n - 2 * p)

        sel_rows.append({
            "Model": name,
            "p_params": p,
            "df_resid": int(fit_ols.df_resid),
            "SSE": sse,
            "MSE": mse,
            "R2": float(fit_ols.rsquared),
            "Adj_R2": float(fit_ols.rsquared_adj),
            "AIC_statsmodels": float(fit_ols.aic),
            "AIC_p_Kutner": float(aic_kutner),
            "BIC": float(fit_ols.bic),
            "Mallows_Cp": float(cp),
            "Overall_F_OLS": float(fit_ols.fvalue),
            "Overall_F_pval": float(fit_ols.f_pvalue),
        })

        ci_cl = fit_cl.conf_int()
        for term in X.columns:
            coef_rows.append({
                "Model": name,
                "Term": term,
                "Estimate": float(fit_cl.params[term]),
                "SE_Clustered": float(fit_cl.bse[term]),
                "t_Clustered": float(fit_cl.tvalues[term]),
                "p_Clustered": float(fit_cl.pvalues[term]),
                "CI95_Low_Clustered": float(ci_cl.loc[term, 0]),
                "CI95_High_Clustered": float(ci_cl.loc[term, 1]),
                "SE_OLS": float(fit_ols.bse[term]),
                "p_OLS": float(fit_ols.pvalues[term]),
                "SE_HAC5": float(fit_hac.bse[term]),
                "p_HAC5": float(fit_hac.pvalues[term]),
            })

        if prefix == "tech_xlk":
            (TABLES / f"ols_summary_model_{idx}.txt").write_text(fit_cl.summary().as_text() + "\n")

    pd.DataFrame(coef_rows).to_csv(TABLES / f"{prefix}_coefficients.csv", index=False)
    pd.DataFrame(sel_rows).to_csv(TABLES / f"{prefix}_model_selection.csv", index=False)

    # Nested hypothesis tests (both classical General Linear F-test and cluster-robust t/Wald tests)
    nested_rows = []
    comparisons = [
        ("M1 -> M2 (Add C: eta = 0)", 1, 2, "kalshi_easing_bps"),
        ("M2 -> M3 (Add D: delta = 0)", 2, 3, "cpi_day"),
        ("M3 -> M4 (Add C*D: lambda = 0)", 3, 4, "kalshi_cpi_interaction"),
        ("M1 -> M4 (Joint: eta=delta=lambda=0)", 1, 4, None),
    ]
    for label, r_idx, f_idx, term in comparisons:
        fr, ff = ols_fits[r_idx], ols_fits[f_idx]
        df_diff = int(fr.df_resid - ff.df_resid)
        extra_ssr = float(fr.ssr - ff.ssr)
        f_calc = (extra_ssr / df_diff) / ff.mse_resid
        f_pval = float(stats.f.sf(f_calc, df_diff, ff.df_resid))
        row = {
            "Comparison": label,
            "Extra_SSR": extra_ssr,
            "df_num": df_diff,
            "df_den": int(ff.df_resid),
            "General_Linear_F_OLS": float(f_calc),
            "p_val_F_OLS": f_pval,
            "Delta_Adj_R2": float(ff.rsquared_adj - fr.rsquared_adj),
        }
        if term is not None:
            row["Clustered_t"] = float(cl_fits[f_idx].tvalues[term])
            row["Clustered_p"] = float(cl_fits[f_idx].pvalues[term])
        else:
            w = cl_fits[4].wald_test("kalshi_easing_bps = 0, cpi_day = 0, kalshi_cpi_interaction = 0", scalar=True)
            row["Clustered_t"] = float(w.statistic)
            row["Clustered_p"] = float(w.pvalue)
        nested_rows.append(row)

    # Linear combination test (Equation Sheet §5): psi = eta + lambda = 0 (CPI-day total Kalshi slope)
    lc_cl = cl_fits[4].t_test("kalshi_easing_bps + kalshi_cpi_interaction = 0")
    lc_ols = ols_fits[4].t_test("kalshi_easing_bps + kalshi_cpi_interaction = 0")
    lc_ci = lc_cl.conf_int()
    lc_summary = {
        "psi_hat_eta_plus_lambda": float(lc_cl.effect.item()),
        "se_clustered": float(lc_cl.sd.item()),
        "t_clustered": float(lc_cl.tvalue.item()),
        "p_clustered": float(lc_cl.pvalue.item()),
        "ci95_low_clustered": float(lc_ci[0, 0]),
        "ci95_high_clustered": float(lc_ci[0, 1]),
        "se_ols": float(lc_ols.sd.item()),
        "t_ols": float(lc_ols.tvalue.item()),
        "p_ols": float(lc_ols.pvalue.item()),
    }
    pd.DataFrame(nested_rows).to_csv(TABLES / f"{prefix}_nested_tests.csv", index=False)
    (TABLES / f"{prefix}_cpi_slope_linear_combo.json").write_text(json.dumps(lc_summary, indent=2) + "\n")

    return {"ols": ols_fits, "cluster": cl_fits, "hac": hac_fits, "cpi_slope": lc_summary}


def run_diagnostics(panel: pd.DataFrame, fit_ols, fit_cl) -> dict:
    """VIFs, Breusch-Pagan, Shapiro-Wilk, Jarque-Bera, Durbin-Watson, Cook's D, DFFITS, DFBETAS."""
    cols = MODEL_SPECS["Model 4 (+ Interaction)"]
    X = sm.add_constant(panel[cols], has_constant="add")
    n, p = X.shape

    # VIFs for Model 2 (no interaction) and Model 4 (with interaction)
    vif_rows = []
    X2 = sm.add_constant(panel[MODEL_SPECS["Model 2 (+ Kalshi)"]], has_constant="add")
    for i, col in enumerate(X.columns):
        if col == "const":
            continue
        vif_m4 = variance_inflation_factor(X.values, i)
        vif_m2 = variance_inflation_factor(X2.values, list(X2.columns).index(col)) if col in X2.columns else np.nan
        vif_rows.append({"Predictor": col, "VIF_Model2": float(vif_m2), "VIF_Model4": float(vif_m4)})
    pd.DataFrame(vif_rows).to_csv(TABLES / "05_tech_vif.csv", index=False)

    # Residual tests
    resid = fit_ols.resid
    bp_lm, bp_lmp, bp_f, bp_fp = het_breuschpagan(resid, X)
    sw_stat, sw_p = stats.shapiro(resid)
    jb_stat, jb_p, jb_skew, jb_kurt = jarque_bera(resid)
    dw = durbin_watson(resid)

    # Influence measures (Equation Sheet §10)
    infl = fit_ols.get_influence()
    h = infl.hat_matrix_diag
    cooks_d = infl.cooks_distance[0]
    dffits = infl.dffits[0]
    dfbetas = infl.dfbetas
    stud_resid = infl.resid_studentized_external

    cooks_thresh = 4.0 / n
    lev_thresh = 2.0 * p / n
    dffits_thresh = 2.0 * np.sqrt(p / n)
    dfbetas_thresh = 2.0 / np.sqrt(n)

    infl_df = pd.DataFrame({
        "date": panel["date"],
        "event": panel["event"],
        "cpi_day": panel["cpi_day"],
        "Y_tech_pp": panel["tech_relative_return_pp"],
        "C_kalshi_bps": panel["kalshi_easing_bps"],
        "fitted": fit_ols.fittedvalues,
        "resid": resid,
        "studentized_resid": stud_resid,
        "leverage_hii": h,
        "cooks_d": cooks_d,
        "dffits": dffits,
        "dfbeta_kalshi": dfbetas[:, list(X.columns).index("kalshi_easing_bps")],
        "dfbeta_interaction": dfbetas[:, list(X.columns).index("kalshi_cpi_interaction")],
    })
    infl_df.sort_values("cooks_d", ascending=False).head(20).to_csv(
        TABLES / "06_tech_top20_influential_days.csv", index=False
    )

    # Refit Model 4 excluding high-Cook's-D observations (D_i > 4/n)
    keep = cooks_d <= cooks_thresh
    sub = panel.loc[keep].reset_index(drop=True)
    X_sub = sm.add_constant(sub[cols], has_constant="add")
    fit_sub_cl = sm.OLS(sub["tech_relative_return_pp"], X_sub).fit(
        cov_type="cluster", cov_kwds={"groups": sub["event"], "use_correction": True}, use_t=True
    )
    lc_sub = fit_sub_cl.t_test("kalshi_easing_bps + kalshi_cpi_interaction = 0")

    diag_summary = {
        "n": n,
        "p": p,
        "breusch_pagan_LM": float(bp_lm),
        "breusch_pagan_p": float(bp_lmp),
        "breusch_pagan_F": float(bp_f),
        "breusch_pagan_F_p": float(bp_fp),
        "shapiro_wilk_W": float(sw_stat),
        "shapiro_wilk_p": float(sw_p),
        "jarque_bera_stat": float(jb_stat),
        "jarque_bera_p": float(jb_p),
        "resid_skewness": float(jb_skew),
        "resid_kurtosis_total": float(jb_kurt),
        "durbin_watson": float(dw),
        "cooks_d_threshold_4_over_n": float(cooks_thresh),
        "n_high_cooks_d": int((cooks_d > cooks_thresh).sum()),
        "max_cooks_d": float(cooks_d.max()),
        "max_cooks_d_date": str(panel.loc[np.argmax(cooks_d), "date"]),
        "leverage_threshold_2p_over_n": float(lev_thresh),
        "n_high_leverage": int((h > lev_thresh).sum()),
        "max_leverage": float(h.max()),
        "dffits_threshold": float(dffits_thresh),
        "n_high_dffits": int((np.abs(dffits) > dffits_thresh).sum()),
        "dfbetas_threshold": float(dfbetas_thresh),
        "refit_excl_high_cooks_n": int(len(sub)),
        "refit_excl_high_cooks_eta": float(fit_sub_cl.params["kalshi_easing_bps"]),
        "refit_excl_high_cooks_eta_p": float(fit_sub_cl.pvalues["kalshi_easing_bps"]),
        "refit_excl_high_cooks_lambda": float(fit_sub_cl.params["kalshi_cpi_interaction"]),
        "refit_excl_high_cooks_lambda_p": float(fit_sub_cl.pvalues["kalshi_cpi_interaction"]),
        "refit_excl_high_cooks_cpi_slope": float(lc_sub.effect.item()),
        "refit_excl_high_cooks_cpi_slope_p": float(lc_sub.pvalue.item()),
    }
    (TABLES / "07_tech_diagnostics_summary.json").write_text(json.dumps(diag_summary, indent=2) + "\n")
    return {"summary": diag_summary, "infl_df": infl_df, "fit_sub_cl": fit_sub_cl}


def run_sensitivity_checks(panel: pd.DataFrame, xl_fit_cl, qqq_fit_cl, sub_fit_cl) -> pd.DataFrame:
    """Huber RLM, active-volume filter, Fama-French sensitivity, LOOCV by meeting, asymmetric repricing."""
    cols = MODEL_SPECS["Model 4 (+ Interaction)"]
    rows = []

    def record(label: str, fit, n_obs: int, is_rlm: bool = False):
        eta = float(fit.params["kalshi_easing_bps"])
        lam = float(fit.params["kalshi_cpi_interaction"])
        eta_se = float(fit.bse["kalshi_easing_bps"])
        lam_se = float(fit.bse["kalshi_cpi_interaction"])
        eta_p = float(fit.pvalues["kalshi_easing_bps"])
        lam_p = float(fit.pvalues["kalshi_cpi_interaction"])
        if is_rlm:
            cpi_slope = eta + lam
            cpi_se = np.nan
            cpi_p = np.nan
        else:
            lc = fit.t_test("kalshi_easing_bps + kalshi_cpi_interaction = 0")
            cpi_slope = float(lc.effect.item())
            cpi_se = float(lc.sd.item())
            cpi_p = float(lc.pvalue.item())
        rows.append({
            "Specification": label,
            "N": n_obs,
            "eta_nonCPI": eta,
            "eta_SE": eta_se,
            "eta_p": eta_p,
            "lambda_interaction": lam,
            "lambda_SE": lam_se,
            "lambda_p": lam_p,
            "CPI_total_slope": cpi_slope,
            "CPI_slope_SE": cpi_se,
            "CPI_slope_p": cpi_p,
        })

    record("Baseline XLK - SPY (Clustered SE)", xl_fit_cl, len(panel))
    record("Alternative Tech ETF: QQQ - SPY (Clustered SE)", qqq_fit_cl, len(panel))
    record("Excl. High Cook's D (> 4/n)", sub_fit_cl, int(sub_fit_cl.nobs))

    # Huber RLM
    X4 = sm.add_constant(panel[cols], has_constant="add")
    huber = sm.RLM(panel["tech_relative_return_pp"], X4, M=sm.robust.norms.HuberT()).fit()
    record("Huber Robust Regression (RLM)", huber, len(panel), is_rlm=True)

    # Active-volume filter (both days > 0 contracts)
    act = panel[(panel["volume_today"] > 0) & (panel["volume_previous"] > 0)].reset_index(drop=True)
    X_act = sm.add_constant(act[cols], has_constant="add")
    fit_act = sm.OLS(act["tech_relative_return_pp"], X_act).fit(
        cov_type="cluster", cov_kwds={"groups": act["event"], "use_correction": True}, use_t=True
    )
    record("Active Kalshi Volume (>0 both days)", fit_act, len(act))

    # Fama-French extra factors (HML, RMW, CMA individually and together, per docs/methodology.md)
    for extra_name, extra_cols in [
        ("+ HML (Value factor)", ["HML"]),
        ("+ RMW (Profitability)", ["RMW"]),
        ("+ CMA (Investment)", ["CMA"]),
        ("+ HML, RMW, CMA (FF4)", ["HML", "RMW", "CMA"]),
    ]:
        X_ff = sm.add_constant(panel[cols + extra_cols], has_constant="add")
        fit_ff = sm.OLS(panel["tech_relative_return_pp"], X_ff).fit(
            cov_type="cluster", cov_kwds={"groups": panel["event"], "use_correction": True}, use_t=True
        )
        record(f"XLK {extra_name}", fit_ff, len(panel))

    sens_df = pd.DataFrame(rows)
    sens_df.to_csv(TABLES / "08_tech_sensitivity_checks.csv", index=False)

    # Leave-one-meeting-cycle-out stability across all 40 clusters
    loocv_rows = []
    for ev in sorted(panel["event"].unique()):
        sub = panel[panel["event"] != ev]
        X_s = sm.add_constant(sub[cols], has_constant="add")
        f_s = sm.OLS(sub["tech_relative_return_pp"], X_s).fit()
        loocv_rows.append({
            "dropped_event": ev,
            "n_remaining": len(sub),
            "eta": float(f_s.params["kalshi_easing_bps"]),
            "lambda": float(f_s.params["kalshi_cpi_interaction"]),
            "cpi_slope": float(f_s.params["kalshi_easing_bps"] + f_s.params["kalshi_cpi_interaction"]),
        })
    loocv_df = pd.DataFrame(loocv_rows)
    loocv_df.to_csv(TABLES / "08b_tech_leave_one_meeting_out.csv", index=False)

    # Secondary pre-specified check: asymmetric easing (C > 0) vs tightening (C < 0)
    asym = panel.copy()
    asym["kalshi_easing_pos"] = np.maximum(asym["kalshi_easing_bps"], 0.0)
    asym["kalshi_tightening_neg"] = np.minimum(asym["kalshi_easing_bps"], 0.0)
    X_asym = sm.add_constant(
        asym[BASE_CONTROLS + ["kalshi_easing_pos", "kalshi_tightening_neg", "cpi_day"]],
        has_constant="add",
    )
    fit_asym = sm.OLS(asym["tech_relative_return_pp"], X_asym).fit(
        cov_type="cluster", cov_kwds={"groups": asym["event"], "use_correction": True}, use_t=True
    )
    asym_test = fit_asym.t_test("kalshi_easing_pos - kalshi_tightening_neg = 0")
    asym_out = {
        "easing_pos_coef": float(fit_asym.params["kalshi_easing_pos"]),
        "easing_pos_se": float(fit_asym.bse["kalshi_easing_pos"]),
        "easing_pos_p": float(fit_asym.pvalues["kalshi_easing_pos"]),
        "tightening_neg_coef": float(fit_asym.params["kalshi_tightening_neg"]),
        "tightening_neg_se": float(fit_asym.bse["kalshi_tightening_neg"]),
        "tightening_neg_p": float(fit_asym.pvalues["kalshi_tightening_neg"]),
        "diff_test_t": float(asym_test.tvalue.item()),
        "diff_test_p": float(asym_test.pvalue.item()),
    }
    (TABLES / "08c_tech_asymmetric_repricing.json").write_text(json.dumps(asym_out, indent=2) + "\n")
    return sens_df


def run_validation_mspr(panel: pd.DataFrame) -> pd.DataFrame:
    """Chronological MSPR vs. MSE validation across complete FOMC meeting cycles (Rubric V.b.ii)."""
    # Order meeting cycles chronologically by meeting_date
    meetings = (
        panel.groupby("event", as_index=False)["meeting_date"]
        .first()
        .sort_values("meeting_date")
        .reset_index(drop=True)
    )
    n_train_cycles = 32  # 80% of 40 cycles
    train_events = set(meetings.iloc[:n_train_cycles]["event"])
    test_events = set(meetings.iloc[n_train_cycles:]["event"])

    train = panel[panel["event"].isin(train_events)].reset_index(drop=True)
    test = panel[panel["event"].isin(test_events)].reset_index(drop=True)

    rows = []
    for name, cols in MODEL_SPECS.items():
        X_tr = sm.add_constant(train[cols], has_constant="add")
        X_te = sm.add_constant(test[cols], has_constant="add")
        fit = sm.OLS(train["tech_relative_return_pp"], X_tr).fit()
        pred = fit.predict(X_te)
        resid_te = test["tech_relative_return_pp"] - pred
        mspr = float(np.mean(resid_te ** 2))
        mse_tr = float(fit.mse_resid)
        sst_te = float(np.sum((test["tech_relative_return_pp"] - train["tech_relative_return_pp"].mean()) ** 2))
        r2_oos = 1.0 - float(np.sum(resid_te ** 2)) / sst_te
        rows.append({
            "Model": name,
            "Train_Cycles": n_train_cycles,
            "Test_Cycles": len(test_events),
            "Train_N": len(train),
            "Test_N": len(test),
            "Train_Period": f"{train['date'].min()} to {train['date'].max()}",
            "Test_Period": f"{test['date'].min()} to {test['date'].max()}",
            "Train_MSE": mse_tr,
            "Test_MSPR": mspr,
            "MSPR_to_MSE_Ratio": mspr / mse_tr,
            "Test_RMSE_pp": float(np.sqrt(mspr)),
            "OOS_R2": float(r2_oos),
        })
    val_df = pd.DataFrame(rows)
    val_df.to_csv(TABLES / "09_tech_validation_mspr_vs_mse.csv", index=False)
    return val_df


def make_figures(panel: pd.DataFrame, px: pd.DataFrame, fit4_ols, infl_df: pd.DataFrame, sens_df: pd.DataFrame):
    """Generate 5 labeled, report-ready figures."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelcolor": "#222222",
        "text.color": "#222222",
        "axes.titleweight": "bold",
        "axes.titlesize": 12,
        "grid.alpha": 0.25,
    })

    # Figure 1: Cumulative adjusted-price performance (XLK, QQQ, SPY, IWM)
    px_dt = px.copy()
    px_dt.index = pd.to_datetime(px_dt.index)
    fig, ax = plt.subplots(figsize=(9.0, 4.0))
    styles = [
        ("XLK", "#1f4e79", "-", 1.9),
        ("QQQ", "#6c4f9e", "--", 1.5),
        ("SPY", "#c66b38", "-", 1.6),
        ("IWM", "#267481", ":", 1.4),
    ]
    for ticker, color, ls, lw in styles:
        norm = 100.0 * px_dt[ticker] / px_dt[ticker].iloc[0]
        tot = norm.iloc[-1] - 100.0
        ax.plot(px_dt.index, norm, label=f"{ticker} ({tot:+.1f}%)", color=color, linestyle=ls, lw=lw)
    ax.set(
        title="Cumulative Adjusted-Price Performance: Tech (XLK, QQQ) vs. SPY and IWM",
        ylabel="Adjusted Price Index (Dec 1, 2021 = 100)",
        xlabel="Date",
    )
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.grid(axis="y")
    ax.legend(frameon=False, ncol=2, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIGURES / "01_tech_cumulative_performance.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # Figure 2: Scatter of Kalshi Repricing vs XLK - SPY return, split by CPI vs Non-CPI
    fig, ax = plt.subplots(figsize=(8.8, 4.4))
    for flag, label, color, alpha, size in [
        (0, f"Non-CPI day (n={(panel['cpi_day']==0).sum():,})", "#4d88b5", 0.35, 16),
        (1, f"CPI release day (n={(panel['cpi_day']==1).sum():,})", "#d96b27", 0.85, 28),
    ]:
        sub = panel[panel["cpi_day"] == flag]
        ax.scatter(sub["kalshi_easing_bps"], sub["tech_relative_return_pp"], color=color, alpha=alpha, s=size, label=label, edgecolors="none")
        slope, intercept = np.polyfit(sub["kalshi_easing_bps"], sub["tech_relative_return_pp"], 1)
        xs = np.linspace(sub["kalshi_easing_bps"].min(), sub["kalshi_easing_bps"].max(), 100)
        ax.plot(xs, intercept + slope * xs, color=color, lw=2.0)
    ax.axhline(0, color="#666666", lw=0.8, ls="--")
    ax.axvline(0, color="#666666", lw=0.8, ls="--")
    ax.set(
        title="Kalshi Rate Repricing and Tech-Sector Relative Returns (XLK − SPY)",
        xlabel="Kalshi Easing-Oriented Repricing, C_t (basis points; positive = lower expected rate)",
        ylabel="XLK − SPY Daily Return, Y_t^tech (percentage points)",
    )
    ax.text(0.01, 0.02, "Lines show separate within-group unconditional OLS fits (descriptive, not causal).",
            transform=ax.transAxes, fontsize=8.5, color="#555555")
    ax.grid(True, alpha=0.2)
    ax.legend(frameon=True, facecolor="white", framealpha=0.9)
    fig.tight_layout()
    fig.savefig(FIGURES / "02_tech_kalshi_scatter_cpi.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # Figure 3: Correlation heatmap for Tech
    corr_cols = [
        "tech_relative_return_pp",
        "kalshi_easing_bps",
        "market_excess_pct",
        "yield2_change_bps",
        "vix_change_points",
    ]
    pretty = ["XLK − SPY\nreturn", "Kalshi\nrepricing", "Market excess\nreturn", "2-year yield\nchange", "VIX\nchange"]
    cm = panel[corr_cols].corr().to_numpy()
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    im = ax.imshow(cm, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(pretty)))
    ax.set_yticks(range(len(pretty)))
    ax.set_xticklabels(pretty, fontsize=9)
    ax.set_yticklabels(pretty, fontsize=9)
    for i in range(len(pretty)):
        for j in range(len(pretty)):
            val = cm[i, j]
            txt_color = "white" if abs(val) > 0.55 else "#111111"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=txt_color, fontsize=9.5, fontweight="bold")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("Pearson Correlation")
    ax.set_title("Correlation Structure: Tech Relative Returns, Kalshi & Controls")
    fig.tight_layout()
    fig.savefig(FIGURES / "03_tech_correlation_heatmap.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # Figure 4: 2x2 Diagnostic Panel for Model 4
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.2))
    fitted = fit4_ols.fittedvalues.to_numpy()
    resid = fit4_ols.resid.to_numpy()
    stud = infl_df["studentized_resid"].to_numpy()
    h = infl_df["leverage_hii"].to_numpy()
    cd = infl_df["cooks_d"].to_numpy()

    # (a) Residuals vs Fitted
    ax = axes[0, 0]
    ax.scatter(fitted, resid, s=12, alpha=0.45, color="#1f4e79", edgecolors="none")
    ax.axhline(0, color="#c66b38", ls="--", lw=1.2)
    ax.set(title="(a) Residuals vs. Fitted Values", xlabel="Fitted Values (pp)", ylabel="Residuals (pp)")
    ax.grid(True, alpha=0.2)

    # (b) Normal Q-Q Plot
    ax = axes[0, 1]
    (osm, osr), (slope, intercept, _) = stats.probplot(stud, dist="norm")
    ax.scatter(osm, osr, s=12, alpha=0.5, color="#1f4e79", edgecolors="none")
    ax.plot(osm, intercept + slope * osm, color="#c66b38", lw=1.4)
    ax.set(title="(b) Normal Q-Q Plot (Studentized Residuals)", xlabel="Theoretical Quantiles", ylabel="Externally Studentized Residuals")
    ax.grid(True, alpha=0.2)

    # (c) Scale-Location
    ax = axes[1, 0]
    ax.scatter(fitted, np.sqrt(np.abs(stud)), s=12, alpha=0.45, color="#1f4e79", edgecolors="none")
    ax.set(title="(c) Scale-Location Plot", xlabel="Fitted Values (pp)", ylabel=r"$\sqrt{|\mathrm{Studentized\ Residual}|}$")
    ax.grid(True, alpha=0.2)

    # (d) Cook's Distance vs Leverage
    ax = axes[1, 1]
    ax.scatter(h, cd, s=14, alpha=0.5, color="#1f4e79", edgecolors="none")
    ax.axhline(4.0 / len(panel), color="#c66b38", ls="--", lw=1.1, label=f"Cook's D = 4/n ({4.0/len(panel):.4f})")
    ax.axvline(2.0 * 7 / len(panel), color="#267481", ls=":", lw=1.1, label=f"Leverage = 2p/n ({2.0*7/len(panel):.4f})")
    top5 = infl_df.sort_values("cooks_d", ascending=False).head(5)
    for _, r in top5.iterrows():
        ax.annotate(r["date"], (r["leverage_hii"], r["cooks_d"]), fontsize=7.5, xytext=(4, 2), textcoords="offset points")
    ax.set(title="(d) Cook's Distance vs. Leverage", xlabel="Leverage ($h_{ii}$)", ylabel="Cook's Distance ($D_i$)")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.grid(True, alpha=0.2)

    fig.suptitle("Model 4 Regression Diagnostics — Tech Sector (XLK − SPY)", fontsize=13.5, fontweight="bold", y=0.99)
    fig.tight_layout()
    fig.savefig(FIGURES / "04_tech_model4_diagnostics.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # Figure 5: Coefficient sensitivity plot (eta and CPI total slope across specifications)
    plot_specs = sens_df.iloc[:5].copy()  # Baseline, QQQ, Excl Cook's D, Huber, Active Volume
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), sharey=True)
    y_pos = np.arange(len(plot_specs))
    labels = plot_specs["Specification"].tolist()

    for ax, est_col, se_col, title in [
        (axes[0], "eta_nonCPI", "eta_SE", r"Non-CPI Kalshi Slope ($\hat{\eta}$)"),
        (axes[1], "CPI_total_slope", "CPI_slope_SE", r"CPI-Day Total Kalshi Slope ($\hat{\eta} + \hat{\lambda}$)"),
    ]:
        vals = plot_specs[est_col].to_numpy()
        ses = plot_specs[se_col].to_numpy()
        for i, (v, se) in enumerate(zip(vals, ses)):
            if np.isfinite(se):
                ax.errorbar(v, i, xerr=1.96 * se, fmt="o", color="#1f4e79", capsize=3.5, lw=1.5)
            else:
                ax.plot(v, i, "D", color="#c66b38", ms=6, label="Huber point est.")
        ax.axvline(0, color="#666666", ls="--", lw=1.0)
        ax.set_title(title)
        ax.set_xlabel("Percentage points per +1 bp Kalshi easing (95% CI)")
        ax.grid(axis="x", alpha=0.25)

    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(labels, fontsize=9)
    axes[0].invert_yaxis()
    fig.suptitle("Sensitivity of Kalshi Rate-Repricing Slope Across Specifications (Tech Sector)", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES / "05_tech_robustness_coefficients.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)

    panel, px = build_tech_panel()
    desc_tests = compute_descriptive_stats(panel)
    xlk_res = fit_nested_models(panel, "tech_relative_return_pp", "04_tech_xlk")
    qqq_res = fit_nested_models(panel, "qqq_relative_return_pp", "04b_tech_qqq")
    diag_res = run_diagnostics(panel, xlk_res["ols"][4], xlk_res["cluster"][4])
    sens_df = run_sensitivity_checks(panel, xlk_res["cluster"][4], qqq_res["cluster"][4], diag_res["fit_sub_cl"])
    val_df = run_validation_mspr(panel)
    make_figures(panel, px, xlk_res["ols"][4], diag_res["infl_df"], sens_df)

    # Save master JSON summary for easy cross-checking
    summary = {
        "sample_n": len(panel),
        "date_range": [panel["date"].min(), panel["date"].max()],
        "fomc_clusters": int(panel["event"].nunique()),
        "cpi_days": int(panel["cpi_day"].sum()),
        "non_cpi_days": int((panel["cpi_day"] == 0).sum()),
        "timestamp_aligned": False,
        "cumulative_returns_pct": {
            t: float(100.0 * (px[t].iloc[-1] / px[t].iloc[0] - 1.0)) for t in ("XLK", "QQQ", "SPY", "IWM")
        },
        "descriptive_tests": desc_tests,
        "xlk_model4_cpi_slope": xlk_res["cpi_slope"],
        "qqq_model4_cpi_slope": qqq_res["cpi_slope"],
        "diagnostics": diag_res["summary"],
        "validation_model4": val_df[val_df["Model"] == "Model 4 (+ Interaction)"].iloc[0].to_dict(),
    }
    (TABLES / "00_master_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("Tech-sector analysis complete. Saved tables to", TABLES, "and figures to", FIGURES)


if __name__ == "__main__":
    main()
