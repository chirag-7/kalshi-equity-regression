"""STAT GU4205/GR5205 Project — Tech Sector Analysis (Chirag Mahaveer Chivate, cc5556).

Streamlined, textbook-aligned pipeline using STAT GU4205/GR5205 methods (Kutner Ch. 1–10):
  1. Builds the 1,143-day tech-sector daily panel (XLK - SPY) matched 1-to-1 with the
     team's small-cap panel (2021-12-02 to 2026-09-30, 40 FOMC cycles, 54 CPI days).
  2. Computes descriptive statistics, CPI vs. non-CPI breakdown, and Pearson correlation t-tests.
  3. Estimates Models 1–4 by standard OLS with Extra Sums of Squares, General Linear F-tests,
     linear-combination t-test for CPI-day total slope (eta + lambda), and model-selection
     metrics (Adj R^2, Kutner AIC_p, Mallows' C_p).
  4. Runs course regression diagnostics: Residuals vs. Fitted, Normal Q-Q plot, Scale-Location,
     Breusch-Pagan (homoskedasticity), Shapiro-Wilk (normality), VIF (multicollinearity),
     and influential-observation checks (leverage h_ii, studentized residuals, Cook's D,
     DFFITS, DFBETAS) plus OLS refit excluding high-Cook's-D days.
  5. Computes chronological MSPR vs. MSE validation across complete FOMC meeting cycles.
  6. Generates four labeled figures for the report and appendix.

Timestamp note:
  Every row retains timestamp_aligned=False from daily_eda_candidate.csv because the source
  Kalshi daily series uses UTC days rather than 16:00 ET equity closes.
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
    """Merge XLK dividend-adjusted returns onto the 1,143-day candidate panel."""
    panel = pd.read_csv(RAW / "daily_eda_candidate.csv").sort_values("date").reset_index(drop=True)
    px = pd.concat([load_yahoo_adjclose(t) for t in ("SPY", "IWM", "XLK")], axis=1).sort_index()
    assert not px.isna().any().any(), "Unexpected NaN in Yahoo adjusted prices"

    # Cross-check SPY returns against daily_eda_candidate.csv
    spy_check = 100.0 * (
        px["SPY"].loc[panel["date"]].to_numpy() / px["SPY"].loc[panel["previous_equity_date"]].to_numpy() - 1.0
    )
    assert np.allclose(spy_check, panel["spy_return_pct"].to_numpy(), atol=1e-12), "SPY return mismatch"

    panel["xlk_return_pct"] = 100.0 * (
        px["XLK"].loc[panel["date"]].to_numpy() / px["XLK"].loc[panel["previous_equity_date"]].to_numpy() - 1.0
    )
    panel["tech_relative_return_pp"] = panel["xlk_return_pct"] - panel["spy_return_pct"]
    panel["kalshi_cpi_interaction"] = panel["kalshi_easing_bps"] * panel["cpi_day"]

    assert not panel["tech_relative_return_pp"].isna().any()
    assert not panel["date"].duplicated().any()
    assert (pd.to_datetime(panel["meeting_date"]) > pd.to_datetime(panel["date"])).all()
    assert len(panel) == 1143

    PROC.mkdir(parents=True, exist_ok=True)
    panel.to_csv(PROC / "tech_daily_panel.csv", index=False)
    px_win = px.loc["2021-12-01":"2026-09-30"]
    px_win.to_csv(PROC / "etf_adjusted_prices_with_tech.csv", index_label="date")
    return panel, px_win


def compute_descriptive_stats(panel: pd.DataFrame) -> dict:
    """Summary stats, CPI vs. non-CPI table, and Pearson correlation t-tests (Eq. Sheet §6)."""
    cols = {
        "tech_relative_return_pp": "Y_tech (XLK - SPY, pp)",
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
            "Excess_Kurtosis": s.kurt(),
        })
    pd.DataFrame(rows).to_csv(TABLES / "01_tech_descriptive_statistics.csv", index=False)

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
            "SD_Y_smallcap_pp": sub["relative_return_pp"].std(ddof=1),
        })
    pd.DataFrame(cpi_rows).to_csv(TABLES / "02_tech_cpi_comparison.csv", index=False)

    corr_cols = [
        "tech_relative_return_pp",
        "kalshi_easing_bps",
        "market_excess_pct",
        "yield2_change_bps",
        "vix_change_points",
    ]
    panel[corr_cols].corr().to_csv(TABLES / "03_tech_correlation_matrix.csv")

    n = len(panel)
    corr_tests = []
    for col in corr_cols[1:]:
        r = panel["tech_relative_return_pp"].corr(panel[col])
        t_val = r * np.sqrt(n - 2) / np.sqrt(1 - r ** 2)
        p_val = 2 * stats.t.sf(abs(t_val), df=n - 2)
        corr_tests.append({"Variable": col, "Pearson_r_with_Y_tech": r, "t_stat": t_val, "p_value": p_val})
    pd.DataFrame(corr_tests).to_csv(TABLES / "03b_tech_correlation_tests.csv", index=False)

    y0 = panel.loc[panel["cpi_day"] == 0, "tech_relative_return_pp"]
    y1 = panel.loc[panel["cpi_day"] == 1, "tech_relative_return_pp"]
    t_mean, p_mean = stats.ttest_ind(y1, y0, equal_var=False)
    lev_stat, lev_p = stats.levene(y1, y0)
    return {
        "cpi_mean_welch_t": float(t_mean),
        "cpi_mean_welch_p": float(p_mean),
        "cpi_var_levene_stat": float(lev_stat),
        "cpi_var_levene_p": float(lev_p),
    }


def fit_nested_ols(panel: pd.DataFrame) -> dict:
    """Fit Models 1–4 by OLS with Extra SSR, General Linear F-tests, linear combo test, and AIC_p / C_p."""
    y = panel["tech_relative_return_pp"]
    n = len(panel)

    X_full = sm.add_constant(panel[MODEL_SPECS["Model 4 (+ Interaction)"]], has_constant="add")
    mse_full = sm.OLS(y, X_full).fit().mse_resid

    fits = {}
    coef_rows = []
    sel_rows = []

    for idx, (name, cols) in enumerate(MODEL_SPECS.items(), 1):
        X = sm.add_constant(panel[cols], has_constant="add")
        assert np.linalg.matrix_rank(X) == X.shape[1], f"{name} rank-deficient"
        fit = sm.OLS(y, X).fit()
        fits[idx] = fit

        p = X.shape[1]
        sse = float(fit.ssr)
        mse = float(fit.mse_resid)
        # Equation Sheet §12: AIC_p = n*log(SSE_p) - n*log(n) + 2*p ; C_p = SSE_p / MSE_full - (n - 2p)
        aic_p = n * np.log(sse) - n * np.log(n) + 2 * p
        cp = sse / mse_full - (n - 2 * p)

        sel_rows.append({
            "Model": name,
            "p_params": p,
            "df_resid": int(fit.df_resid),
            "SSE": sse,
            "MSE": mse,
            "R2": float(fit.rsquared),
            "Adj_R2": float(fit.rsquared_adj),
            "AIC_p_Kutner": float(aic_p),
            "Mallows_Cp": float(cp),
            "Overall_F": float(fit.fvalue),
            "Overall_F_pval": float(fit.f_pvalue),
        })

        ci = fit.conf_int()
        for term in X.columns:
            coef_rows.append({
                "Model": name,
                "Term": term,
                "Estimate": float(fit.params[term]),
                "SE": float(fit.bse[term]),
                "t_stat": float(fit.tvalues[term]),
                "p_value": float(fit.pvalues[term]),
                "CI95_Low": float(ci.loc[term, 0]),
                "CI95_High": float(ci.loc[term, 1]),
            })

        (TABLES / f"ols_summary_model_{idx}.txt").write_text(fit.summary().as_text() + "\n")

    pd.DataFrame(coef_rows).to_csv(TABLES / "04_tech_ols_coefficients.csv", index=False)
    pd.DataFrame(sel_rows).to_csv(TABLES / "04b_tech_model_selection.csv", index=False)

    # Extra Sums of Squares & General Linear F-tests (Eq. Sheet §5 & §11)
    nested_rows = []
    comparisons = [
        ("M1 -> M2 (Add C: eta = 0)", 1, 2),
        ("M2 -> M3 (Add D: delta = 0)", 2, 3),
        ("M3 -> M4 (Add C*D: lambda = 0)", 3, 4),
        ("M1 -> M4 (Joint: eta = delta = lambda = 0)", 1, 4),
    ]
    for label, r_idx, f_idx in comparisons:
        fr, ff = fits[r_idx], fits[f_idx]
        df_num = int(fr.df_resid - ff.df_resid)
        extra_ssr = float(fr.ssr - ff.ssr)
        f_calc = (extra_ssr / df_num) / ff.mse_resid
        p_val = float(stats.f.sf(f_calc, df_num, ff.df_resid))
        nested_rows.append({
            "Comparison": label,
            "Extra_SSR": extra_ssr,
            "df_num": df_num,
            "df_den": int(ff.df_resid),
            "General_Linear_F": float(f_calc),
            "p_value": p_val,
            "Delta_Adj_R2": float(ff.rsquared_adj - fr.rsquared_adj),
        })
    pd.DataFrame(nested_rows).to_csv(TABLES / "04c_tech_nested_f_tests.csv", index=False)

    # Linear combination test (Eq. Sheet §5): psi = c^T beta = eta + lambda = 0
    lc = fits[4].t_test("kalshi_easing_bps + kalshi_cpi_interaction = 0")
    lc_ci = lc.conf_int()
    lc_out = {
        "psi_hat_eta_plus_lambda": float(lc.effect.item()),
        "se": float(lc.sd.item()),
        "t_stat": float(lc.tvalue.item()),
        "df": int(fits[4].df_resid),
        "p_value": float(lc.pvalue.item()),
        "ci95_low": float(lc_ci[0, 0]),
        "ci95_high": float(lc_ci[0, 1]),
    }
    (TABLES / "04d_tech_cpi_slope_linear_combo.json").write_text(json.dumps(lc_out, indent=2) + "\n")
    return {"fits": fits, "cpi_slope": lc_out}


def run_diagnostics(panel: pd.DataFrame, fit4) -> dict:
    """VIF (Ch. 7.8), Breusch-Pagan, Shapiro-Wilk, and Influence measures (Eq. Sheet §10, Ch. 10.2–10.4)."""
    cols = MODEL_SPECS["Model 4 (+ Interaction)"]
    X4 = sm.add_constant(panel[cols], has_constant="add")
    X2 = sm.add_constant(panel[MODEL_SPECS["Model 2 (+ Kalshi)"]], has_constant="add")
    n, p = X4.shape

    vif_rows = []
    for i, col in enumerate(X4.columns):
        if col == "const":
            continue
        vif_m4 = variance_inflation_factor(X4.values, i)
        vif_m2 = variance_inflation_factor(X2.values, list(X2.columns).index(col)) if col in X2.columns else np.nan
        vif_rows.append({"Predictor": col, "VIF_Model2": float(vif_m2), "VIF_Model4": float(vif_m4)})
    pd.DataFrame(vif_rows).to_csv(TABLES / "05_tech_vif.csv", index=False)

    resid = fit4.resid
    bp_lm, bp_lmp, bp_f, bp_fp = het_breuschpagan(resid, X4)
    sw_stat, sw_p = stats.shapiro(resid)

    infl = fit4.get_influence()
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
        "fitted": fit4.fittedvalues,
        "resid": resid,
        "studentized_resid": stud_resid,
        "leverage_hii": h,
        "cooks_d": cooks_d,
        "dffits": dffits,
        "dfbeta_kalshi": dfbetas[:, list(X4.columns).index("kalshi_easing_bps")],
        "dfbeta_interaction": dfbetas[:, list(X4.columns).index("kalshi_cpi_interaction")],
    })
    infl_df.sort_values("cooks_d", ascending=False).head(20).to_csv(
        TABLES / "06_tech_top20_influential_days.csv", index=False
    )

    # Remedial check: refit Model 4 by OLS excluding high-Cook's-D days (D_i > 4/n)
    sub = panel.loc[cooks_d <= cooks_thresh].reset_index(drop=True)
    fit_sub = sm.OLS(sub["tech_relative_return_pp"], sm.add_constant(sub[cols], has_constant="add")).fit()
    lc_sub = fit_sub.t_test("kalshi_easing_bps + kalshi_cpi_interaction = 0")

    diag = {
        "n": n,
        "p": p,
        "breusch_pagan_LM": float(bp_lm),
        "breusch_pagan_p": float(bp_lmp),
        "breusch_pagan_F": float(bp_f),
        "breusch_pagan_F_p": float(bp_fp),
        "shapiro_wilk_W": float(sw_stat),
        "shapiro_wilk_p": float(sw_p),
        "resid_skewness": float(pd.Series(resid).skew()),
        "resid_excess_kurtosis": float(pd.Series(resid).kurt()),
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
        "refit_excl_high_cooks_eta": float(fit_sub.params["kalshi_easing_bps"]),
        "refit_excl_high_cooks_eta_p": float(fit_sub.pvalues["kalshi_easing_bps"]),
        "refit_excl_high_cooks_cpi_day": float(fit_sub.params["cpi_day"]),
        "refit_excl_high_cooks_cpi_day_p": float(fit_sub.pvalues["cpi_day"]),
        "refit_excl_high_cooks_lambda": float(fit_sub.params["kalshi_cpi_interaction"]),
        "refit_excl_high_cooks_lambda_p": float(fit_sub.pvalues["kalshi_cpi_interaction"]),
        "refit_excl_high_cooks_cpi_slope": float(lc_sub.effect.item()),
        "refit_excl_high_cooks_cpi_slope_p": float(lc_sub.pvalue.item()),
    }
    (TABLES / "07_tech_diagnostics_summary.json").write_text(json.dumps(diag, indent=2) + "\n")
    return {"summary": diag, "infl_df": infl_df}


def run_validation_mspr(panel: pd.DataFrame) -> pd.DataFrame:
    """Chronological MSPR vs. MSE validation across complete FOMC meeting cycles (Rubric V.b.ii, Ch. 9.5)."""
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
        resid_te = test["tech_relative_return_pp"] - fit.predict(X_te)
        mspr = float(np.mean(resid_te ** 2))
        mse_tr = float(fit.mse_resid)
        sst_te = float(np.sum((test["tech_relative_return_pp"] - train["tech_relative_return_pp"].mean()) ** 2))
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
            "OOS_R2": 1.0 - float(np.sum(resid_te ** 2)) / sst_te,
            "Train_Y_Var": float(train["tech_relative_return_pp"].var(ddof=1)),
            "Test_Y_Var": float(test["tech_relative_return_pp"].var(ddof=1)),
        })
    val_df = pd.DataFrame(rows)
    val_df.to_csv(TABLES / "08_tech_validation_mspr_vs_mse.csv", index=False)
    return val_df


def make_figures(panel: pd.DataFrame, px: pd.DataFrame, fit4, infl_df: pd.DataFrame):
    """Generate four labeled figures for the report and appendix (including Normal Q-Q plot)."""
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

    # Figure 1: Cumulative adjusted-price performance (XLK, SPY, IWM)
    px_dt = px.copy()
    px_dt.index = pd.to_datetime(px_dt.index)
    fig, ax = plt.subplots(figsize=(8.8, 3.8))
    for ticker, color, ls, lw in [
        ("XLK", "#1f4e79", "-", 1.9),
        ("SPY", "#c66b38", "-", 1.6),
        ("IWM", "#267481", "--", 1.5),
    ]:
        norm = 100.0 * px_dt[ticker] / px_dt[ticker].iloc[0]
        ax.plot(px_dt.index, norm, label=f"{ticker} ({norm.iloc[-1] - 100:+.1f}%)", color=color, linestyle=ls, lw=lw)
    ax.set(
        title="Cumulative Adjusted-Price Performance: Tech (XLK) vs. SPY and IWM",
        ylabel="Adjusted Price Index (Dec 1, 2021 = 100)",
        xlabel="Date",
    )
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.grid(axis="y")
    ax.legend(frameon=False, ncol=3, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIGURES / "01_tech_cumulative_performance.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # Figure 2: Scatter of Kalshi Repricing vs XLK - SPY return, split by CPI vs Non-CPI
    fig, ax = plt.subplots(figsize=(8.8, 4.3))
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

    # Figure 3: Correlation heatmap
    corr_cols = ["tech_relative_return_pp", "kalshi_easing_bps", "market_excess_pct", "yield2_change_bps", "vix_change_points"]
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
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color="white" if abs(val) > 0.55 else "#111111", fontsize=9.5, fontweight="bold")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("Pearson Correlation")
    ax.set_title("Correlation Structure: Tech Relative Returns, Kalshi & Controls")
    fig.tight_layout()
    fig.savefig(FIGURES / "03_tech_correlation_heatmap.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # Figure 4: 2x2 Diagnostic Panel for Model 4 (Residuals vs Fitted, Normal Q-Q, Scale-Location, Cook's D vs Leverage)
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.2))
    fitted = fit4.fittedvalues.to_numpy()
    resid = fit4.resid.to_numpy()
    stud = infl_df["studentized_resid"].to_numpy()
    h = infl_df["leverage_hii"].to_numpy()
    cd = infl_df["cooks_d"].to_numpy()

    ax = axes[0, 0]
    ax.scatter(fitted, resid, s=12, alpha=0.45, color="#1f4e79", edgecolors="none")
    ax.axhline(0, color="#c66b38", ls="--", lw=1.2)
    ax.set(title="(a) Residuals vs. Fitted Values", xlabel="Fitted Values (pp)", ylabel="Residuals (pp)")
    ax.grid(True, alpha=0.2)

    ax = axes[0, 1]
    (osm, osr), (slope, intercept, _) = stats.probplot(stud, dist="norm")
    ax.scatter(osm, osr, s=12, alpha=0.5, color="#1f4e79", edgecolors="none")
    ax.plot(osm, intercept + slope * osm, color="#c66b38", lw=1.4)
    ax.set(title="(b) Normal Q-Q Plot (Studentized Residuals)", xlabel="Theoretical Quantiles", ylabel="Externally Studentized Residuals")
    ax.grid(True, alpha=0.2)

    ax = axes[1, 0]
    ax.scatter(fitted, np.sqrt(np.abs(stud)), s=12, alpha=0.45, color="#1f4e79", edgecolors="none")
    ax.set(title="(c) Scale-Location Plot", xlabel="Fitted Values (pp)", ylabel=r"$\sqrt{|\mathrm{Studentized\ Residual}|}$")
    ax.grid(True, alpha=0.2)

    ax = axes[1, 1]
    ax.scatter(h, cd, s=14, alpha=0.5, color="#1f4e79", edgecolors="none")
    ax.axhline(4.0 / len(panel), color="#c66b38", ls="--", lw=1.1, label=f"Cook's D = 4/n ({4.0/len(panel):.4f})")
    ax.axvline(2.0 * 7 / len(panel), color="#267481", ls=":", lw=1.1, label=f"Leverage = 2p/n ({2.0*7/len(panel):.4f})")
    for _, r in infl_df.sort_values("cooks_d", ascending=False).head(5).iterrows():
        ax.annotate(r["date"], (r["leverage_hii"], r["cooks_d"]), fontsize=7.5, xytext=(4, 2), textcoords="offset points")
    ax.set(title="(d) Cook's Distance vs. Leverage", xlabel="Leverage ($h_{ii}$)", ylabel="Cook's Distance ($D_i$)")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.grid(True, alpha=0.2)

    fig.suptitle("Model 4 Regression Diagnostics — Tech Sector (XLK − SPY)", fontsize=13.5, fontweight="bold", y=0.99)
    fig.tight_layout()
    fig.savefig(FIGURES / "04_tech_model4_diagnostics.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)

    panel, px = build_tech_panel()
    desc_tests = compute_descriptive_stats(panel)
    ols_res = fit_nested_ols(panel)
    diag_res = run_diagnostics(panel, ols_res["fits"][4])
    val_df = run_validation_mspr(panel)
    make_figures(panel, px, ols_res["fits"][4], diag_res["infl_df"])

    summary = {
        "sample_n": len(panel),
        "date_range": [panel["date"].min(), panel["date"].max()],
        "fomc_clusters": int(panel["event"].nunique()),
        "cpi_days": int(panel["cpi_day"].sum()),
        "non_cpi_days": int((panel["cpi_day"] == 0).sum()),
        "timestamp_aligned": False,
        "cumulative_returns_pct": {t: float(100.0 * (px[t].iloc[-1] / px[t].iloc[0] - 1.0)) for t in ("XLK", "SPY", "IWM")},
        "descriptive_tests": desc_tests,
        "model4_cpi_slope_linear_combo": ols_res["cpi_slope"],
        "diagnostics": diag_res["summary"],
        "validation_model4": val_df[val_df["Model"] == "Model 4 (+ Interaction)"].iloc[0].to_dict(),
    }
    (TABLES / "00_master_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("Streamlined STAT GU4205/GR5205 tech analysis complete.")


if __name__ == "__main__":
    main()
