"""OLS analysis shared by the three regression notebooks (STAT GU4205/GR5205, Kutner Ch. 1-11).

Ported from chirag/code/tech_analysis.py so the tech, small-cap and hourly notebooks run exactly the
same steps; only the outcome and the column names change. Each function returns tables for the
notebook to display instead of writing files.

1. Descriptive statistics, CPI vs. non-CPI comparison and Pearson correlation t-tests.
2. Models 1-4 by OLS, General Linear F-tests (extra sums of squares), the eta + lambda linear
   combination test and model selection (adjusted R^2, Kutner AIC_p, Mallows' C_p).
3. Diagnostics: Breusch-Pagan, Shapiro-Wilk, VIF, leverage, studentized residuals, Cook's D,
   DFFITS, DFBETAS, and a refit without the high-Cook's-D observations.
4. Chronological MSPR vs. MSE validation over complete FOMC meeting cycles.
"""
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor

MODEL_NAMES = ["Model 1 (Controls)", "Model 2 (+ Kalshi)", "Model 3 (+ CPI)", "Model 4 (+ Interaction)"]


def model_specs(controls, kalshi="kalshi_easing_bps", cpi="cpi_day", interaction="kalshi_cpi_interaction"):
    """The four nested models: controls, then C, then D, then C x D."""
    terms = [list(controls), [kalshi], [cpi], [interaction]]
    return {name: sum(terms[: i + 1], []) for i, name in enumerate(MODEL_NAMES)}


def ols(panel, y, cols):
    X = sm.add_constant(panel[cols], has_constant="add")
    assert np.linalg.matrix_rank(X) == X.shape[1], f"{cols} rank-deficient"
    return sm.OLS(panel[y], X).fit()


# 1. Descriptive statistics ------------------------------------------------------------------

def describe(panel, columns):
    """Summary statistics, one row per variable. `columns` maps column name to label."""
    rows = []
    for col, label in columns.items():
        s = panel[col]
        rows.append({"Variable": label, "N": int(s.count()), "Mean": s.mean(), "SD": s.std(ddof=1),
                     "Median": s.median(), "Minimum": s.min(), "P05": s.quantile(0.05),
                     "P25": s.quantile(0.25), "P75": s.quantile(0.75), "P95": s.quantile(0.95),
                     "Maximum": s.max(), "Skewness": s.skew(), "Excess_Kurtosis": s.kurt()})
    return pd.DataFrame(rows).set_index("Variable")


def cpi_comparison(panel, y, cpi="cpi_day", kalshi="kalshi_easing_bps", labels=("Non-CPI", "CPI")):
    """Kalshi revision size and outcome mean/SD by CPI status, with Welch and Levene tests."""
    rows = []
    for flag, name in zip((0, 1), labels):
        sub = panel[panel[cpi] == flag]
        rows.append({"Group": name, "N": len(sub),
                     "Mean_Abs_C_bps": sub[kalshi].abs().mean(), "Median_Abs_C_bps": sub[kalshi].abs().median(),
                     "P95_Abs_C_bps": sub[kalshi].abs().quantile(0.95),
                     "Mean_Y_pp": sub[y].mean(), "SD_Y_pp": sub[y].std(ddof=1)})
    y0, y1 = panel.loc[panel[cpi] == 0, y], panel.loc[panel[cpi] == 1, y]
    welch = stats.ttest_ind(y1, y0, equal_var=False)
    levene = stats.levene(y1, y0)
    tests = {"welch_t": welch.statistic, "welch_p": welch.pvalue, "levene_W": levene.statistic, "levene_p": levene.pvalue}
    return pd.DataFrame(rows).set_index("Group"), tests


def correlation_tests(panel, y, cols):
    """Pearson r with the outcome and its t-test, t = r sqrt(n-2) / sqrt(1-r^2)."""
    n = len(panel)
    rows = []
    for col in cols:
        r = panel[y].corr(panel[col])
        t = r * np.sqrt(n - 2) / np.sqrt(1 - r ** 2)
        rows.append({"Variable": col, "Pearson_r": r, "t_stat": t, "p_value": 2 * stats.t.sf(abs(t), df=n - 2)})
    return panel[[y] + list(cols)].corr(), pd.DataFrame(rows).set_index("Variable")


# 2. Nested OLS models -------------------------------------------------------------------------

def fit_models(panel, y, specs):
    """Fit Models 1-4; return the fits, a coefficient table and a model-selection table."""
    n = len(panel)
    fits = {i: ols(panel, y, cols) for i, cols in enumerate(specs.values(), 1)}
    mse_full = fits[len(fits)].mse_resid
    coef_rows, sel_rows = [], []
    for (i, fit), name in zip(fits.items(), specs):
        p, sse = len(fit.params), float(fit.ssr)
        sel_rows.append({"Model": name, "p_params": p, "df_resid": int(fit.df_resid), "SSE": sse,
                         "MSE": float(fit.mse_resid), "R2": fit.rsquared, "Adj_R2": fit.rsquared_adj,
                         # Kutner: AIC_p = n ln SSE_p - n ln n + 2p ; C_p = SSE_p / MSE(full) - (n - 2p)
                         "AIC_p_Kutner": n * np.log(sse) - n * np.log(n) + 2 * p,
                         "Mallows_Cp": sse / mse_full - (n - 2 * p),
                         "Overall_F": fit.fvalue, "Overall_F_pval": fit.f_pvalue})
        ci = fit.conf_int()
        for term in fit.params.index:
            coef_rows.append({"Model": name, "Term": term, "Estimate": fit.params[term], "SE": fit.bse[term],
                              "t_stat": fit.tvalues[term], "p_value": fit.pvalues[term],
                              "CI95_Low": ci.loc[term, 0], "CI95_High": ci.loc[term, 1]})
    return fits, pd.DataFrame(coef_rows), pd.DataFrame(sel_rows).set_index("Model")


def coefficient_table(coefs, model):
    return coefs[coefs.Model == model].drop(columns="Model").set_index("Term")


def nested_f_tests(fits):
    """General Linear F-tests from the extra sums of squares between nested models."""
    rows = []
    for label, r, f in [("M1 -> M2 (Add C: eta = 0)", 1, 2), ("M2 -> M3 (Add D: delta = 0)", 2, 3),
                        ("M3 -> M4 (Add C*D: lambda = 0)", 3, 4), ("M1 -> M4 (Joint: eta = delta = lambda = 0)", 1, 4)]:
        fr, ff = fits[r], fits[f]
        df_num = int(fr.df_resid - ff.df_resid)
        extra = float(fr.ssr - ff.ssr)
        F = (extra / df_num) / ff.mse_resid
        rows.append({"Comparison": label, "Extra_SSR": extra, "df_num": df_num, "df_den": int(ff.df_resid),
                     "General_Linear_F": F, "p_value": stats.f.sf(F, df_num, ff.df_resid),
                     "Delta_Adj_R2": ff.rsquared_adj - fr.rsquared_adj})
    return pd.DataFrame(rows).set_index("Comparison")


def linear_combination(fit, kalshi="kalshi_easing_bps", interaction="kalshi_cpi_interaction"):
    """psi = eta + lambda, the total Kalshi slope when D = 1."""
    lc = fit.t_test(f"{kalshi} + {interaction} = 0")
    ci = lc.conf_int()
    return {"psi_hat_eta_plus_lambda": float(lc.effect.item()), "se": float(lc.sd.item()),
            "t_stat": float(lc.tvalue.item()), "df": int(fit.df_resid), "p_value": float(lc.pvalue.item()),
            "ci95_low": float(ci[0, 0]), "ci95_high": float(ci[0, 1])}


# 3. Diagnostics ---------------------------------------------------------------------------------

def vif_table(panel, specs):
    """VIF of each predictor in Model 4, and in Model 2 where the predictor appears there."""
    X4 = sm.add_constant(panel[specs[MODEL_NAMES[3]]], has_constant="add")
    X2 = sm.add_constant(panel[specs[MODEL_NAMES[1]]], has_constant="add")
    rows = []
    for i, col in enumerate(X4.columns):
        if col == "const":
            continue
        vif2 = variance_inflation_factor(X2.values, list(X2.columns).index(col)) if col in X2.columns else np.nan
        rows.append({"Predictor": col, "VIF_Model2": vif2, "VIF_Model4": variance_inflation_factor(X4.values, i)})
    return pd.DataFrame(rows).set_index("Predictor")


def diagnostics(panel, y, specs, fit4, id_cols, kalshi="kalshi_easing_bps", cpi="cpi_day",
                interaction="kalshi_cpi_interaction", keep_cpi=False):
    """Tests, influence measures and a Model 4 refit without high-Cook's-D observations (D_i > 4/n).

    keep_cpi=True keeps every D = 1 observation in the refit. With few of them, each one exceeds
    4/n, and dropping them all would leave nothing to estimate delta and lambda from.
    """
    cols = specs[MODEL_NAMES[3]]
    X4 = sm.add_constant(panel[cols], has_constant="add")
    n, p = X4.shape
    resid = fit4.resid
    bp_lm, bp_p, bp_f, bp_fp = het_breuschpagan(resid, X4)
    sw = stats.shapiro(resid)
    infl = fit4.get_influence()
    h, cooks, dffits = infl.hat_matrix_diag, infl.cooks_distance[0], infl.dffits[0]
    dfbetas = infl.dfbetas
    influence = panel[id_cols].copy()
    influence = influence.assign(
        Y=panel[y], C=panel[kalshi], fitted=fit4.fittedvalues, resid=resid,
        studentized_resid=infl.resid_studentized_external, leverage_hii=h, cooks_d=cooks, dffits=dffits,
        dfbeta_kalshi=dfbetas[:, list(X4.columns).index(kalshi)],
        dfbeta_interaction=dfbetas[:, list(X4.columns).index(interaction)])
    high = cooks > 4.0 / n
    keep = ~high | ((panel[cpi] == 1).to_numpy() if keep_cpi else False)
    sub = panel.loc[keep]
    refit = ols(sub, y, cols)
    lc_sub = linear_combination(refit, kalshi, interaction)
    summary = {
        "n": n, "p": p,
        "breusch_pagan_LM": bp_lm, "breusch_pagan_p": bp_p, "breusch_pagan_F": bp_f, "breusch_pagan_F_p": bp_fp,
        "shapiro_wilk_W": sw.statistic, "shapiro_wilk_p": sw.pvalue,
        "resid_skewness": pd.Series(resid).skew(), "resid_excess_kurtosis": pd.Series(resid).kurt(),
        "cooks_d_threshold_4_over_n": 4.0 / n, "n_high_cooks_d": int(high.sum()),
        "n_high_cooks_d_with_D_1": int((high & (panel[cpi] == 1).to_numpy()).sum()),
        "max_cooks_d": float(cooks.max()), "max_cooks_d_at": str(panel[id_cols[0]].iloc[int(np.argmax(cooks))]),
        "leverage_threshold_2p_over_n": 2.0 * p / n, "n_high_leverage": int((h > 2.0 * p / n).sum()),
        "max_leverage": float(h.max()),
        "dffits_threshold": 2.0 * np.sqrt(p / n), "n_high_dffits": int((np.abs(dffits) > 2.0 * np.sqrt(p / n)).sum()),
        "dfbetas_threshold": 2.0 / np.sqrt(n),
        "refit_excl_high_cooks_n": int(len(sub)),
        "refit_eta": refit.params[kalshi], "refit_eta_p": refit.pvalues[kalshi],
        "refit_delta": refit.params[cpi], "refit_delta_p": refit.pvalues[cpi],
        "refit_lambda": refit.params[interaction], "refit_lambda_p": refit.pvalues[interaction],
        "refit_eta_plus_lambda": lc_sub["psi_hat_eta_plus_lambda"], "refit_eta_plus_lambda_p": lc_sub["p_value"],
    }
    return pd.Series(summary, dtype=object), influence


def wls_by_group(panel, y, cols, group, fit):
    """Weighted least squares with one error variance per group (Kutner 11.1).

    Each group's variance is estimated from the OLS residuals; weights are 1 / variance.
    """
    var = fit.resid.groupby(panel[group]).var(ddof=1)
    w = 1.0 / panel[group].map(var)
    X = sm.add_constant(panel[cols], has_constant="add")
    return sm.WLS(panel[y], X, weights=w).fit(), var


# 4. Validation ----------------------------------------------------------------------------------

def validation(panel, y, specs, train_share=0.8, event="event", meeting="meeting_date", date="date"):
    """Train on the earliest complete FOMC cycles, test on the rest; compare MSPR with training MSE."""
    meetings = panel.groupby(event, as_index=False)[meeting].first().sort_values(meeting).reset_index(drop=True)
    n_train = int(round(train_share * len(meetings)))
    train_events = set(meetings[event].iloc[:n_train])
    train, test = panel[panel[event].isin(train_events)], panel[~panel[event].isin(train_events)]
    rows = []
    for name, cols in specs.items():
        fit = ols(train, y, cols)
        resid = test[y] - fit.predict(sm.add_constant(test[cols], has_constant="add"))
        mspr = float(np.mean(resid ** 2))
        rows.append({"Model": name, "Train_Cycles": n_train, "Test_Cycles": len(meetings) - n_train,
                     "Train_N": len(train), "Test_N": len(test),
                     "Train_Period": f"{train[date].min()} to {train[date].max()}",
                     "Test_Period": f"{test[date].min()} to {test[date].max()}",
                     "Train_MSE": fit.mse_resid, "Test_MSPR": mspr, "MSPR_to_MSE_Ratio": mspr / fit.mse_resid,
                     "Test_RMSE_pp": np.sqrt(mspr),
                     "OOS_R2": 1 - np.sum(resid ** 2) / np.sum((test[y] - train[y].mean()) ** 2),
                     "Train_Y_Var": train[y].var(ddof=1), "Test_Y_Var": test[y].var(ddof=1)})
    return pd.DataFrame(rows).set_index("Model")


# Figures ----------------------------------------------------------------------------------------

STYLE = {"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
         "axes.titleweight": "bold", "axes.titlesize": 12, "grid.alpha": 0.25}
COLORS = ["#1f4e79", "#c66b38", "#267481"]
# Set once rather than in plt.rc_context, whose exit also resets the notebook's inline backend.
plt.rcParams.update(STYLE)


def plot_cumulative(prices, title):
    """Adjusted price indices, first date = 100. `prices` has one column per ticker."""
    fig, ax = plt.subplots(figsize=(8.8, 3.8))
    for (ticker, s), color in zip(prices.items(), COLORS):
        norm = 100 * s / s.iloc[0]
        ax.plot(norm.index, norm, color=color, lw=1.7, label=f"{ticker} ({norm.iloc[-1] - 100:+.1f}%)")
    ax.set(title=title, ylabel=f"Adjusted price index ({prices.index[0]:%b %-d, %Y} = 100)", xlabel="Date")
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.grid(axis="y")
    ax.legend(frameon=False, ncol=3, loc="upper left")
    fig.tight_layout()
    return fig


def plot_scatter(panel, x, y, cpi, title, xlabel, ylabel, labels=("Non-CPI day", "CPI release day")):
    """Outcome against Kalshi repricing, with a separate least-squares line for each group."""
    fig, ax = plt.subplots(figsize=(8.8, 4.3))
    for flag, label, color, alpha, size in [(0, labels[0], "#4d88b5", 0.35, 16), (1, labels[1], "#d96b27", 0.85, 28)]:
        sub = panel[panel[cpi] == flag]
        ax.scatter(sub[x], sub[y], color=color, alpha=alpha, s=size, edgecolors="none", label=f"{label} (n={len(sub):,})")
        slope, intercept = np.polyfit(sub[x], sub[y], 1)
        xs = np.linspace(sub[x].min(), sub[x].max(), 100)
        ax.plot(xs, intercept + slope * xs, color=color, lw=2)
    ax.axhline(0, color="#666666", lw=0.8, ls="--")
    ax.axvline(0, color="#666666", lw=0.8, ls="--")
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    ax.text(0.01, 0.02, "Lines are separate least-squares fits within each group (descriptive, not causal).",
            transform=ax.transAxes, fontsize=8.5, color="#555555")
    ax.grid(True, alpha=0.2)
    ax.legend(frameon=True, facecolor="white", framealpha=0.9)
    fig.tight_layout()
    return fig


def plot_correlations(corr, labels, title):
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    im = ax.imshow(corr.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(labels)), labels, fontsize=9)
    ax.set_yticks(range(len(labels)), labels, fontsize=9)
    for i in range(len(labels)):
        for j in range(len(labels)):
            v = corr.iat[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=9.5, fontweight="bold",
                    color="white" if abs(v) > 0.55 else "#111111")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04).set_label("Pearson correlation")
    ax.set_title(title)
    fig.tight_layout()
    return fig


def plot_diagnostics(fit4, influence, title, label_col):
    """Residuals vs. fitted, normal Q-Q, scale-location, and Cook's distance vs. leverage."""
    n, p = int(fit4.nobs), len(fit4.params)
    fitted, resid = fit4.fittedvalues.to_numpy(), fit4.resid.to_numpy()
    stud, h, cd = (influence[c].to_numpy() for c in ("studentized_resid", "leverage_hii", "cooks_d"))
    dot = dict(s=12, alpha=0.45, color=COLORS[0], edgecolors="none")
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.2))
    ax = axes[0, 0]
    ax.scatter(fitted, resid, **dot)
    ax.axhline(0, color=COLORS[1], ls="--", lw=1.2)
    ax.set(title="(a) Residuals vs. fitted values", xlabel="Fitted values (pp)", ylabel="Residuals (pp)")
    ax = axes[0, 1]
    (osm, osr), (slope, intercept, _) = stats.probplot(stud, dist="norm")
    ax.scatter(osm, osr, **dot)
    ax.plot(osm, intercept + slope * osm, color=COLORS[1], lw=1.4)
    ax.set(title="(b) Normal Q-Q plot", xlabel="Theoretical quantiles", ylabel="Externally studentized residuals")
    ax = axes[1, 0]
    ax.scatter(fitted, np.sqrt(np.abs(stud)), **dot)
    ax.set(title="(c) Scale-location", xlabel="Fitted values (pp)", ylabel=r"$\sqrt{|\mathrm{studentized\ residual}|}$")
    ax = axes[1, 1]
    ax.scatter(h, cd, **dot)
    ax.axhline(4 / n, color=COLORS[1], ls="--", lw=1.1, label=f"Cook's D = 4/n ({4 / n:.4f})")
    ax.axvline(2 * p / n, color=COLORS[2], ls=":", lw=1.1, label=f"Leverage = 2p/n ({2 * p / n:.4f})")
    for _, r in influence.nlargest(5, "cooks_d").iterrows():
        ax.annotate(str(r[label_col])[:16], (r["leverage_hii"], r["cooks_d"]), fontsize=7.5, xytext=(4, 2), textcoords="offset points")
    ax.set(title="(d) Cook's distance vs. leverage", xlabel="Leverage ($h_{ii}$)", ylabel="Cook's distance ($D_i$)")
    ax.legend(frameon=False, fontsize=8, loc="center right")
    for ax in axes.flat:
        ax.grid(True, alpha=0.2)
    fig.suptitle(title, fontsize=13.5, fontweight="bold", y=0.99)
    fig.tight_layout()
    return fig
