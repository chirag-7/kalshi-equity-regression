"""Robust standard errors, residual autocorrelation and sensitivity checks for Models 1-4.

Writes reports/tables/robust_inference.csv, autocorrelation.csv and sensitivity.csv.
p-values: classical OLS; HC3 (unequal variances); clustered by FOMC meeting cycle (t with G-1 df);
Newey-West HAC with floor(4 (n/100)^(2/9)) lags.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.diagnostic import acorr_breusch_godfrey
from statsmodels.stats.stattools import durbin_watson

import regression_analysis as ra

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/tables"
DAILY_CONTROLS = ["market_excess_pct", "yield2_change_bps", "vix_change_points"]
HOURLY_CONTROLS = ["market_return_pct", "yield2_change_bps", "vixy_return_pct", "opening_interval"]
OUTCOMES = {"IWM-SPY": "relative_return_pp", "XLK-SPY": "tech_relative_return_pp"}
C, I = "kalshi_easing_bps", "kalshi_cpi_interaction"


def hac_lags(n):
    return int(np.floor(4 * (n / 100) ** (2 / 9)))


def p_values(panel, y, cols, restriction):
    """Estimate of one term (or the sum eta + lambda) with its p-value under each error type."""
    model = sm.OLS(panel[y], sm.add_constant(panel[cols], has_constant="add"))
    kinds = {"classical": {},
             "HC3": dict(cov_type="HC3", use_t=True),
             "cluster": dict(cov_type="cluster", cov_kwds={"groups": pd.factorize(panel.event)[0]}, use_t=True),
             "HAC": dict(cov_type="HAC", cov_kwds={"maxlags": hac_lags(len(panel))}, use_t=True)}
    out = {}
    for name, kw in kinds.items():
        test = model.fit(**kw).t_test(f"{restriction} = 0")
        out["estimate"] = float(np.squeeze(test.effect))
        out[f"p_{name}"] = float(np.squeeze(test.pvalue))
    return out


def key_terms(panel, y, controls, cpi):
    """The four hypotheses: eta (Model 2), delta (Model 3), lambda and eta + lambda (Model 4)."""
    specs = list(ra.model_specs(controls, cpi=cpi).values())
    for label, cols, restriction in [("eta (M2)", specs[1], C), ("delta (M3)", specs[2], cpi),
                                     ("lambda (M4)", specs[3], I), ("eta+lambda (M4)", specs[3], f"{C} + {I}")]:
        yield {"term": label, "n": len(panel), **p_values(panel, y, cols, restriction)}


def load():
    daily = pd.read_csv(ROOT / "data/processed/daily_eda_candidate.csv")
    tech = pd.read_csv(ROOT / "chirag/data/processed/tech_daily_panel.csv", usecols=["date", OUTCOMES["XLK-SPY"]])
    daily = daily.merge(tech, on="date", validate="one_to_one")
    daily[I] = daily[C] * daily.cpi_day
    aligned = pd.read_csv(ROOT / "data/processed/daily_synchronized.csv")
    hourly = pd.read_csv(ROOT / "data/processed/hourly_panel.csv")
    # Same dates as the aligned panel, with the UTC-midnight Kalshi revision: isolates the timing effect.
    same = daily[daily.date.isin(aligned.date)].reset_index(drop=True)

    # Extra controls for the sensitivity checks: factors, and the change in the 10y-2y slope.
    market = pd.read_parquet(ROOT / "data/parquet/market_daily.parquet")
    market["date"] = pd.to_datetime(market.date).dt.strftime("%Y-%m-%d")
    market = market.set_index("date")
    slope = 100 * (market.DGS10 - market.DGS2)
    for panel in (daily, aligned):
        for f in ["SMB", "HML", "RMW", "CMA"]:
            panel[f] = market[f].reindex(panel.date).to_numpy()
        panel["slope_change_bps"] = slope.reindex(panel.date).to_numpy() - slope.reindex(panel.previous_equity_date).to_numpy()
        assert panel[["SMB", "HML", "RMW", "CMA", "slope_change_bps"]].notna().all().all()
    return daily, same, aligned, hourly


def main():
    daily, same, aligned, hourly = load()
    samples = [("daily, UTC Kalshi", daily, DAILY_CONTROLS, "cpi_day"),
               ("daily, UTC Kalshi, aligned dates", same, DAILY_CONTROLS, "cpi_day"),
               ("daily, aligned", aligned, DAILY_CONTROLS, "cpi_day"),
               ("hourly, all", hourly, HOURLY_CONTROLS, "cpi_release_interval")]

    rows, auto = [], []
    for sample, panel, controls, cpi in samples:
        for outcome, y in OUTCOMES.items():
            rows += [{"sample": sample, "outcome": outcome, **r} for r in key_terms(panel, y, controls, cpi)]
            fit = ra.ols(panel, y, list(ra.model_specs(controls, cpi=cpi).values())[3])
            lags = 7 if sample.startswith("hourly") else 5
            auto.append({"sample": sample, "outcome": outcome, "n": len(panel),
                         "durbin_watson": durbin_watson(fit.resid), "bg_lags": lags,
                         "bg_p": acorr_breusch_godfrey(fit, nlags=lags, result_object=False)[1]})
    for flag, name in [(0, "hourly, trading hours"), (1, "hourly, opening intervals")]:
        sub = hourly[hourly.opening_interval == flag]
        for outcome, y in OUTCOMES.items():
            rows.append({"sample": name, "outcome": outcome, "term": "eta (M2)", "n": len(sub),
                         **p_values(sub, y, HOURLY_CONTROLS[:3] + [C], C)})

    sens = []
    extras = {"baseline": [], "+SMB": ["SMB"], "+HML": ["HML"], "+RMW": ["RMW"], "+CMA": ["CMA"],
              "+all four factors": ["SMB", "HML", "RMW", "CMA"], "+10y-2y slope change": ["slope_change_bps"]}
    for sample, panel in [("daily, UTC Kalshi", daily), ("daily, aligned", aligned)]:
        for outcome, y in OUTCOMES.items():
            for check, extra in extras.items():
                sens += [{"sample": sample, "outcome": outcome, "check": check, **r}
                         for r in key_terms(panel, y, DAILY_CONTROLS + extra, "cpi_day")]
    strict_hourly = hourly[~(hourly.kalshi_max_spread_cents > 5) & ~(hourly.kalshi_quote_age_minutes > 60)]
    for sample, panel, controls, cpi in [
            ("daily, aligned", aligned[aligned.quote_strict_passed], DAILY_CONTROLS, "cpi_day"),
            ("hourly, all", strict_hourly, HOURLY_CONTROLS, "cpi_release_interval")]:
        for outcome, y in OUTCOMES.items():
            sens += [{"sample": sample, "outcome": outcome, "check": "strict quote filter", **r}
                     for r in key_terms(panel, y, controls, cpi)]

    OUT.mkdir(parents=True, exist_ok=True)
    for name, table in [("robust_inference", rows), ("autocorrelation", auto), ("sensitivity", sens)]:
        pd.DataFrame(table).to_csv(OUT / f"{name}.csv", index=False, float_format="%.6g")


if __name__ == "__main__":
    main()
