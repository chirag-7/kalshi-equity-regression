"""Four pre-specified regressions, enabled only for a synchronized panel.

OLS estimates with classical, HC3, meeting-clustered and Newey-West p-values.
Build the input first with src/build_aligned_daily.py.
"""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
import statsmodels.api as sm

import regression_analysis as ra
from robustness import key_terms

ROOT = Path(__file__).resolve().parents[1]
BASE = ["market_excess_pct", "yield2_change_bps", "vix_change_points"]
SPECS = [BASE, BASE+["kalshi_easing_bps"], BASE+["kalshi_easing_bps", "cpi_day"],
         BASE+["kalshi_easing_bps", "cpi_day", "kalshi_cpi_interaction"]]


def validate(panel):
    flags = ["timestamp_aligned", "quote_quality_passed"]
    for flag in flags:
        if flag not in panel or not panel[flag].astype(str).str.lower().isin(["true", "1"]).all():
            raise ValueError(f"Cannot estimate: every observation must pass {flag}. See docs/methodology.md.")
    required = BASE+["date", "event", "relative_return_pp", "kalshi_easing_bps", "cpi_day"]
    if any(k not in panel for k in required):
        raise ValueError("Missing required model variables")
    if panel.date.duplicated().any():
        raise ValueError("Daily panel has duplicate dates")
    if panel[required].isna().any().any():
        raise ValueError("Use one complete common sample for all four models")
    if not panel.cpi_day.isin([0,1]).all():
        raise ValueError("cpi_day must equal zero or one")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=ROOT/"data/processed/daily_synchronized.csv")
    args = parser.parse_args()
    panel = pd.read_csv(args.input).sort_values("date").reset_index(drop=True)
    validate(panel)
    panel["kalshi_cpi_interaction"] = panel.kalshi_easing_bps * panel.cpi_day
    out = ROOT/"reports/model_results"
    out.mkdir(exist_ok=True)
    fits, coefs, selection = ra.fit_models(panel, "relative_return_pp", ra.model_specs(BASE))
    coefs.to_csv(out/"coefficients_classical.csv", index=False, float_format="%.6g")
    selection.to_csv(out/"model_selection.csv", float_format="%.6g")
    tests = pd.DataFrame(key_terms(panel, "relative_return_pp", BASE, "cpi_day"))
    tests.to_csv(out/"key_tests.csv", index=False, float_format="%.6g")
    # Descriptive robustness only. Huber's default SE is not a correction for time dependence.
    robust = sm.RLM(panel.relative_return_pp,sm.add_constant(panel[SPECS[3]],has_constant="add"),M=sm.robust.norms.HuberT()).fit()
    robust.params.to_csv(out/"huber_sensitivity_coefficients.csv", header=["coefficient"])
    print(tests.to_string(index=False))


if __name__ == "__main__":
    main()
