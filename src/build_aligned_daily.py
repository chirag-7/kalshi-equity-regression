"""Daily panel with Kalshi read at the equity close, data/processed/daily_synchronized.csv.

Returns and controls are the ones in the preliminary daily panel (and, for XLK, Chirag's tech panel).
Only the Kalshi revision changes: it runs from the previous equity close to this close (16:00 New
York time, 13:00 on early-close days), for the same next meeting, built with the same bid-ask
method as the hourly panel. Coverage starts in December 2024, where the Kalshi candles start.

Quote flags, fixed before any regression was run on this panel. Both apply at both endpoints, to
strikes priced 5-95 cents (with none, the outcome is near certain and the flag passes):
  quote_quality_passed  widest raw spread <= 10 cents (the source paper's wide-quote limit)
  quote_strict_passed   widest raw spread <= 5 cents and oldest quote <= 60 minutes
"""
from pathlib import Path

import pandas as pd

import build_hourly_panel as bh

ROOT = Path(__file__).resolve().parents[1]
EARLY_CLOSE = {"2024-12-24", "2025-07-03", "2025-11-28", "2025-12-24", "2026-11-27", "2026-12-24"}
FIRST_DATE = "2024-12-23"  # first day of the hourly panel


def close_ts(date):
    hour = 13 if date in EARLY_CLOSE else 16
    return pd.Timestamp(f"{date} {hour}:00", tz=bh.NY).timestamp()


def build():
    daily = pd.read_csv(ROOT / "data/processed/daily_eda_candidate.csv")
    tech = pd.read_csv(ROOT / "chirag/data/processed/tech_daily_panel.csv",
                       usecols=["date", "xlk_return_pct", "tech_relative_return_pp"])
    panel = daily[daily.date >= FIRST_DATE].merge(tech, on="date", validate="one_to_one")
    panel = panel.rename(columns={"kalshi_easing_bps": "kalshi_easing_utc_bps"}).drop(
        columns=["kalshi_mean_rate_pct", "volume_today", "volume_previous"])
    events = bh.kalshi_events()

    rows = []
    for r in panel.itertuples():
        ends = [bh.rate_at(events[r.event], close_ts(d)) for d in (r.previous_equity_date, r.date)]
        spreads = [e[2] for e in ends if pd.notna(e[2])]
        ages = [e[3] for e in ends if pd.notna(e[3])]
        rows.append(dict(kalshi_rate_start=ends[0][0], kalshi_rate_end=ends[1][0],
                         kalshi_strikes=min(e[1] for e in ends),
                         kalshi_max_spread_cents=max(spreads, default=float("nan")),
                         kalshi_quote_age_minutes=max(ages, default=float("nan"))))
    panel = pd.concat([panel.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    panel["kalshi_easing_bps"] = 100 * (panel.kalshi_rate_start - panel.kalshi_rate_end)
    panel["kalshi_cpi_interaction"] = panel.kalshi_easing_bps * panel.cpi_day
    spread, age = panel.kalshi_max_spread_cents, panel.kalshi_quote_age_minutes
    panel["timestamp_aligned"] = True
    panel["quote_quality_passed"] = panel.kalshi_easing_bps.notna() & ~(spread > 10)
    panel["quote_strict_passed"] = panel.quote_quality_passed & ~(spread > 5) & ~(age > 60)
    return panel


def main():
    panel = build()
    kept = panel[panel.quote_quality_passed]
    path = ROOT / "data/processed/daily_synchronized.csv"
    kept.to_csv(path, index=False)
    print(f"candidates {len(panel)}, kept {len(kept)}, strict {int(kept.quote_strict_passed.sum())}, "
          f"CPI days {int(kept.cpi_day.sum())}, {kept.date.min()} to {kept.date.max()}, "
          f"meetings {kept.event.nunique()} -> {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
