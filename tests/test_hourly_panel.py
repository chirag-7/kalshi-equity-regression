"""Checks on the hourly regression panel built by src/build_hourly_panel.py."""
import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import build_hourly_panel as bh  # noqa: E402


class HourlyPanel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panel = pd.read_csv(ROOT / "data/processed/hourly_panel.csv")
        cls.start = pd.to_datetime(cls.panel.interval_start_et, utc=True).dt.tz_convert(bh.NY)
        cls.end = pd.to_datetime(cls.panel.interval_end_et, utc=True).dt.tz_convert(bh.NY)
        cls.calendar = json.loads((ROOT / "config/event_calendar.json").read_text())

    def test_intervals_end_at_bar_closes(self):
        self.assertTrue(self.panel.timestamp_aligned.all())
        self.assertTrue(set(self.end.dt.strftime("%H:%M")) <= {"10:30", "11:30", "12:30", "13:30", "14:30", "15:30", "16:00"})
        opening = self.panel.opening_interval == 1
        self.assertTrue((self.end[opening].dt.strftime("%H:%M") == "10:30").all())
        # An opening interval starts at the previous trading day's close (13:00 bars are missing on early-close days).
        self.assertTrue(self.start[opening].dt.strftime("%H:%M").isin(["16:00", "12:30"]).all())
        self.assertTrue((self.end[~opening] - self.start[~opening] <= pd.Timedelta(hours=1)).all())

    def test_same_next_meeting_and_no_decision_days(self):
        fomc = sorted(self.calendar["fomc_decision_dates"])
        self.assertFalse(self.panel.date.isin(fomc).any())
        nxt = [min(d for d in fomc if d > day) for day in self.panel.date]
        self.assertEqual(nxt, list(self.panel.meeting_date))
        self.assertTrue(np.allclose(self.panel.kalshi_easing_bps, 100 * (self.panel.kalshi_rate_start - self.panel.kalshi_rate_end)))

    def test_cpi_release_intervals(self):
        cpi = set(self.calendar["cpi_release_dates"])
        days = self.panel.loc[self.panel.cpi_release_interval == 1, "date"]
        self.assertFalse(days.duplicated().any())
        self.assertEqual(set(days), cpi & set(self.panel.date))
        self.assertTrue((self.panel.opening_interval[self.panel.cpi_release_interval == 1] == 1).all())

    def test_returns(self):
        p = self.panel
        self.assertTrue(np.allclose(p.relative_return_pp, p.iwm_return_pct - p.spy_return_pct))
        self.assertTrue(np.allclose(p.yield2_change_bps, -100 * p.shy_return_pct / bh.SHY_DURATION))
        # Over a full day the interval returns compound to the daily adjusted return, dividends included.
        # They differ slightly because the last trade before 16:00 is not the closing auction price.
        daily = pd.read_csv(ROOT / "data/processed/daily_eda_candidate.csv").set_index("date")
        full = p.groupby("date").filter(lambda g: g.opening_interval.sum() == 1 and len(g) >= 7)
        for t in ("iwm", "spy"):
            compounded = full.groupby("date")[f"{t}_return_pct"].apply(lambda r: 100 * (np.prod(1 + r / 100) - 1))
            both = daily[f"{t}_return_pct"].to_frame().join(compounded.rename("hourly"), how="inner")
            self.assertGreater(len(both), 300)
            self.assertGreater((np.abs(both[f"{t}_return_pct"] - both.hourly) < 0.05).mean(), 0.95)

    def test_dividends_match_daily_prices(self):
        div = bh.dividends()
        daily = pd.read_parquet(ROOT / "data/parquet/etf_daily.parquet")
        daily = daily[(daily.dividend > 0) & daily.ticker.isin(["IWM", "SPY"])]
        daily = daily[daily.date >= div.ex_date.min().tz_localize(None)]
        merged = daily.merge(div.assign(date=div.ex_date.dt.tz_localize(None)), on=["ticker", "date"])
        self.assertEqual(len(merged), len(daily))
        self.assertTrue(np.allclose(merged.dividend, merged.amount, atol=1e-4))

    def test_kalshi_method_reproduces_source_archive(self):
        check = bh.archive_check(bh.kalshi_events())
        gap = 100 * (check.trade_rate - check.archive_mean).abs()
        self.assertGreater(len(check), 500)
        # Most event-days match exactly. The rest differ when one order filled at several prices in
        # the same instant and the candle and the archive take different fills as the last trade.
        self.assertGreater((gap < 0.01).mean(), 0.8)
        self.assertLess(gap.quantile(0.95), 1.0)


if __name__ == "__main__":
    unittest.main()
