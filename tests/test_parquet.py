"""Checks that the consolidated Parquet tables agree with the files they replace."""
import json
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PARQUET = ROOT / "data/parquet"


class ParquetTables(unittest.TestCase):
    def test_panel_matches_csv(self):
        csv = pd.read_csv(ROOT / "data/processed/daily_eda_candidate.csv")
        pq = pd.read_parquet(PARQUET / "daily_eda_candidate.parquet")
        self.assertEqual(list(pq.date.dt.strftime("%Y-%m-%d")), list(csv.date))
        self.assertTrue(np.allclose(pq.relative_return_pp, csv.relative_return_pp))
        self.assertFalse(pq.timestamp_aligned.any())

    def test_one_etf_row_per_date_and_ticker(self):
        etf = pd.read_parquet(PARQUET / "etf_daily.parquet")
        self.assertEqual(set(etf.ticker), {"IWM", "SPY", "QQQ"})
        self.assertFalse(etf.duplicated(["date", "ticker"]).any())
        self.assertTrue((etf.adj_close > 0).all())

    def test_intraday_bars(self):
        bars = pd.read_parquet(PARQUET / "etf_intraday.parquet")
        self.assertEqual(set(bars.ticker), {"IWM", "SPY", "QQQ", "XLK", "SHY", "VIXY"})
        self.assertEqual(set(bars.interval_minutes), {1, 5, 60})
        self.assertFalse(bars.duplicated(["ticker", "interval_minutes", "bar_start_utc"]).any())
        self.assertTrue((bars.low <= bars[["open", "close"]].min(axis=1)).all())
        self.assertTrue((bars.high >= bars[["open", "close"]].max(axis=1)).all())
        # Regular hours run from 9:30 to 16:00 New York time, or to 13:00 on early-close days.
        t = bars.bar_start_et.dt.strftime("%H:%M")
        regular = bars.session == "regular"
        self.assertTrue(((t >= "09:30") & (t < "16:00"))[regular].all())
        self.assertTrue(((t < "09:30") | (t >= "13:00"))[~regular].all())
        self.assertTrue(set(bars.session) <= {"pre", "regular", "post"})

    def test_hourly_closes_match_daily_closes(self):
        bars = pd.read_parquet(PARQUET / "etf_intraday.parquet")
        hourly = bars[(bars.interval_minutes == 60) & (bars.session == "regular")].sort_values("bar_start_utc")
        hourly = hourly.assign(date=hourly.bar_start_et.dt.tz_localize(None).dt.normalize())
        last = hourly.groupby(["date", "ticker"]).close.last().rename("hourly").reset_index()
        both = last.merge(pd.read_parquet(PARQUET / "etf_daily.parquet"), on=["date", "ticker"])
        diff = (both.hourly / both.close - 1).abs()
        self.assertGreater(len(both), 1000)
        # The last trade differs slightly from the official close, and Yahoo misses a few bars.
        self.assertGreater((diff < 0.001).mean(), 0.95)

    def test_intraday_tables_use_bar_start_times(self):
        etf = pd.read_parquet(PARQUET / "etf_intraday.parquet")
        kalshi = pd.read_parquet(PARQUET / "kalshi_intraday_example.parquet")
        for col in ["bar_start_utc", "bar_start_et"]:
            self.assertEqual(etf[col].dtype, kalshi[col].dtype)
        # Kalshi stamps candles with their end time; the table starts each candle one interval earlier.
        raw = json.loads((ROOT / "data/raw/kalshi_1m_example.json").read_text())["candlesticks"]
        first_end = min(c["end_period_ts"] for c in raw)
        self.assertEqual(kalshi[kalshi.interval_minutes == 1].bar_start_utc.min(),
                         pd.Timestamp(first_end - 60, unit="s", tz="UTC"))

    def test_cpi_urls_name_their_own_release_date(self):
        cal = pd.read_parquet(PARQUET / "event_calendar.parquet")
        cpi = cal[cal.event == "CPI release"]
        self.assertTrue(all(row.date.strftime("cpi_%m%d%Y") in row.source_url for row in cpi.itertuples()))

    def test_outcome_probabilities_sum_to_100(self):
        kalshi = pd.read_parquet(PARQUET / "kalshi_daily.parquet")
        total = kalshi.filter(like="prob_").sum(axis=1)
        self.assertTrue(np.allclose(total, 100))


if __name__ == "__main__":
    unittest.main()
