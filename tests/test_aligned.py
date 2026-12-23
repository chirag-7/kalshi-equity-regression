"""The aligned daily panel reads Kalshi at both equity closes and passes the estimation rules."""
import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fit_models import validate


class AlignedPanel(unittest.TestCase):
    def setUp(self):
        self.panel = pd.read_csv(ROOT / "data/processed/daily_synchronized.csv")

    def test_passes_estimation_rules(self):
        validate(self.panel)

    def test_revision_matches_rates(self):
        p = self.panel
        np.testing.assert_allclose(p.kalshi_easing_bps, 100 * (p.kalshi_rate_start - p.kalshi_rate_end), atol=1e-9)

    def test_matches_hourly_panel_at_the_close(self):
        hourly = pd.read_csv(ROOT / "data/processed/hourly_panel.csv")
        close = hourly[hourly.interval_end_et.str[11:16] == "16:00"]
        both = self.panel.merge(close, on=["date", "event"], suffixes=("", "_h"))
        self.assertGreater(len(both), 350)
        np.testing.assert_allclose(both.kalshi_rate_end, both.kalshi_rate_end_h, atol=1e-9)


if __name__ == "__main__":
    unittest.main()
