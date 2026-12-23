"""Build the hourly regression panel, data/processed/hourly_panel.csv.

Every variable is measured over the same interval, between two consecutive hourly ETF bar closes
(10:30, 11:30, ..., 15:30 and 16:00 New York time). The first interval of each day runs from the
previous day's close and includes the 8:30 CPI release. Intervals around a bar missing from Yahoo
are left out. The panel is therefore timestamp_aligned, unlike the daily panel, where Kalshi
expectations are UTC daily readings.

  Y   relative_return_pp        IWM return minus SPY return (pp); tech_relative_return_pp uses XLK
  M   market_return_pct         SPY return (%)
  T   yield2_change_bps         2-year yield change implied by SHY (1-3 year Treasury ETF): -100 r / 1.9
  V   vixy_return_pct           VIXY (short-term VIX futures ETF) return (%)
  C   kalshi_easing_bps         100 x (expected rate at the start - expected rate at the end), same next meeting
  D   cpi_release_interval      1 for the interval containing an 8:30 CPI release
  O   opening_interval          1 for the interval from the previous close to 10:30

Daily DGS2 and VIX readings cannot be split into hours, and Yahoo's hourly VIX index and Treasury
futures bars end on the hour rather than at the ETF bar closes, so the rate and volatility
measures come from ETFs traded on the same clock. Returns add back dividends on ex-dates.

Kalshi expected rates follow Diercks, Katz and Wright's bid-ask construction: the midpoint of
each strike's closing yes bid and ask (a quote wider than 10 cents is replaced by the strike's
last narrower quote), monotone "middle-out" prices, bin probabilities from price differences,
their gap-closing swaps, and the mean of the 25 bp target-range midpoints. The quotes are read at
the exact bar close from 1-minute candles.
"""
from pathlib import Path
import gzip
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
NY = "America/New_York"
TICKERS = ["IWM", "SPY", "XLK", "SHY", "VIXY"]
SHY_DURATION = 1.9   # years, SHY's approximate effective duration
MAX_SPREAD = 10      # cents, the source paper's wide-quote limit
STRIKE_STEP = 0.25   # percentage points between strikes
MIDPOINT = 0.125     # a bin labelled by its lower bound; its target-range midpoint is 12.5 bp higher


# ETF bars ---------------------------------------------------------------------------------------

def bar_closes():
    """Close of each regular-session hourly bar, indexed by the time the bar ends (New York)."""
    bars = pd.read_parquet(ROOT / "data/parquet/etf_intraday.parquet",
                           filters=[("interval_minutes", "==", 60), ("session", "==", "regular")])
    bars = bars[bars.ticker.isin(TICKERS)]
    end = bars.bar_start_et + np.timedelta64(60, "m")
    close = bars.bar_start_et.dt.normalize() + np.timedelta64(16, "h")
    bars = bars.assign(bar_end_et=end.where(end <= close, close))  # the 15:30 bar ends at 16:00
    return bars.pivot(index="bar_end_et", columns="ticker", values="close")[TICKERS].dropna()


def dividends():
    """Ex-dividend dates and amounts from the dividend events in the hourly Yahoo downloads."""
    rows = []
    for path in sorted((RAW / "etf_intraday").glob("*/*_60m.json")):
        raw = json.loads(path.read_text())
        for r in raw["responses"]:
            for d in r["chart"]["result"][0].get("events", {}).get("dividends", {}).values():
                day = pd.Timestamp(d["date"], unit="s", tz="UTC").tz_convert(NY).normalize()
                rows.append((raw["ticker"], day, d["amount"]))
    return pd.DataFrame(rows, columns=["ticker", "ex_date", "amount"]).drop_duplicates(["ticker", "ex_date"])


# Kalshi expected rates --------------------------------------------------------------------------

def cents(candle, field):
    """A candle's closing value in cents; older responses name it close, newer ones close_dollars."""
    d = candle.get(field) or {}
    v = d.get("close", d.get("close_dollars"))
    return float(v) * 100 if v is not None else np.nan


def kalshi_events():
    """{event: {"meeting_date", "strikes", "quotes"}} from data/raw/kalshi_fed_candles/.

    quotes[i] holds one strike's candles in time order (hourly and 1-minute together): end time,
    bid and ask after the wide-quote replacement, their midpoint, the raw spread and the last trade.
    """
    events = {}
    for path in sorted((RAW / "kalshi_fed_candles").glob("*.json.gz")):
        obj = json.loads(gzip.decompress(path.read_bytes()))
        strikes, quotes = [], []
        for m in obj["markets"]:
            rows = {}
            for c in m["hourly"] + m["minute"]:  # a 1-minute candle replaces an hourly one ending at the same time
                rows[c["end_period_ts"]] = (cents(c, "yes_bid"), cents(c, "yes_ask"), cents(c, "price"))
            q = pd.DataFrame.from_dict(rows, orient="index", columns=["bid", "ask", "trade"]).sort_index()
            q["spread"] = q.ask - q.bid
            good = q.spread <= MAX_SPREAD
            for side in ("bid", "ask"):
                last_good = q[side].where(good).ffill()
                q[side] = q[side].where(good | last_good.isna(), last_good)
            q["mid"] = (q.bid + q.ask) / 2
            strikes.append(m["strike"])
            quotes.append(q)
        events[obj["event"]] = dict(meeting_date=pd.Timestamp(obj["meeting_date"]), strikes=np.array(strikes), quotes=quotes)
    return events


def as_of(q, column, ts):
    """The strike's last value of `column` at or before Unix time ts, and its candle time."""
    s = q[column].dropna()
    i = s.index.searchsorted(ts, side="right") - 1
    return (s.iat[i], s.index[i]) if i >= 0 else (np.nan, None)


def expected_rate(strikes, prices):
    """Diercks-Katz-Wright mean of the rate distribution implied by 'above strike' prices (cents)."""
    keep = ~np.isnan(prices)
    k, y = strikes[keep], prices[keep]
    order = np.argsort(k)
    k, y = k[order], y[order]
    n = len(y)
    if n == 0:
        return np.nan
    # Middle-out: start at the strike priced nearest 49; lower strikes may not be cheaper, higher ones not dearer.
    c = int(np.argmin(np.abs(y - 49)))
    adj = y.copy()
    adj[:c] = np.maximum.accumulate(np.r_[y[c], y[:c][::-1]])[1:][::-1]
    adj[c + 1:] = np.minimum.accumulate(np.r_[y[c], y[c + 1:]])[1:]
    # Bins: below the lowest strike (labelled one step lower), between strikes, above the highest.
    labels = np.r_[k[0] - STRIKE_STEP, k]
    prob = np.r_[99 - adj[0], adj[:-1] - adj[1:], adj[-1] - 1]
    grid = np.round((labels - labels[0]) / STRIKE_STEP).astype(int)
    m = grid[-1] + 1
    p, a = np.zeros(m), np.full(m, np.nan)
    p[grid] = prob
    a[grid[1:]] = adj
    a[a == 0] = np.nan
    a = pd.Series(a).bfill().to_numpy()  # a missing strike takes the next higher strike's price
    # Push isolated bins toward the median until the distribution is connected (their swap loop).
    for _ in range(10_000):
        swapped = False
        above = np.flatnonzero(a > 49)
        protected = above.max() if len(above) else int(np.nanargmax(a))
        if m - 1 > 2:
            for i in range(m - 1):
                if a[i] > 49 and p[i] != 0 and p[i + 1] == 0 and i != protected:
                    p[i + 1], p[i], swapped = p[i], 0.0, True
                if a[i] < 49 and p[i] == 0 and p[i + 1] != 0 and i != protected and i + 1 != protected:
                    p[i], p[i + 1], swapped = p[i + 1], 0.0, True
        if not swapped:
            break
    else:
        raise RuntimeError("swap loop did not settle")
    levels = labels[0] + STRIKE_STEP * np.arange(m)
    return float(np.sum(p * levels) / np.sum(p) + MIDPOINT)


def rate_at(event, ts, column="mid", since=None):
    """Expected rate for one event at Unix time ts, with the quote audit for strikes priced 5-95 cents.

    column="trade" uses last trade prices instead of quote midpoints; `since` ignores older candles.
    """
    prices, spreads, ages = [], [], []
    for q in event["quotes"]:
        if since is not None:
            q = q[q.index >= since]
        v, t = as_of(q, column, ts)
        prices.append(v)
        if column == "mid" and t is not None and 5 <= v <= 95:
            spreads.append(q.at[t, "spread"])
            ages.append((ts - t) / 60)
    rate = expected_rate(event["strikes"], np.array(prices, dtype=float))
    return rate, int(np.sum(~np.isnan(prices))), max(spreads, default=np.nan), max(ages, default=np.nan)


def archive_check(events):
    """Trade-price expected rate at each UTC midnight next to the source archive's daily mean.

    The archive takes each strike's last trade of the UTC day and ignores trades more than
    190 days before the meeting; matching it checks this implementation of their method.
    """
    archive = pd.read_parquet(ROOT / "data/parquet/kalshi_daily.parquet", columns=["date", "contract_preamble", "mean"])
    rows = []
    for name, ev in events.items():
        since = (ev["meeting_date"] - np.timedelta64(190, "D")).tz_localize("UTC").timestamp()
        a = archive[archive.contract_preamble == name]
        a = a[(a.date >= ev["meeting_date"] - np.timedelta64(60, "D")) & (a.date < ev["meeting_date"])]
        for day, mean in zip(a.date, a["mean"]):
            midnight = (day + np.timedelta64(1, "D")).tz_localize("UTC").timestamp()
            rows.append(dict(event=name, date=day, archive_mean=mean,
                             trade_rate=rate_at(ev, midnight, "trade", since)[0],
                             mid_rate=rate_at(ev, midnight)[0]))
    return pd.DataFrame(rows)


# Panel ------------------------------------------------------------------------------------------

def build():
    calendar = json.loads((ROOT / "config/event_calendar.json").read_text())
    fomc = pd.to_datetime(calendar["fomc_decision_dates"])
    cpi = set(pd.to_datetime(calendar["cpi_release_dates"]))
    events = kalshi_events()
    meetings = pd.Series({ev["meeting_date"]: name for name, ev in events.items()}).sort_index()
    between = fomc[(fomc >= meetings.index[0]) & (fomc <= meetings.index[-1])]
    assert list(between) == list(meetings.index), "the Kalshi downloads must cover consecutive meetings"

    px = bar_closes()
    iv = pd.DataFrame({"interval_start_et": px.index[:-1], "interval_end_et": px.index[1:]})
    iv["date"] = iv.interval_end_et.dt.tz_localize(None).dt.normalize()
    iv["opening_interval"] = (iv.interval_start_et.dt.date != iv.interval_end_et.dt.date).astype(int)

    # Returns over each interval; on an ex-dividend date the opening interval adds the dividend back.
    div = dividends()
    for t in TICKERS:
        start, end = px[t].to_numpy()[:-1], px[t].to_numpy()[1:]
        d = div[div.ticker == t]
        paid = pd.Series(d.amount.to_numpy(), index=d.ex_date.dt.tz_localize(None))
        add = iv.date.map(paid).fillna(0).to_numpy() * iv.opening_interval.to_numpy()
        iv[f"{t.lower()}_return_pct"] = 100 * ((end + add) / start - 1)
    iv["relative_return_pp"] = iv.iwm_return_pct - iv.spy_return_pct
    iv["tech_relative_return_pp"] = iv.xlk_return_pct - iv.spy_return_pct
    iv["market_return_pct"] = iv.spy_return_pct
    iv["yield2_change_bps"] = -100 * iv.shy_return_pct / SHY_DURATION

    # Keep trading hours and opening intervals from the previous close (12:30 on early-close days,
    # where Yahoo has no 12:30-13:00 bar) to 10:30. This drops intervals around a missing Yahoo bar.
    start_hm = iv.interval_start_et.dt.strftime("%H:%M")
    end_hm = iv.interval_end_et.dt.strftime("%H:%M")
    opening_ok = (end_hm == "10:30") & start_hm.isin(["16:00", "12:30"])
    hour_ok = iv.interval_end_et - iv.interval_start_et <= np.timedelta64(60, "m")
    iv = iv[np.where(iv.opening_interval == 1, opening_ok, hour_ok)]

    # The next meeting after the interval's date, on both endpoints; decision days are left out.
    has_next = meetings.index.searchsorted(iv.date, side="right") < len(meetings)
    iv = iv[has_next & ~iv.date.isin(fomc)].copy()
    iv["meeting_date"] = meetings.index[meetings.index.searchsorted(iv.date, side="right")]
    iv["event"] = iv.meeting_date.map(meetings)
    first_previous = fomc[fomc < meetings.index[0]].max()  # the first event's cycle starts after this meeting
    iv = iv[iv.date > first_previous]
    iv["days_to_meeting"] = (iv.meeting_date - iv.date).dt.days

    for side in ("start", "end"):
        ts = iv[f"interval_{side}_et"].map(lambda t: t.timestamp())
        out = [rate_at(events[e], t) for e, t in zip(iv.event, ts)]
        iv[f"kalshi_rate_{side}"] = [o[0] for o in out]
        if side == "end":
            iv["kalshi_strikes"] = [o[1] for o in out]
            iv["kalshi_max_spread_cents"] = [o[2] for o in out]
            iv["kalshi_quote_age_minutes"] = [o[3] for o in out]
    iv["kalshi_easing_bps"] = 100 * (iv.kalshi_rate_start - iv.kalshi_rate_end)

    release = iv.date + np.timedelta64(510, "m")  # 8:30
    release = release.dt.tz_localize(NY)
    iv["cpi_day"] = iv.date.isin(cpi).astype(int)
    iv["cpi_release_interval"] = (iv.date.isin(cpi) & (iv.interval_start_et < release) & (release <= iv.interval_end_et)).astype(int)
    iv["kalshi_cpi_interaction"] = iv.kalshi_easing_bps * iv.cpi_release_interval
    iv["timestamp_aligned"] = True
    assert iv.kalshi_easing_bps.notna().all() and not iv.interval_end_et.duplicated().any()
    iv["date"] = iv.date.dt.strftime("%Y-%m-%d")
    iv["meeting_date"] = iv.meeting_date.dt.strftime("%Y-%m-%d")
    cols = ["date", "interval_start_et", "interval_end_et", "opening_interval", "event", "meeting_date", "days_to_meeting",
            "iwm_return_pct", "spy_return_pct", "xlk_return_pct", "shy_return_pct", "vixy_return_pct",
            "relative_return_pp", "tech_relative_return_pp", "market_return_pct", "yield2_change_bps",
            "kalshi_rate_start", "kalshi_rate_end", "kalshi_easing_bps", "cpi_day", "cpi_release_interval",
            "kalshi_cpi_interaction", "kalshi_strikes", "kalshi_max_spread_cents", "kalshi_quote_age_minutes",
            "timestamp_aligned"]
    return iv[cols].reset_index(drop=True)


def main():
    panel = build()
    path = ROOT / "data/processed/hourly_panel.csv"
    panel.to_csv(path, index=False)
    print(f"wrote {path.relative_to(ROOT)}: {len(panel):,} intervals, {panel.event.nunique()} meetings, "
          f"{panel.cpi_release_interval.sum()} CPI release intervals, {panel.date.min()} to {panel.date.max()}")


if __name__ == "__main__":
    main()
