"""Consolidate the raw and prepared data into eight Parquet tables in data/parquet/.

Run after prepare_data.py, from any directory. Every source value is kept: the FRED
and French tables span their full downloaded history, not only the project window.
"""
from pathlib import Path
import hashlib
import json
import re
import numpy as np
import pandas as pd
from prepare_data import RAW, PROCESSED, ROOT, fred, factors, parse_candles

OUT = ROOT / "data/parquet"
MANIFEST = ROOT / "data/metadata/included_data_manifest.json"
TICKERS = ["IWM", "SPY", "QQQ"]
INTRADAY = RAW / "etf_intraday"


def etf_daily():
    """IWM, SPY and QQQ daily prices in long form, one row per date and ticker."""
    frames = []
    for ticker in TICKERS:
        chart = json.loads((RAW / f"{ticker.lower()}_daily.json").read_text())["chart"]["result"][0]
        quote = chart["indicators"]["quote"][0]
        # Yahoo stamps each bar at the 09:30 New York open, so the UTC date is the trading date.
        f = pd.DataFrame({"date": pd.to_datetime(chart["timestamp"], unit="s").normalize(), "ticker": ticker,
                          "open": quote["open"], "high": quote["high"], "low": quote["low"],
                          "close": quote["close"], "adj_close": chart["indicators"]["adjclose"][0]["adjclose"],
                          "volume": pd.array(quote["volume"], dtype="Int64")})
        dividends = {pd.to_datetime(d["date"], unit="s").normalize(): d["amount"]
                     for d in chart.get("events", {}).get("dividends", {}).values()}
        assert set(dividends) <= set(f.date), f"{ticker} dividend on a date without a price"
        f["dividend"] = f.date.map(dividends).fillna(0.0)
        frames.append(f.dropna(subset=["adj_close"]))
    return pd.concat(frames, ignore_index=True).sort_values(["date", "ticker"], ignore_index=True)


def etf_intraday():
    """Every Yahoo intraday bar downloaded so far, one row per ticker, bar size and bar start time.

    Each download run is in its own data/raw/etf_intraday/<date>/ folder. Where runs overlap,
    the later download is kept. Prices are not adjusted for dividends.
    """
    frames = []
    for path in sorted(INTRADAY.glob("*/*.json")):
        raw = json.loads(path.read_text())
        minutes = int(raw["interval"].removesuffix("m"))
        for response in raw["responses"]:
            chart = response["chart"]["result"][0]
            if not chart.get("timestamp"):
                continue  # a request window with no trading
            ts = np.array(chart["timestamp"])
            quote = chart["indicators"]["quote"][0]
            f = pd.DataFrame({"ticker": raw["ticker"], "interval_minutes": minutes,
                              "bar_start_utc": pd.to_datetime(ts, unit="s", utc=True),
                              "session": None, "open": quote["open"], "high": quote["high"],
                              "low": quote["low"], "close": quote["close"],
                              "volume": pd.array(quote["volume"], dtype="Int64")})
            # Yahoo gives each day's pre-market, regular and after-hours windows, including early closes.
            session_end = np.zeros(len(ts), dtype=np.int64)
            for session in ("pre", "regular", "post"):
                for day in chart["meta"]["tradingPeriods"][session]:
                    for period in day:
                        inside = (ts >= period["start"]) & (ts < period["end"])
                        f.loc[inside, "session"] = session
                        session_end[inside] = period["end"]
            assert f.session.notna().all(), f"{path}: bar outside Yahoo's trading periods"
            # Drop Yahoo's empty placeholder bars and any bar still in progress at download time.
            # A bar is cut short where its session ends, e.g. the 15:30 hourly bar ends at 16:00.
            complete = np.minimum(ts + minutes * 60, session_end) <= raw["retrieved_at_unix"]
            f = f[complete & f[["open", "high", "low", "close"]].notna().all(axis=1)]
            frames.append(f.assign(retrieved_at_utc=pd.Timestamp(raw["retrieved_at_utc"])))
    assert frames, "no intraday downloads; run python src/download_data.py --yahoo-intraday"
    keys = ["ticker", "interval_minutes", "bar_start_utc"]
    out = (pd.concat(frames, ignore_index=True).sort_values("retrieved_at_utc")
           .drop_duplicates(keys, keep="last").sort_values(keys, ignore_index=True))
    out.insert(3, "bar_start_et", out.bar_start_utc.dt.tz_convert("America/New_York"))
    return out

def market_daily():
    """FRED DGS2, DGS10 and VIXCLS with the French factors (percent), outer-joined on date."""
    m = fred().join(factors(), how="outer")
    m.index = pd.to_datetime(m.index)
    return m.rename_axis("date").sort_index().reset_index()


def kalshi_daily():
    """Kalshi moments and outcome probabilities, one row per date and meeting contract."""
    keys = ["date", "contract_preamble"]
    moments = pd.read_csv(RAW / "daily_moments_fed_levels.csv")
    dist = pd.read_csv(RAW / "daily_distributions_fed_levels.csv")
    levels = sorted((c for c in dist.columns if c not in keys + ["volume"]), key=float)
    k = moments.merge(dist, on=keys, how="outer", validate="one_to_one", indicator=True)
    assert (k._merge == "both").all(), "moments and distributions cover different keys"
    # The distribution file repeats the moments' volume, so keep a single column.
    assert np.allclose(k.volume, k.daily_volume, equal_nan=True)
    probs = {level: f"prob_{float(level):.2f}" for level in levels}
    k = k.drop(columns=["_merge", "volume"]).rename(columns=probs)
    for col in ("date", "expiry_date"):
        k[col] = pd.to_datetime(k[col])
    return k[list(moments.columns) + list(probs.values())].sort_values(keys, ignore_index=True)


def kalshi_intraday_example():
    """The minute and hourly FED-23JUN-T5.25 candles in one table (see interval_minutes).

    Kalshi stamps each candle with its end time. Here each candle is stamped with its start time
    (end minus interval_minutes), as in etf_intraday, so the two intraday tables line up.
    """
    k = pd.concat([parse_candles(RAW / f"kalshi_{i}m_example.json", i) for i in (1, 60)], ignore_index=True)
    k["bar_start_utc"] = pd.to_datetime(k.end_period_ts - k.interval_minutes * 60, unit="s", utc=True)
    k["bar_start_et"] = k.bar_start_utc.dt.tz_convert("America/New_York")
    return k[["ticker", "interval_minutes", "bar_start_utc", "bar_start_et",
              "price", "yes_bid", "yes_ask", "volume", "has_trade"]]


def with_dates(frame, cols):
    for col in cols:
        frame[col] = pd.to_datetime(frame[col])
    return frame


def daily_eda_candidate():
    """The preliminary daily panel from prepare_data.py; still not a synchronized estimation sample."""
    return with_dates(pd.read_csv(PROCESSED / "daily_eda_candidate.csv"), ["date", "previous_equity_date", "meeting_date"])


def candidate_dates_audit():
    """The original feasibility audit of candidate dates."""
    return with_dates(pd.DataFrame(json.loads((RAW / "candidate_dates.json").read_text())),
                      ["date", "previous_equity_date", "meeting_date"])


def event_calendar():
    """FOMC decision and CPI release dates with their official sources, one row per date and event."""
    cal = json.loads((ROOT / "config/event_calendar.json").read_text())
    # The CPI URLs are not stored in date order; each one names its release date as cpi_MMDDYYYY.
    cpi_url = {pd.to_datetime(re.search(r"cpi_(\d{8})\.htm", u).group(1), format="%m%d%Y"): u
               for u in cal["cpi_source_urls"]}
    fomc = pd.DataFrame({"date": pd.to_datetime(cal["fomc_decision_dates"]), "event": "FOMC decision",
                         "source_url": cal["fomc_source"]})
    cpi = pd.DataFrame({"date": pd.to_datetime(cal["cpi_release_dates"]), "event": "CPI release"})
    cpi["source_url"] = cpi.date.map(cpi_url)
    assert cpi.source_url.notna().all() and len(cpi_url) == len(cpi), "CPI dates and source URLs differ"
    return pd.concat([fomc, cpi], ignore_index=True).sort_values(["date", "event"], ignore_index=True)


TABLES = {
    "etf_daily": (etf_daily, [f"data/raw/{t.lower()}_daily.json" for t in TICKERS], ["date", "ticker"]),
    "etf_intraday": (etf_intraday, [str(p.relative_to(ROOT)) for p in sorted(INTRADAY.glob("*/*.json"))],
                     ["ticker", "interval_minutes", "bar_start_utc"]),
    "market_daily": (market_daily, ["data/raw/fred_daily.zip", "data/raw/fama_french_daily.zip"], ["date"]),
    "kalshi_daily": (kalshi_daily, ["data/raw/daily_moments_fed_levels.csv", "data/raw/daily_distributions_fed_levels.csv"], ["date", "contract_preamble"]),
    "kalshi_intraday_example": (kalshi_intraday_example, ["data/raw/kalshi_1m_example.json", "data/raw/kalshi_60m_example.json"], ["interval_minutes", "bar_start_utc"]),
    "daily_eda_candidate": (daily_eda_candidate, ["data/processed/daily_eda_candidate.csv"], ["date"]),
    "candidate_dates_audit": (candidate_dates_audit, ["data/raw/candidate_dates.json"], ["date"]),
    "event_calendar": (event_calendar, ["config/event_calendar.json"], ["date", "event"]),
}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    entries = []
    for name, (build, sources, keys) in TABLES.items():
        frame = build()
        assert not frame.duplicated(keys).any(), f"{name}: duplicate {keys}"
        path = OUT / f"{name}.parquet"
        frame.to_parquet(path, index=False)
        payload = path.read_bytes()
        entries.append(dict(path=str(path.relative_to(ROOT)), bytes=len(payload),
                            sha256=hashlib.sha256(payload).hexdigest(), rows=len(frame),
                            columns=list(frame.columns), sources=sources))
        print(f"{name}.parquet: {len(frame):,} rows x {frame.shape[1]} columns")
    manifest = json.loads(MANIFEST.read_text())
    manifest["files"] = [f for f in manifest["files"] if not f["path"].startswith("data/parquet/")] + entries
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
