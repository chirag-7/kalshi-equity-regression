"""Download public inputs without API keys. Run from any directory."""
from pathlib import Path
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo
import argparse
import gzip
import hashlib
import json
import time
import urllib.error
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
BASE = "https://external-api.kalshi.com/trade-api/v2"
NEW_YORK = ZoneInfo("America/New_York")


def get_json(url):
    return json.loads(get_bytes(url))


def get_bytes(url):
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 academic-course-project"})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return response.read()
        except urllib.error.HTTPError as exc:
            if exc.code not in (429, 500, 502, 503, 504) or attempt == 4:
                raise
            time.sleep(2 ** attempt)


def candle_url(ticker, series, start_ts, end_ts, interval, archived=True):
    if interval not in (1, 60, 1440):
        raise ValueError("Kalshi supports 1, 60 or 1440 minutes")
    route = f"/historical/markets/{ticker}/candlesticks" if archived else f"/series/{series}/markets/{ticker}/candlesticks"
    query = urllib.parse.urlencode(dict(start_ts=start_ts, end_ts=end_ts, period_interval=interval))
    return BASE + route + "?" + query


def download_candles(ticker, series, start_ts, end_ts, interval):
    """Route by the published cutoff and split requests below 5,000 periods.

    Missing candles remain missing: no conversion of an inactive minute into
    a newly observed trade. Overlapping boundary candles are deduplicated.
    """
    cutoff = get_json(BASE + "/historical/cutoff")
    market_cutoff = cutoff.get("market_settled_ts")
    if not market_cutoff:
        raise ValueError(f"Unexpected historical-cutoff schema: {list(cutoff)}")
    cut = datetime.fromisoformat(market_cutoff.replace("Z", "+00:00")).timestamp()
    # For the sample this is an archived market. For arbitrary tickers inspect
    # metadata from both tiers rather than infer status from the requested date.
    try:
        meta = get_json(BASE + f"/markets/{ticker}")["market"]
    except urllib.error.HTTPError as exc:
        if exc.code != 404:
            raise
        meta = get_json(BASE + f"/historical/markets/{ticker}")["market"]
    settled = meta.get("settlement_ts")
    archived = bool(settled and datetime.fromisoformat(settled.replace("Z", "+00:00")).timestamp() < cut)
    return {"ticker": ticker, "candlesticks": fetch_candles(ticker, series, start_ts, end_ts, interval, archived)}


def fetch_candles(ticker, series, start_ts, end_ts, interval, archived):
    """All candles in [start_ts, end_ts], requested in windows below the 5,000-period limit."""
    rows = {}
    step = 4990 * interval * 60
    for lo in range(start_ts, end_ts, step):
        hi = min(lo + step, end_ts)
        data = get_json(candle_url(ticker, series, lo, hi, interval, archived))
        for row in data.get("candlesticks", []):
            rows[row["end_period_ts"]] = row
        time.sleep(.15)
    return [rows[t] for t in sorted(rows)]


# Fed-rate events for the hourly regression: the meetings inside Yahoo's hourly ETF window and the
# event calendar. The KXFED series lists both the older FED-25JAN style and the newer KXFED-26JAN style.
FED_MEETINGS = ("2025-01-29", "2026-10-28")
MONTHS = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]


def iso_ts(text):
    return int(datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp())


def download_kalshi_fed_candles(first=FED_MEETINGS[0], last=FED_MEETINGS[1]):
    """Save every strike of each Fed-rate event: hourly candles over the market's life and
    1-minute candles while the event is the next meeting.

    Kalshi sends a candle only when a price, quote or volume changes, so a quote holds until the
    next candle. The hourly candles give each strike's quotes before the 1-minute window starts.
    The 1-minute window runs from 15:00 New York time on the previous decision day to midnight
    before the meeting. One gzip-compressed file per event goes to data/raw/kalshi_fed_candles/.
    """
    calendar = json.loads((ROOT / "config/event_calendar.json").read_text())["fomc_decision_dates"]
    meetings = sorted(d for d in calendar if first <= d <= last)
    events, cursor = {}, ""
    while True:
        page = get_json(BASE + "/events?series_ticker=KXFED&status=settled&limit=200" + (f"&cursor={cursor}" if cursor else ""))
        for e in page["events"]:
            prefix, code = e["event_ticker"].rsplit("-", 1)
            if prefix in ("FED", "KXFED") and code[2:] in MONTHS:
                events[(2000 + int(code[:2]), MONTHS.index(code[2:]) + 1)] = e["event_ticker"]
        cursor = page.get("cursor")
        if not cursor or not page["events"]:
            break
    folder = RAW / "kalshi_fed_candles"
    folder.mkdir(parents=True, exist_ok=True)
    log = []
    for meeting in meetings:
        day = datetime.fromisoformat(meeting)
        event = events[(day.year, day.month)]
        previous = calendar[calendar.index(meeting) - 1]
        start = int(datetime.fromisoformat(previous + "T15:00").replace(tzinfo=NEW_YORK).timestamp())
        end = int(day.replace(tzinfo=NEW_YORK).timestamp())
        markets = get_json(BASE + f"/markets?event_ticker={event}&limit=200")["markets"]
        archived = not markets  # settled before Kalshi's historical cutoff
        if archived:
            markets = get_json(BASE + f"/historical/markets?event_ticker={event}&limit=200")["markets"]
        # Every strike pays if the upper bound ends above it. Early 2025 listings carry the strike
        # only in the ticker ("FED-25JAN-T4.25", "Above 4.25%"), so read it from there.
        for m in markets:
            m["strike"] = float(m["ticker"].rsplit("-T", 1)[1])
            assert m["yes_sub_title"] == f"Above {m['strike']:.2f}%", m["ticker"]
        out = []
        for m in sorted(markets, key=lambda m: m["strike"]):
            keep = {k: m.get(k) for k in ("ticker", "strike", "yes_sub_title", "open_time", "close_time", "settlement_ts", "result")}
            keep["hourly"] = fetch_candles(m["ticker"], "KXFED", iso_ts(m["open_time"]), end, 60, archived)
            keep["minute"] = fetch_candles(m["ticker"], "KXFED", start, end, 1, archived)
            out.append(keep)
        now = datetime.now(timezone.utc)
        obj = dict(event=event, meeting_date=meeting, previous_meeting_date=previous, archived=archived,
                   minute_window_utc=[datetime.fromtimestamp(start, timezone.utc).isoformat(),
                                      datetime.fromtimestamp(end, timezone.utc).isoformat()],
                   retrieved_at_utc=now.isoformat(), markets=out)
        payload = gzip.compress((json.dumps(obj) + "\n").encode(), mtime=0)
        path = folder / f"{event}.json.gz"
        path.write_bytes(payload)
        minute = sum(len(m["minute"]) for m in out)
        log.append(dict(file=str(path.relative_to(RAW)), markets=len(out), minute_candles=minute,
                        hourly_candles=sum(len(m["hourly"]) for m in out), sha256=hashlib.sha256(payload).hexdigest()))
        print("Downloaded", path.relative_to(RAW), len(out), "strikes,", minute, "minute candles", flush=True)
    return log


# Yahoo serves intraday bars only for a rolling window counted back from today:
# interval -> (days available, days per request). 1-minute requests are capped at 8 days.
YAHOO_INTRADAY = {"1m": (30, 7), "5m": (60, 60), "60m": (730, 730)}


def download_yahoo_intraday(tickers=("IWM", "SPY", "QQQ", "XLK", "SHY", "VIXY")):
    """Save every intraday ETF bar Yahoo still serves, including pre-market and after-hours bars.

    XLK is the technology sector ETF; SHY (1-3 year Treasuries) and VIXY (short-term VIX futures)
    give rate and volatility measures on the same clock as the equity ETFs. Dividend dates come
    with the bars.

    The window moves forward each day, so each run gets its own data/raw/etf_intraday/<UTC date>/
    folder and earlier runs are kept. build_parquet.py merges all of them.
    """
    now = int(time.time())
    folder = RAW / "etf_intraday" / datetime.fromtimestamp(now, timezone.utc).strftime("%Y-%m-%d")
    folder.mkdir(parents=True, exist_ok=True)
    log = []
    for ticker in tickers:
        for interval, (days, per_request) in YAHOO_INTRADAY.items():
            start = now - days * 86400 + 3600  # an hour inside the limit
            responses = []
            for lo in range(start, now, per_request * 86400):
                hi = min(lo + per_request * 86400, now)
                url = (f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
                       f"?period1={lo}&period2={hi}&interval={interval}&includePrePost=true&events=div")
                responses.append(dict(url=url, chart=get_json(url)["chart"]))
                time.sleep(.5)
            obj = dict(ticker=ticker, interval=interval, retrieved_at_unix=now,
                       retrieved_at_utc=datetime.fromtimestamp(now, timezone.utc).isoformat(), responses=responses)
            path = folder / f"{ticker.lower()}_{interval}.json"
            payload = (json.dumps(obj) + "\n").encode()
            path.write_bytes(payload)
            bars = sum(len(r["chart"]["result"][0].get("timestamp", [])) for r in responses)
            log.append(dict(file=str(path.relative_to(RAW)), requests=len(responses), bars=bars,
                            sha256=hashlib.sha256(payload).hexdigest()))
            print("Downloaded", path.relative_to(RAW), bars, "bars", flush=True)
    return log


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--intraday-only", action="store_true")
    mode.add_argument("--only", nargs="+", metavar="FILE",
                      help="download only these daily source files, e.g. qqq_daily.json; "
                           "other raw files and the intraday examples are left untouched")
    mode.add_argument("--yahoo-intraday", action="store_true",
                      help="download only the IWM, SPY, QQQ, XLK, SHY and VIXY 1-minute, 5-minute and hourly "
                           "bars Yahoo still serves into a new dated folder; nothing else is touched")
    mode.add_argument("--kalshi-fed-candles", action="store_true",
                      help="download only the hourly and 1-minute candles of every Fed-rate strike for the "
                           "2025-2026 meetings used by the hourly regression; nothing else is touched")
    args = parser.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    if args.yahoo_intraday or args.kalshi_fed_candles:
        log = download_yahoo_intraday() if args.yahoo_intraday else download_kalshi_fed_candles()
        (ROOT / "data/metadata/latest_download.json").write_text(json.dumps({"retrieved_at_utc": datetime.now(timezone.utc).isoformat(), "files": log}, indent=2))
        return
    source = "https://kalshi-and-the-rise-of-macro-markets.s3.amazonaws.com"
    sources = {
        "daily_moments_fed_levels.csv": source + "/daily_moments_data/daily_moments_fed_levels.csv",
        "fama_french_daily.zip": "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_5_Factors_2x3_daily_CSV.zip",
        "fred_daily.zip": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS2,DGS10,VIXCLS&cosd=2021-12-01&coed=2026-11-03",
    }
    # QQQ (Invesco QQQ Trust, Nasdaq-100) uses the same Yahoo chart endpoint and window as IWM and SPY.
    for ticker in ["IWM", "SPY", "QQQ"]:
        sources[ticker.lower() + "_daily.json"] = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}?period1=1638316800&period2=1793743200&interval=1d&events=div%2Csplits"
    if args.only:
        unknown = sorted(set(args.only) - set(sources))
        if unknown:
            parser.error(f"unknown file(s) {', '.join(unknown)}; choose from {', '.join(sources)}")
        sources = {name: sources[name] for name in args.only}
    log = []
    if not args.intraday_only:
        for name, url in sources.items():
            payload = get_bytes(url)
            (RAW / name).write_bytes(payload)
            log.append(dict(file=name, url=url, sha256=hashlib.sha256(payload).hexdigest()))
            print("Downloaded", name, flush=True)
    start = int(datetime(2023, 6, 13, tzinfo=timezone.utc).timestamp())
    for interval in ((1, 60) if not args.only else ()):
        obj = download_candles("FED-23JUN-T5.25", "FED", start, start + 86400, interval)
        name = f"kalshi_{interval}m_example.json"
        payload = (json.dumps(obj, indent=2) + "\n").encode()
        (RAW / name).write_bytes(payload)
        log.append(dict(file=name, interval_minutes=interval, candles=len(obj["candlesticks"]), sha256=hashlib.sha256(payload).hexdigest()))
        print("Downloaded", name, len(obj["candlesticks"]), "candles", flush=True)
    (ROOT / "data/metadata/latest_download.json").write_text(json.dumps({"retrieved_at_utc": datetime.now(timezone.utc).isoformat(), "files": log}, indent=2))


if __name__ == "__main__":
    main()
