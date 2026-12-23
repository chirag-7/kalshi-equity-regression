# Project data

All collected source files and the prepared CSVs are included in this repository. On GitHub, open a file and select **Download raw file**. To get everything at once, select **Code → Download ZIP** on the repository homepage.

## Start here

Use [`processed/daily_eda_candidate.csv`](processed/daily_eda_candidate.csv) for the preliminary daily analysis. It contains 1,143 rows from 2 December 2021 to 30 September 2026, with one observation per candidate trading day. The related returns, controls and indicators are already in the same table.

This is the descriptive-analysis dataset used for the project description. Kalshi expectations still use source UTC daily observations rather than synchronized equity-close readings. Every row is marked `timestamp_aligned=False`. It should not be treated as the final regression sample.

## Daily project dataset columns

| Column | Meaning and unit |
| --- | --- |
| `date` | Current trading date |
| `previous_equity_date` | Previous date with both ETF prices; can be several calendar days earlier |
| `event` | Kalshi target meeting identifier |
| `meeting_date` | Official FOMC decision date for that target |
| `days_to_meeting` | Calendar days from the current date to the meeting |
| `iwm_return_pct` | Adjusted IWM return in percent |
| `spy_return_pct` | Adjusted SPY return in percent |
| `relative_return_pp` | IWM minus SPY return, in percentage points; the response Y |
| `market_excess_pct` | Kenneth French market excess return in percent; M |
| `yield2_change_bps` | Change in the 2-year Treasury yield in basis points; T |
| `vix_change_points` | Change in VIX in index points; V |
| `kalshi_mean_rate_pct` | Source expected Fed upper-bound rate for the target meeting, in percent |
| `kalshi_easing_bps` | Previous expected rate minus current expected rate, in basis points, for the same meeting; C |
| `cpi_day` | 1 on an official CPI release day, otherwise 0; D |
| `volume_today` | Source total contract volume for the target meeting on the current UTC date |
| `volume_previous` | Source total contract volume for the target meeting on the previous equity date |
| `timestamp_aligned` | False throughout this preliminary dataset |

For model 4, the interaction is `kalshi_easing_bps * cpi_day`. A positive C means expectations moved toward lower rates. A positive Y means IWM outperformed SPY.

## Other prepared files

| File | Contents |
| --- | --- |
| [ETF adjusted prices](processed/etf_adjusted_prices.csv) | Date, IWM and SPY adjusted price levels from 1 December 2021 to 30 September 2026 |
| [Treasury yields and VIX](processed/treasury_vix_daily.csv) | Date and FRED DGS2, DGS10 and VIXCLS observations over the collected project period; missing source values remain blank |
| [Equity factors](processed/equity_factors_daily.csv) | Date and the French `Mkt-RF`, `SMB`, `HML`, `RMW`, `CMA` and `RF` daily series, in percent |
| [Minute example](processed/kalshi_1m_example.csv) | 70 returned minute candles for FED-23JUN-T5.25 over the requested 13 June 2023 UTC window; 67 contain trades |
| [Hourly example](processed/kalshi_60m_example.csv) | 13 returned hourly candles for the same contract and requested window |

Intraday columns include the contract ticker, interval length in minutes, Unix candle-end timestamp, UTC and New York timestamps, YES trade price, YES bid, YES ask, volume and a `has_trade` flag. Prices are in dollars per $1 payout: 0.20 means 20 cents. A missing candle is not a zero price change. Candle intervals describe the sampling frequency, not continuous trading activity.

## Parquet tables

[`parquet/`](parquet/) holds all the project data in eight tables, built by `python src/build_parquet.py` from the raw and prepared files. Read one with `pd.read_parquet("data/parquet/etf_daily.parquet")`. Dates load as datetimes, and the intraday times keep their UTC and New York time zones. Values are unchanged from the source files, with one exception: both intraday tables stamp each bar or candle with its start time. Kalshi stamps candles with their end time, as the raw JSON and the minute and hourly CSVs still do, so the Parquet table subtracts `interval_minutes`.

| File | One row per | Contents |
| --- | --- | --- |
| `etf_daily.parquet` | date and ticker | IWM, SPY and QQQ open, high, low, close, `adj_close`, `volume` and cash `dividend` on the ex-date (0 otherwise), 1 December 2021 to 3 November 2026 |
| `etf_intraday.parquet` | ticker, bar size and bar start | IWM, SPY, QQQ, XLK, SHY and VIXY 1-minute, 5-minute and hourly Yahoo bars, including pre-market and after-hours trading: `interval_minutes`, `bar_start_utc`, `bar_start_et`, `session` (`pre`, `regular` or `post`), open, high, low, close, `volume` and `retrieved_at_utc`; see below |
| `market_daily.parquet` | date | FRED `DGS2`, `DGS10` and `VIXCLS` with the French `Mkt-RF`, `SMB`, `HML`, `RMW`, `CMA` and `RF` (percent). Full downloaded history from 1962; a series is blank on dates its source does not cover |
| `kalshi_daily.parquet` | date and meeting contract | The daily moments (`daily_volume`, `mean`, `median`, `mode`, `skewness`, `kurtosis`, `variance`) with outcome probabilities `prob_-0.25` to `prob_6.50`, in percent (each row sums to 100; blank outside a contract's range) |
| `kalshi_intraday_example.parquet` | candle | The minute and hourly examples together; `interval_minutes` tells them apart. Each candle is stamped with its start time, `bar_start_utc` and `bar_start_et`, like `etf_intraday` |
| `daily_eda_candidate.parquet` | candidate date | The preliminary daily project dataset above, with the same columns |
| `candidate_dates_audit.parquet` | candidate date | The original feasibility audit from `raw/candidate_dates.json` |
| `event_calendar.parquet` | date and event | FOMC decision and CPI release dates with their official source URL |

The parquet files replace no CSV: the CSVs and raw downloads stay as the citable sources.

QQQ (Invesco QQQ Trust, which tracks the Nasdaq-100) was added on 13 December 2026 from the same Yahoo Finance endpoint and date window as IWM and SPY. It is only in `etf_daily.parquet` and `raw/qqq_daily.json`; the daily project dataset and the report still use IWM and SPY only.

### Intraday ETF bars

XLK (technology sector), SHY (1–3 year Treasuries) and VIXY (short-term VIX futures) were added on 23 December 2026 for the hourly regression; their bars start on 23 December 2024. From that download on, the raw files also carry Yahoo's dividend dates.

Yahoo serves intraday history only for a window counted back from the download date: 1-minute bars for 30 days, 5-minute bars for 60 days and hourly bars for 730 days. The first download, on 14 December 2026, has 1-minute bars from 16 November 2026, 5-minute bars from 15 October 2026 and hourly bars from 16 December 2024. Only the hourly bars overlap the project period, from 16 December 2024 to 30 September 2026. Each `python src/download_data.py --yahoo-intraday` run is saved in its own `raw/etf_intraday/<date>/` folder, so running it again later extends the minute history instead of replacing it. Run `python src/build_parquet.py` afterwards to update the table. Where runs overlap, the table keeps the later download.

- Times are bar start times. Pre-market runs from 4:00 to 9:30 New York time and after-hours trading from 16:00 to 20:00. Hourly bars stop at session boundaries, so the 9:00 and 15:30 bars cover 30 minutes.
- CPI is released at 8:30, before the open, so the first equity reaction is in the pre-market bars.
- Yahoo reports zero volume for pre-market and after-hours bars. Their prices are real trades, but the volume is not.
- Highs and lows outside regular hours include stray trades far from the market. About 21% of hourly after-hours bars have a high or low more than 1% beyond their open and close, up to 29% away, against 0.6% of regular-session bars. A few closes are affected too: 26 of about 33,000 pre-market and after-hours 1-minute closes are more than 1% from the bars around them. Use closes, and check extended-hours prices against neighboring bars.
- A missing minute means Yahoo recorded no trade; it is not an unchanged price. IWM has fewer bars outside regular hours than SPY and QQQ.
- Prices are not adjusted for dividends. Use the `dividend` column of `etf_daily.parquet` for returns across an ex-dividend date.
- Yahoo has no 12:30 to 13:00 hourly bar on early-close days, and only one or two regular-session hourly bars on 30 January 2026. On about 99% of ticker-days, the last regular-session hourly close is within 0.1% of the daily close.

## Hourly regression panel

[`processed/hourly_panel.csv`](processed/hourly_panel.csv) is the input to [`notebooks/regression_hourly.ipynb`](../notebooks/regression_hourly.ipynb), built by `python src/build_hourly_panel.py`. Each row is one interval between consecutive regular-session hourly bar closes (10:30, 11:30, …, 15:30 and 16:00 New York time), from 23 December 2024 to 27 October 2026. The first interval of each day runs from the previous day's close to 10:30. FOMC decision days, and intervals around a bar missing from Yahoo, are left out. Every variable covers the same interval, so `timestamp_aligned` is True.

| Column | Meaning and unit |
| --- | --- |
| `date`, `interval_start_et`, `interval_end_et` | Trading date and the interval's endpoints, New York time |
| `opening_interval` | 1 for the interval from the previous close to 10:30 |
| `event`, `meeting_date`, `days_to_meeting` | The next FOMC meeting's Kalshi event, decision date and calendar days to it |
| `iwm_return_pct` … `vixy_return_pct` | Interval returns of IWM, SPY, XLK, SHY and VIXY in percent; on an ex-dividend date the opening interval adds the dividend back |
| `relative_return_pp`, `tech_relative_return_pp` | IWM minus SPY and XLK minus SPY, percentage points |
| `market_return_pct` | SPY return, percent |
| `yield2_change_bps` | 2-year yield change implied by SHY, −100 × SHY return / 1.9, in basis points |
| `kalshi_rate_start`, `kalshi_rate_end` | Expected rate for the next meeting at each endpoint, percent |
| `kalshi_easing_bps` | 100 × (start − end), basis points; positive is an easing revision |
| `cpi_day`, `cpi_release_interval` | 1 on a CPI release date; 1 for the interval containing the 8:30 release |
| `kalshi_cpi_interaction` | `kalshi_easing_bps × cpi_release_interval` |
| `kalshi_strikes`, `kalshi_max_spread_cents`, `kalshi_quote_age_minutes` | Quote audit at the interval end: strikes quoted; for strikes priced 5–95 cents, the widest bid–ask spread and the longest time since a quote changed |

The expected rate follows the source archive's bid–ask construction (Diercks, Katz and Wright): the midpoint of each strike's yes bid and ask at the bar close, a quote wider than 10 cents replaced by that strike's last narrower quote, monotone "middle-out" prices, bin probabilities from price differences, and the mean of the 25 bp target-range midpoints. Using last trades at UTC midnight instead, the same code reproduces the archive's daily expected rate.

`raw/kalshi_fed_candles/` holds one gzip-compressed JSON file per meeting from January 2025 to October 2026, downloaded on 23 December 2026 with `python src/download_data.py --kalshi-fed-candles`. Each file has every strike's hourly candles over the market's life and 1-minute candles from 15:00 on the previous decision day to the meeting. Kalshi sends a candle only when a price, quote or volume changes, so a missing candle means unchanged quotes.

## Source downloads and provenance

`raw/` contains the collected daily Kalshi moments and distributions, original IWM and SPY responses, FRED and French ZIP archives, and minute/hourly Kalshi API responses. The source daily collection was obtained on 4 November 2026; the intraday examples were downloaded on 19 November 2026. These are the existing snapshots used for the description, not a new update through today's date.

[`metadata/frozen_snapshot_manifest.json`](metadata/frozen_snapshot_manifest.json) gives source URLs, retrieval dates and hashes. [`metadata/included_data_manifest.json`](metadata/included_data_manifest.json) inventories the data files shipped in this repository. Source definitions and literature are in [the source list](../docs/sources.md); construction and remaining timing work are in [the methodology](../docs/methodology.md).
