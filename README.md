# Kalshi rate expectations and relative equity returns

A STAT GU4205/GR5205 linear regression project. We ask whether changes in Kalshi's expected Fed rate add information about relative equity returns — for **small-cap stocks (`IWM` vs. `SPY`)** and **technology stocks (`XLK` vs. `SPY`)** — beyond conventional market measures, and whether the association differs on CPI release days.

**[Read the Final Project Report (PDF)](reports/final_project_report.pdf)** | **[Project Description (PDF)](reports/project_description.pdf)** *(earlier draft: [Markdown](reports/project_description.md) / [Word](reports/project_description.docx))* | **[Tech sector analysis (`chirag/`)](chirag/explanation/work_done_document.md)**.

The description includes the research question, collected-data description, descriptive statistics, four commented plots, four nested models and objectives. Figure 3 shows three dimensions: meeting horizon, revision magnitude and trading volume.

## Get the data without running code

The collected data is included in this repository. Open a file below and use **Download raw file**, or choose **Code → Download ZIP** to get the whole project. No API calls or command-line downloads are needed to use this snapshot.

| File | Contents |
| --- | --- |
| [Daily project dataset](data/processed/daily_eda_candidate.csv) | 1,143 candidate dates with returns, Kalshi revisions, conventional controls, CPI indicators and meeting identifiers |
| [IWM and SPY adjusted prices](data/processed/etf_adjusted_prices.csv) | Daily adjusted prices used for the equity performance plot |
| [Treasury yields and VIX](data/processed/treasury_vix_daily.csv) | DGS2, DGS10 and VIXCLS in a regular CSV |
| [Daily equity factors](data/processed/equity_factors_daily.csv) | Market, size, value, profitability, investment and risk-free series in a regular CSV |
| [Kalshi minute example](data/processed/kalshi_1m_example.csv) | June 2023 contract candles, trade prices, bid/ask prices, volume and timestamps |
| [Kalshi hourly example](data/processed/kalshi_60m_example.csv) | The same contract at hourly frequency |
| [Full collected Kalshi daily expectations](data/raw/daily_moments_fed_levels.csv) | 7,657 source date-and-meeting observations |
| [Full collected Kalshi daily distributions](data/raw/daily_distributions_fed_levels.csv) | Source distributions across potential rate outcomes |
| [Hourly regression panel](data/processed/hourly_panel.csv) | IWM, SPY and XLK returns with Kalshi revisions, SHY and VIXY over the same hourly intervals, December 2024 to October 2026 |
| [All data as Parquet](data/parquet/) | Eight tables, including IWM, SPY and QQQ (Nasdaq-100) daily prices, and 1-minute, 5-minute and hourly bars for those and XLK, SHY and VIXY; see the data guide |

See the [data guide and column definitions](data/README.md). The minute and hourly files are verified examples for one contract and one requested day, not a full intraday history of every Fed contract. The full-period daily dataset uses UTC Kalshi readings; [`daily_synchronized.csv`](data/processed/daily_synchronized.csv) reads Kalshi at the equity close from December 2024.

## Current data

The frozen daily collection was obtained on 4 November 2026. Its preliminary overlap contains **1,143 candidate dates, 40 Fed meeting targets and 54 CPI days**, from 2 December 2021 through 30 September 2026. Direct API downloads on 19 November 2026 also confirmed minute and hourly access for a June 2023 Fed contract.

The mean absolute source rate revision is **2.18 basis points on CPI days versus 0.90 on other days**. The source Kalshi archive uses UTC daily data (`timestamp_aligned=False`) rather than synchronized 16:00 ET equity closes, so daily-panel regressions are interpreted as observational associations with this timing caveat explicitly noted. Completed technology-sector (`XLK - SPY`) descriptive statistics, Models 1–4 OLS results, diagnostics, and MSPR validation are in [`chirag/`](chirag/explanation/work_done_document.md).

## Regression notebooks

| Notebook | Outcome | Sample |
| --- | --- | --- |
| [Tech sector, daily](notebooks/regression_tech_daily.ipynb) | XLK − SPY | Chirag's 1,143-day panel; reproduces his results tables |
| [Small cap, daily](notebooks/regression_small_cap_daily.ipynb) | IWM − SPY | The same 1,143 days |
| [Hourly](notebooks/regression_hourly.ipynb) | IWM − SPY and XLK − SPY | Hourly intervals from December 2024 to October 2026, with Kalshi read at the same timestamps as the ETF prices |

Each notebook runs the four models below, General Linear F-tests, the eta + lambda test, model selection, diagnostics and chronological MSPR validation with the shared [`src/regression_analysis.py`](src/regression_analysis.py).

## Four models

Let $Y$ be the adjusted `IWM` return minus the adjusted `SPY` return (or `XLK` minus `SPY` for the tech-sector extension); $M$ the market excess return; $T$ the change in the 2-year Treasury yield; $V$ the change in VIX; $C$ a Kalshi easing revision; and $D$ the CPI-day indicator.

| Model | Added term | Question |
| --- | --- | --- |
| 1 | M, T and V | What do conventional market measures explain? |
| 2 | C | Does Kalshi add explanatory information? |
| 3 | D | Does the average relative return differ on CPI days? |
| 4 | C × D | Does the Kalshi slope differ on CPI days? |

In model 4 the Kalshi slope is eta on other days and eta + lambda on CPI days. This is a same-day observational study. It is not a causal policy experiment or a next-day trading forecast. Financial-constraint research motivates the size comparison; the design does not directly identify a borrowing-cost mechanism.

See [the methodology](docs/methodology.md) for units, formulas, timing rules, tests, robustness checks and how intraday data enters the project. [Sources](docs/sources.md) lists the data and literature.

## Figures

![IWM and SPY adjusted price indices](reports/figures/01_equity_performance.png)

![Kalshi repricing on CPI days](reports/figures/02_cpi_repricing.png)

![Three dimensions using meeting horizon revisions and volume](reports/figures/03_horizon_volume_repricing.png)

![Actual minute-level CPI example](reports/figures/04_minute_cpi_example.png)

## Repository layout

```text
chirag/                 Tech-sector (XLK / QQQ) data, code, results & work done document
config/                 Team details and official announcement calendar
data/raw/               Collected source files included in the repository
data/processed/         Ready-to-open CSVs and intraday examples
data/parquet/           All the data consolidated into eight Parquet tables
data/metadata/          Source URLs, frozen-file hashes and sample counts
docs/                   Methodology and references
notebooks/              Data tour (explore_data.ipynb) and the three regression notebooks
reports/                Word and Markdown project description
reports/figures/         Four final plots
reports/tables/          Descriptive statistics and comparison tables
src/                    Download, preparation, EDA and report scripts
tests/                  Timing and endpoint safeguards
```

The repository includes the frozen source files, processed CSVs, provenance, download code, summary tables and figures. Downloading the project also downloads these data files.

## Reproduce

To use the CSVs, just download them or the repository ZIP. To rebuild the tables and report from the included data, use Python 3.12 or later. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python src/prepare_data.py
python src/build_parquet.py
python src/build_hourly_panel.py
python src/descriptive_analysis.py
python src/build_description.py
python -m unittest discover -s tests -v
```

`python src/download_data.py` is optional and only needed to fetch the inputs again. It uses public HTTP endpoints and needs no API key for the included examples. Source files can be updated or revised, so a later run need not be byte-identical to the frozen collection. Compare [`frozen_snapshot_manifest.json`](data/metadata/frozen_snapshot_manifest.json) and [`sample_summary.json`](data/metadata/sample_summary.json) before changing the reported numbers.

To fetch one daily source without replacing the others, name it with `--only`; for example, `python src/download_data.py --only qqq_daily.json` downloads the QQQ (Nasdaq-100 ETF) prices. To add the latest Yahoo 1-minute, 5-minute and hourly bars for IWM, SPY, QQQ, XLK, SHY and VIXY, run `python src/download_data.py --yahoo-intraday`, then `python src/build_parquet.py` to add them to the Parquet table; each run is saved in a new dated folder, so earlier downloads are kept. `python src/download_data.py --kalshi-fed-candles` downloads the Kalshi Fed-rate candles behind the hourly panel. To download only the minute and hourly example, run `python src/download_data.py --intraday-only`. Candle requests are divided into windows below the API's 5,000-period limit. The script reads the current historical cutoff to select the correct endpoint.

To build the daily panel with Kalshi read at the equity close (December 2024 onwards), run the four models on it and repeat the robustness checks:

```bash
python src/build_aligned_daily.py
python src/fit_models.py
python src/robustness.py
```

Results are summarised in [docs/robustness_results.md](docs/robustness_results.md).
