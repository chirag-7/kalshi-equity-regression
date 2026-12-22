# Chirag's Section — Technology Sector Analysis (STAT GU4205/GR5205)

**Author:** Chirag Mahaveer Chivate (`cc5556`)  
**Work Done Document:** [`explanation/work_done_document.md`](explanation/work_done_document.md)

---

## Folder Structure

```text
chirag/
├── README.md                          # This guide
├── explanation/
│   └── work_done_document.md          # Direct write-up: overview, data/timestamp check, Models 1–4, diagnostics (with Q-Q plot), MSPR & conclusion
├── code/
│   └── tech_analysis.py               # Self-contained STAT GU4205/GR5205 OLS script reproducing every table & figure
├── data/
│   ├── raw/                           # Frozen repo inputs + xlk_daily.json (Yahoo Finance, same window as IWM/SPY)
│   └── processed/
│       ├── tech_daily_panel.csv       # Final 1,143-day matched panel (XLK, SPY, IWM, Kalshi, controls)
│       └── etf_adjusted_prices_with_tech.csv
└── results/
    ├── tables/                        # Numbered CSV/JSON outputs (00–08) + full OLS summaries (ols_summary_model_1..4.txt)
    └── figures/                       # 4 labeled, 200-DPI PNG figures (including 2×2 diagnostics with Normal Q-Q plot)
```

## How to Reproduce

From inside `chirag/`:

```bash
python3 code/tech_analysis.py
```
