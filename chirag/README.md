# Chirag's Section — Technology Sector Analysis (STAT GU4205/GR5205)

**Author:** Chirag Mahaveer Chivate (`cc5556`)  
**Main Written Report / Findings:** [`explanation/work_done_document.md`](explanation/work_done_document.md)

---

## Folder Structure

```text
chirag/
├── README.md                          # This guide
├── explanation/
│   └── work_done_document.md          # Complete write-up: overview, data/timestamp check, Models 1–4, diagnostics, MSPR & conclusion
├── code/
│   └── tech_analysis.py               # Single self-contained script reproducing every table & figure
├── data/
│   ├── raw/                           # Frozen repo inputs + xlk_daily.json (Yahoo Finance, same window as IWM/SPY/QQQ)
│   └── processed/
│       ├── tech_daily_panel.csv       # Final 1,143-day matched panel (XLK, QQQ, SPY, IWM, Kalshi, controls, FF factors)
│       └── etf_adjusted_prices_with_tech.csv
└── results/
    ├── tables/                        # All numbered CSV/JSON/TXT outputs (00 through 09 + OLS summaries)
    └── figures/                       # 5 labeled, 200-DPI PNG figures ready for report & appendix
```

## How to Reproduce Everything

From inside `chirag/`:

```bash
python3 code/tech_analysis.py
```
