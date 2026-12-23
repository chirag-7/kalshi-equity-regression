# Robustness results

Full tables: [`robust_inference.csv`](../reports/tables/robust_inference.csv), [`autocorrelation.csv`](../reports/tables/autocorrelation.csv), [`sensitivity.csv`](../reports/tables/sensitivity.csv).

## Samples

| Sample | N | Period | Kalshi read at |
| --- | --- | --- | --- |
| Daily, full | 1,143 | Dec 2021 to Sep 2026 | UTC midnight |
| Daily, aligned | 423 (20 CPI days, 15 meetings) | Dec 2024 to Sep 2026 | equity close |
| Hourly | 3,108 (21 CPI intervals) | Dec 2024 to Oct 2026 | bar close |

The aligned panel has the same returns and controls as the full daily panel. Quote flags were fixed before any regression was run on it: widest spread at most 10 cents (2 of 425 dates fail); strict version at most 5 cents and quotes at most 60 minutes old (403 dates).

## Kalshi slope (Model 2, percentage points per bp)

| Sample | Outcome | Slope | Classical p | HC3 p | Clustered p | HAC p |
| --- | --- | --- | --- | --- | --- | --- |
| Daily, full | IWM-SPY | 0.008 | 0.55 | 0.60 | 0.59 | 0.61 |
| Daily, full | XLK-SPY | -0.011 | 0.39 | 0.38 | 0.48 | 0.40 |
| Daily, aligned dates, UTC Kalshi | IWM-SPY | 0.059 | 0.02 | 0.08 | 0.08 | 0.06 |
| Daily, aligned | IWM-SPY | 0.045 | 0.09 | 0.21 | 0.25 | 0.18 |
| Daily, aligned | XLK-SPY | 0.015 | 0.64 | 0.64 | 0.59 | 0.66 |

Aligning the timestamps does not strengthen the daily association.

## CPI days

- **Tech mean shift, full daily sample (Model 3):** 0.20 pp; p = 0.03 classical, 0.03 HC3, 0.05 clustered, 0.03 HAC. With added factors, p ranges up to 0.09.
- **Tech mean shift, aligned:** 0.33 pp; p = 0.07 classical, 0.06 HC3, 0.11 clustered.
- **Tech CPI-day slope, aligned (Model 4):** 0.107; p = 0.21 classical, 0.09 HC3, 0.01 clustered and HAC. It rests on 20 CPI days, most with revisions under 2 bp. Leaving out one CPI day at a time keeps it between 0.08 and 0.14, with HC3 p from 0.07 to 0.26. Treat as exploratory.

## Autocorrelation

Durbin-Watson is between 1.97 and 2.13 in every case. Breusch-Godfrey rejects at 5% for XLK-SPY in the aligned-date samples (p = 0.045) and hourly (p = 0.003); the Newey-West column covers this.

## Sensitivity

Adding SMB, HML, RMW, CMA (one at a time and together) or the change in the 10y-2y slope, and applying the strict quote filter, leaves the Kalshi slope in Model 2 insignificant at 5% under HC3 and clustered errors in the daily samples. Credit spreads were not tested (no series in the collection).

Many hypotheses are tested here and no multiple-testing adjustment is made, so isolated small p-values should not be read as findings.
