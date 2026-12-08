# E-commerce purchase propensity

**Question:** If a team could review only 10% of sessions, would a model using information available at landing concentrate more purchases than a random sample?

This is an offline ranking case study on public UCI data. It uses Python, scikit-learn, and a SQLite cohort audit. It does not use Amazon data or claim an increase in sales.

## Run it

**Windows PowerShell (Python 3.12):** unzip, open PowerShell in this folder, and run:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe propensity.py
.\.venv\Scripts\python.exe -m unittest -v
```

On Linux/macOS, substitute `python3.12 -m venv .venv` and use `./.venv/bin/python`. The first run downloads the public UCI CSV to `data/` and checks the checksum. If network access is restricted, extract the CSV from [UCI's download](https://archive.ics.uci.edu/static/public/468/online+shoppers+purchasing+intention+dataset.zip), then pass `--data path/to/online_shoppers_intention.csv`. Use `--out path/to/folder` to keep the included reference results untouched.

- `results/metrics.json`: validation scores, holdout metrics, exact data hash, and features.
- `results/cohort_audit.csv`: cohort counts, selection rates, precision, and recall from `cohort_audit.sql`.

## Design

- Treat `Revenue` as a binary outcome, not a dollar amount. Use only browser, operating system, region, traffic type, visitor type, and weekend. These are plausible inputs at arrival, subject to verifying when the production system actually records them. Exclude `PageValues` because UCI defines it using transaction value; also exclude visit durations, page counts, and exit/bounce aggregates that cannot be safely reconstructed at arrival from this file.
- Fit on 7,056 sessions in the observed February–September months, select a model on 549 October sessions using average precision, refit on both, and score 4,725 November–December sessions once. The file has month labels but no dates or event times, so this is a month-blocked test, not row-level chronological validation. The one-hot encoder is fitted separately inside each training pipeline.
- Compare regularized logistic regression and shallow random forests on October. Evaluate the selected logistic regression against a constant-score/no-signal baseline on the holdout. Predefine a 10% review queue by rank and resolve ties with a fixed random seed. This is batch selection, not an online per-user threshold or a calibrated probability.

## Measured result

| Measure | November–December holdout |
|---|---:|
| Average precision | 0.266 vs 0.207 no-signal baseline |
| ROC AUC | 0.600 |
| Precision in top 10% | 29.0% (137 of 472), vs 20.7% prevalence |
| Recall in top 10% | 14.0% (137 of 976) |

October average precision was 0.247 for the selected logistic regression versus 0.233 for the best forest. In the holdout, a random review sample of 472 sessions would contain about 97.5 buyers **in expectation**; the model-ranked sample contained 137 **existing purchases**. The difference is not incremental sales.

The SQL audit shows that only 49 of 3,887 returning-visitor sessions entered the queue and only 10 of 757 returning buyers were captured (1.3% recall). November and December holdout prevalence also differed (25.4% vs 12.5%). These differences should be checked rather than assuming one pooled metric describes all visitors or months.

**Recommendation:** Do not use this model to target discounts or make an automatic customer-facing change. First validate the feature timestamps and coverage on a prospective sample. If ranking is useful for a manual review workflow, compare pooled versus cohort-specific review capacity and measure stability by month. Test an actual intervention with random assignment before claiming it improves conversion. The public study cannot identify causes or prove generalization to another store.

**Make it yours:** Run the pipeline, then add a returning-visitor quota defined on the October validation set. Evaluate the precision/coverage trade-off on a fresh test split before drawing conclusions. Explain why the dataset's `PageValues` field and a random row split would give a misleading impression for this use.

## Data attribution

Sakar, C. and Kastro, Y. (2018). *Online Shoppers Purchasing Intention Dataset*. UCI Machine Learning Repository. [DOI: 10.24432/C5F88Q](https://doi.org/10.24432/C5F88Q). Dataset under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The raw CSV is downloaded at run time, not redistributed in this bundle.
