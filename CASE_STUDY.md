# Can one review queue cover both visitor groups?

**Question:** If a team could review only 10% of sessions, would a model using information available at landing concentrate more purchases than a random sample?

This is an offline ranking case study on public UCI data. It uses Python, scikit-learn, and a SQLite cohort audit. It does not use Amazon data or claim an increase in sales.

See the [README](README.md) to run the study. The [metrics](results/metrics.json) record model evaluation and the input hash. The [SQL audit](results/cohort_audit.csv) breaks the original policy down by month, visitor type, and weekend. A local copy of the official CSV can be supplied with `--data`; use `--out` to write results elsewhere.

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

## Same budget, different coverage

This follow-up compares two rules on the same November–December sessions and scores. The first picks the 472 highest scores. The second allocates those same 472 slots in proportion to the number of returning versus other sessions, then picks the highest scores inside each group. The allocation does not use purchase outcomes; the comparison is retrospective, not a new independent test.

| Rule | Reviewed | Purchases found | Overall precision | Returning purchases found |
|---|---:|---:|---:|---:|
| Global ranking | 472 | 137 | 29.0% | 10 of 757 |
| Proportional slots | 472 | 118 | 25.0% | 86 of 757 |

The proportional rule finds 76 more returning buyers and 19 fewer buyers overall. If the review team's only goal is to find more existing purchases, the original ranking did better here. If returning-customer coverage is part of the goal, test the proportional rule on a new batch before adopting it. Neither rule shows that targeted discounts or outreach would increase sales; that would need a randomized experiment. See [the complete comparison](results/review_policy.csv).

## Data attribution

Sakar, C. and Kastro, Y. (2018). *Online Shoppers Purchasing Intention Dataset*. UCI Machine Learning Repository. [DOI: 10.24432/C5F88Q](https://doi.org/10.24432/C5F88Q). Dataset under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The raw CSV is downloaded at run time, not redistributed in this bundle.
