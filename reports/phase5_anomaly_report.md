# Phase 5 - Anomaly detection report (EXP-3)

Generated 2026-12-25T08:43:03+00:00 by `proofcell anomaly train` - every number below is computed, not typed.

Test split: 75 cases (36 anomalous) from vendors never seen in training. Rule engine outcomes on test: {'MATCH': 53, 'REVIEW': 22}.

## Test-split comparison

| Method | Precision | Recall | F1 | PR-AUC | FPR |
|---|---|---|---|---|---|
| rules | 1.000 | 0.611 | 0.759 | 0.798 | 0.000 |
| iforest | 0.587 | 0.750 | 0.659 | 0.656 | 0.487 |
| xgboost | 0.946 | 0.972 | 0.959 | 0.993 | 0.051 |
| rules+iforest | 0.673 | 0.972 | 0.795 | 0.952 | 0.436 |
| rules+xgboost | 0.946 | 0.972 | 0.959 | 0.995 | 0.051 |

## Recall by anomaly category (test)

| Method | calculation_discrepancy | documentation_issue | suspected_anomaly |
|---|---|---|---|
| rules | 1.00 | 1.00 | 0.00 |
| iforest | 0.59 | 0.60 | 1.00 |
| xgboost | 1.00 | 1.00 | 0.93 |
| rules+iforest | 1.00 | 1.00 | 0.93 |
| rules+xgboost | 1.00 | 1.00 | 0.93 |

## Significance (rules+xgboost vs rules-only, test split)

- F1 gain: +0.203, 95% vendor-cluster bootstrap CI [+0.098, +0.317]
- PR-AUC gain: +0.196, 95% CI [+0.122, +0.296]
- McNemar exact: hybrid-only correct 13, rules-only correct 2, p = 0.007385

## Vendor-grouped 5-fold CV over all 500 cases (out-of-fold PR-AUC)

| Method | PR-AUC |
|---|---|
| rules | 0.820 |
| iforest | 0.697 |
| xgboost | 0.994 |
| rules+iforest | 0.956 |
| rules+xgboost | 0.996 |

## SHAP explanations

![global](figures/shap_summary_test.png)

- **PC-0001 (anchor)** - P(anomaly) = 0.9408; top drivers: `amount_ratio=1.2` (78%), `duplicate_id_seen=0.0` (4%), `limit_ratio=0.48` (4%)
- **PC-0068 (rate_spike)** - P(anomaly) = 0.8028; top drivers: `market_rate_ratio_max=1.4704` (41%), `billed_market_ratio_max=1.4704` (20%), `amount_ratio=1.0` (16%)
- **PC-0204 (quantity_spike)** - P(anomaly) = 0.8148; top drivers: `qty_zscore_max=3.1671` (58%), `amount_ratio=1.0` (17%), `duplicate_id_seen=0.0` (6%)
- **PC-0067 (near_threshold)** - P(anomaly) = 0.6493; top drivers: `is_near_threshold=1.0` (38%), `amount_ratio=1.0` (16%), `vendor_zscore=-0.739` (9%)

![pr](figures/exp3_pr_curves.png)

## Reading these results honestly

- The suite is synthetic and balanced (50% positives); real audits have <5% anomalies, so precision here is optimistic. PR-AUC and per-category recall are the more transferable numbers.
- Rules are exact for calculation and documentation issues by construction. The ML layer's job is the `suspected_anomaly` category (behavioural patterns with internally consistent arithmetic).
- The test split holds 15 vendors; confidence intervals are wide. Treat the grouped CV as the stabler estimate.
- ML flags are 'suspected anomaly - human review', never a confirmed finding.
