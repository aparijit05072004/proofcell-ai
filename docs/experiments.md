# Experiments (Phase 12)

Four controlled experiments, one per research question. Hypotheses and acceptance rules were fixed in
[research_hypotheses.md](phase0/research_hypotheses.md) before the test split was used. Thresholds, weights and defaults come from
training, validation or dev data. Intervals are 95% bootstrap intervals over whole vendors or reports (pages in EXP-1), because items
from one source are not independent.

| Experiment | Test data | Decisive result | Verdict |
|---|---|---|---|
| EXP-1 SSL-DAE and OCR | 34 synthetic scans, 50 FUNSD forms | Character error rate against thresholding: -0.010 [-0.027, +0.006] | **H1 not supported** |
| EXP-2 hybrid retrieval | TAT-DQA test, 277 reports, 1,640 questions | Recall@5 +0.040 [+0.000, +0.079], MRR +0.058 [+0.027, +0.091] | **H2 supported**, recall narrowly |
| EXP-3 anomaly detection | 75 cases of 15 unseen vendors | F1 +0.203 [+0.098, +0.317], McNemar p = 0.007 | **H4 supported** |
| EXP-4 RAG Replay | TAT-DQA test, synthetic test cases, unanswerable questions | <!--EXP4-->running on GitHub Actions | <!--EXP4V-->pending |

A safety check without a baseline (H5, Phase 3): on 200 degraded scans the audit made the same decision as on the digital original in
89% of the cases, abstained in 8%, and never made an unsafe one.

## What we learned

**EXP-1** ([report](../reports/phase4_ssl_dae_report.md)). SSL-DAE reads far more figures than thresholding (numeric recall 97.6% against
84.4%), but the character error rate, the metric named in H1, does not differ reliably. The more useful finding is that thresholding
hurts a modern OCR engine. Against no pre-processing, SSL-DAE gains 6.7 points on synthetic scans and nothing on real forms, so it is off
by default.

**EXP-2** ([report](../reports/phase6_retrieval_report.md)). The proposed pipeline wins, but not because of its most expensive part. BM25
alone is the best condition (Recall@5 0.560). The cross-encoder adds nothing measurable at about 200 times the latency, so it ships
switched off ([ADR-0009](adr/0009-rrf-without-reranker-by-default.md)). If the report is already known, plain fixed windows are better
(0.999 against 0.880).

**EXP-3** ([report](../reports/phase5_anomaly_report.md)). Rules never raise a false alarm but reach only 61% recall, because rate and
quantity spikes are consistent on paper. XGBoost finds 97% with a false-positive rate of 5%. Isolation Forest flags almost half of the
clean invoices.

<!--EXP4TEXT-->

## Threats to validity

- The audit suite is synthetic and half of its cases are anomalous. Real audits see a few per cent, where precision would be lower.
- EXP-1 set A uses the same family of degradations that the denoiser learned to undo. FUNSD is the honest check.
- EXP-4 covers numeric questions and a 1.5B model. Its size reveals large effects only.

## Tracking

Runs, parameters and metrics are in MLflow. The numbers used in documents come from `reports/metrics/*.json`, and the paper reads them
from there: `python -m proofcell.eval.paper_numbers` fails if the text uses a number that was not measured.
