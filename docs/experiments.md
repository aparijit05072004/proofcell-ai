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
| EXP-4 RAG Replay | 210 questions: 180 on TAT-DQA test, 30 on synthetic test cases, 75 unanswerable | Hallucination rate -33.3 points [-40.0, -26.2], abstention accuracy +18.7 [+9.3, +28.0], but net benefit -1.9 per 100 questions | **H3 not supported** |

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

<a id="exp-4"></a>
**EXP-4** ([report](../reports/phase9_rag_replay_report.md), [every graded answer](../reports/metrics/exp4_rows.jsonl)). All arms use
Qwen2.5 7B and the same retrieval.

| | Single LLM | + exact calculation | + RAG Replay |
|---|---|---|---|
| Correct / wrong answers | 67 / 73 | 74 / 55 | 2 / 3 |
| Hallucination rate | 34.8% | 26.2% | 1.4% |
| Abstention accuracy, unanswerable questions | 81.3% | 85.3% | 100% |
| Answerable questions refused | 6.7% | 12.6% | 96.3% |
| Net benefit per 100 questions (correct +1, wrong -2) | -37.6 | -17.1 | -1.9 |

RAG Replay meets both conditions of the original rule and still fails, because it reaches them by refusing. The third condition, a
positive net benefit, was added before any test result was seen for exactly this case. What the experiment shows:

- **Structured output with exact calculation helps by itself.** It lowers the hallucination rate by 8.6 points [2.4, 15.7] with no
  measurable loss of correct answers. This is a secondary comparison without a rule fixed in advance.
- **The confidence cannot tell right from wrong well enough.** Its AUROC on dev was 0.60. Checking figures removes invented ones, but
  the typical error of this writer is a real figure from the wrong row, year or report section, and no check looks for that. On dev,
  only 61% of the drafts with verified figures were correct, less than the 67% that make an answer worthwhile.
- **Refusing was the cheaper choice.** At this cost ratio both other arms do more harm than good on financial reports. Verification
  withdrew 55 wrong and 69 correct answers.
- **For the construction documents it is too strict.** The single model answered all 15 synthetic questions correctly and refused all 15
  unanswerable ones, while RAG Replay withheld everything. These questions are simple and the sample is small, but it shows that one
  calibration dominated by financial reports does not fit both. This is why checked drafts are now shown to the reviewer as withheld.
- **The replays did not pay off.** No draft reached 0.80, so every question went through both replays and the median time doubled
  (101 s against 44 s).

The writer was chosen on 200 dev questions ([data](../reports/metrics/replay_writers.json)):

| Qwen2.5 | Answers | Correct | Unanswerable questions answered (of 70) | Highest possible confidence |
|---|---|---|---|---|
| 1.5B | 194 | 37 | 66 | 0.48 |
| 3B | 152 | 41 | 29 | 0.54 |
| 7B | 129 | 71 | 11 | 0.67 |

## Threats to validity

- The audit suite is synthetic and half of its cases are anomalous. Real audits see a few per cent, where precision would be lower.
- EXP-1 set A uses the same family of degradations that the denoiser learned to undo. FUNSD is the honest check.
- EXP-4 covers numeric questions and one 7B model. Its size reveals large effects only, and a stronger writer may change the verdict.
- The rules that compare an operation with the question were written after errors in live and dev runs, before any test result was seen.
- Unanswerable questions are paired with a report by embedding search. On different CPUs one of 210 pairs came out differently. The
  report uses the 210 questions that its final job selected.

## Tracking

Runs, parameters and metrics are in MLflow. The numbers used in documents come from `reports/metrics/*.json`, and the paper reads them
from there: `python -m proofcell.eval.paper_numbers` fails if the text uses a number that was not measured.
