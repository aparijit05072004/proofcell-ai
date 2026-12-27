# Research questions, hypotheses and experimental design (Phase 0)

All experiments use the **vendor-grouped** split of the synthetic suite (70 / 15 / 15 % of vendors), so no vendor's documents appear in more than one split. Anything tuned is tuned on validation; test is touched once, by the final evaluation script.

RQ1-RQ3 carry the blueprint's numbering. RQ4 (EXP-3) and RQ5 are additions of this project.

## RQ1: Does self-supervised denoising help OCR on degraded financial documents? (EXP-1, Phase 4)

**H1.** OCR on SSL-DAE-enhanced scans has a lower character error rate than OCR on thresholded scans (the classical baseline).

* **Model:** a convolutional denoising autoencoder (U-Net skips, residual output, latent z ∈ R²⁵⁶). It is trained only on self-generated corruptions (masking 15–25 % of blocks, noise, blur, shading, JPEG) of unlabelled pages: DocLayNet train pages plus synthetic pages of train-split vendors.
* **Conditions:** `none` (deskew + rule removal) · `threshold` (median blur + adaptive Gaussian) · `ssl_dae`.
* **Test sets:** (A) synthetic test-vendor invoice scans, with ground truth from the PDF text layer and OCR boxes mapped back through the inverse degradation affine; (B) FUNSD test forms (real scans, out of distribution).
* **Metrics:** CER, WER, numeric-token recall (A), word-level F1 (B), plus end-to-end field accuracy and rule-decision agreement (A).
* **Statistics:** paired, page-level bootstrap 95 % CI of the difference, and the Wilcoxon signed-rank test. H1 is accepted only if the whole CI lies on the improving side.
  * *Amendment (2026-12-25, after the first EXP-1 run):* the report also flags any metric where the CI and Wilcoxon disagree (the bootstrap tests the pooled rate, Wilcoxon the per-page rates). The pre-registered CI rule above stays the acceptance criterion; the stricter reading is reported next to it, never instead of it.
* **Threat to validity:** set A uses the same family of degradations the model was trained to undo, so it is optimistic. Set B is the honest check.

## RQ2: Does structure-aware hybrid retrieval beat fixed-size dense retrieval? (EXP-2, Phase 6)

**H2.** Structure-aware chunking with BM25 + dense fusion (RRF) and cross-encoder reranking has a higher Recall@5 and MRR than fixed-size, dense-only retrieval on TAT-DQA questions.

* **Conditions (cumulative):** fixed + dense (baseline) · structure + dense · structure + BM25 · structure + RRF · structure + RRF + rerank (proposed).
* **Metrics:** Recall@5, MRR, NDCG@5, context precision, latency. Relevance is judged from the gold evidence blocks of the dataset, never from the answer text alone.
* **Statistics:** bootstrap over documents (questions about one report are not independent), 95 % CI of the paired difference. H2 is accepted only if both Recall@5 and MRR intervals lie above zero.

## RQ3: Does RAG Replay reduce unsupported claims? (EXP-4, Phase 9)

**H3.** Claim decomposition, NLI verification, deterministic arithmetic and trace-driven replay lower the hallucination rate and raise abstention accuracy compared with single-pass RAG.

* **Metrics:** hallucination rate (answers asserted but wrong or unsupported), abstention accuracy on unanswerable questions, numerical exact match, latency.
* **Statistics:** paired bootstrap CI and exact McNemar test. H3 is accepted only if, against the single LLM, the 95 % CI of the hallucination-rate difference lies below zero and that of the abstention-accuracy difference above zero (rule fixed on 2026-12-26, before the test run).
  * *Amendment (2026-12-26, before any test result was seen; an aborted run may have answered a few test questions, and its output was discarded unread):* H3 also requires a positive net benefit (correct +1, wrong -2, abstention 0). The first calibration, with a 1.5B writer, showed that a system that refuses every question would have passed the original rule. The amendment only makes acceptance harder.
* **Writer:** the local model is chosen on dev among sizes that run without a GPU. Its dev calibration belongs to it.
* **Result (2026-12-27):** not supported. Both differences point the right way (hallucination rate -33.3 points [-40.0, -26.2], abstention accuracy +18.7 [+9.3, +28.0]), but the net benefit is negative (-1.9 per 100 questions), because 96 % of the answerable questions were refused. See [experiments.md](../experiments.md#exp-4).
* **Fixed in advance:** confidence is fitted on dev only. The release threshold follows from a stated cost (a wrong figure costs twice what a correct one earns), not from tuning.

## RQ3b: Do independent derivations make RAG Replay useful? (EXP-5, follow-up of EXP-4)

The work on EXP-4 showed why a single draft cannot be verified by itself: on its dev questions, only 67 of 109 drafts whose figures
passed every check were correct. The writer mostly takes a real figure from the wrong row, column or year. There are many ways to be wrong and one way to be right, so independent derivations
should agree on right figures more often than on wrong ones.

**H3b.** Releasing an answer only if independent derivations of the same question confirm its figure lowers the hallucination rate,
raises abstention accuracy and still answers enough questions to be worth using, compared with the single LLM.

Written on 2026-12-27, while the dev answers were still being collected and before any candidate had been compared:

* **Derivations:** draft (greedy), four samples at temperature 0.7, one from whole pages, one by a model of another family (Llama 3.1 8B),
  and the free-text answer of the baseline. A self-check probability is recorded as well.
* **Data:** reports of the TAT-DQA *train* split, from which no earlier experiment took questions, plus synthetic cases. Dev has 490 questions from
  96 companies and 40 synthetic cases (corrected; the first version said 112 companies, which is the pool they were drawn from), test is planned with 480 from 60 other companies. The rules on operation wording had been checked on train questions earlier
  (wording only, no answers), which is the one known contact with this split.
* **Choice of the method, on dev only:** 9 feature sets, each for the draft and for the majority answer, compared by the grouped cross-validated net
  benefit. Among all candidates within one point per 100 questions of the best, the one with the fewest model calls wins
  (`src/proofcell/eval/exp5_result.py`). The release threshold stays at 2/3, as in EXP-4.
* **Acceptance on test:** H3b is accepted only if all three 95 % intervals (bootstrap over companies) are on the right side: the hallucination-rate
  difference to the single LLM below zero, the abstention-accuracy difference above zero, **and the net benefit itself above zero**. The last
  condition is stricter than in EXP-4, where a positive mean was enough.
* **One test run.** The test split is collected after the method is frozen in `reports/metrics/exp5_dev.json`. If machines fail, only the
  missing answers are collected; given answers are never replaced, and nothing is graded until every question is answered.
* **Added later on 2026-12-27, with 471 of 490 dev questions complete and still no candidate compared:** on some questions a model never writes a
  usable reply (it repeats one token until the server stops it, or breaks the JSON schema twice). Such a derivation now counts as "no answer", as in the
  audit graph, for every method and for the single LLM alike. Leaving these questions out would favour the models. A crashed machine is still a
  missing answer and is asked again.
* **Frozen method, before the test collection was started** (`reports/metrics/exp5_dev.json`): the majority answer of all derivations, released if
  0.7409 x "second model agrees" + 1.2130 x "page draft agrees" + 2.8815 x "share of agreeing samples" + 0.0009 - 2.8869 gives a probability of at
  least 2/3 and the released draft passes the deterministic checks of figures and citations. Best candidate on dev: net benefit 0.180
  (cross-validated). Chosen by the rule: 0.171, with one feature group fewer and no self-check call.

## RQ4: Can learned detectors find anomalies that deterministic rules cannot? (EXP-3, Phase 5)

**H4.** A hybrid detector (rules OR XGBoost) achieves a higher test F1 and PR-AUC than rules alone, without losing the rules' recall on calculation discrepancies.

* **Why rules are not enough by construction:** the suite contains *behavioural* anomalies whose documents are internally consistent: a rate spike against the vendor's own history, a quantity spike, an invoice priced just under an approval limit. No arithmetic check can fail on these.
* **Features (19):** no label proxies. Comparisons are against the vendor's ERP history and the market median, plus ratios against approval limits. A unit test asserts that no label/identity column is a feature.
* **Models:** Isolation Forest (unsupervised, fitted on clean training cases only), XGBoost (`scale_pos_weight`, early stopping on validation), and both hybridised with the rule flag. Thresholds are picked on validation.
* **Metrics:** precision, recall, F1, PR-AUC, FPR, and recall per category/scenario.
* **Statistics:** vendor-cluster bootstrap CI of the F1 and PR-AUC gains, an exact McNemar test on paired decisions, and 5-fold GroupKFold CV over all 500 cases.

## RQ5: Can an evidence-first auditor stay safe on noisy scans? (Phase 3)

**H5.** With dual-reader verification and a completeness check, the rule engine makes **zero unsafe decisions** on degraded scans. Unsafe means a MATCH↔REVIEW flip compared with the born-digital invoice. The price is a bounded abstention rate.

* **Mechanism:** every numeric OCR line is re-read by an independent recogniser (en_PP-OCRv3). A failed check is asserted only if its values agree between the readers, its row is internally consistent, and the invoice's S.No sequence is complete. Otherwise the case ABSTAINs and names the value and location to check.
* **Measure:** over 200 scans, the agreement with digital decisions split into identical / same status / safe ABSTAIN / false alarm / missed discrepancy.

## Baselines summary

| Question | Baseline | Proposed |
|---|---|---|
| RQ1 | adaptive thresholding | SSL-DAE enhancement |
| RQ2 | fixed-size chunks, dense-only retrieval | structure-aware chunks, BM25 + dense (RRF) + cross-encoder |
| RQ3 | single-pass RAG | claim check + Decimal re-verification + RAG Replay |
| RQ4 | deterministic rules | rules + XGBoost (also rules + Isolation Forest) |
| RQ5 | single-reader OCR into rules | dual-reader + completeness gate |

Results and verdicts: [experiments.md](../experiments.md).
