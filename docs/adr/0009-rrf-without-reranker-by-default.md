# ADR-0009: Reciprocal rank fusion without the cross-encoder by default

* **Status:** accepted
* **Context:** The blueprint's retrieval chain ends with a cross-encoder. On 150 TAT-DQA **dev** questions (2026-12-26) reranking gave Recall@5 0.450 against 0.473 for plain RRF and MRR 0.356 against 0.359, and added about 1.2 s per question on the development CPU. The int8 export was slower still (3.9 s), because the CPU gains nothing from it here.
* **Decision:** `rag.mode: rrf` is the application default. The reranker stays available (`rag.mode: rerank`), and EXP-2 still evaluates it as the pre-registered proposed method on the test split.
* **Consequences:**
  * (+) Retrieval takes milliseconds, which matters because a replay searches up to three times.
  * (−) The application does not run the exact chain of the blueprint. The deviation rests on a measurement and can be reversed with one setting.
* **Update after EXP-2 (test):** the result held. Reranking changed Recall@5 by −0.018 (95% CI −0.040 to +0.006) and MRR by +0.003 (−0.015 to +0.022). BM25 alone scored highest across the whole corpus. This was seen only on test, so it does not change the default; it is a hypothesis for the next dev study.
