# ProofCell AI: Software Requirements Specification (Phase 0)

**Version** 0.5 (covers Phases 0–5) · **Status** implemented and validated for Phases 0–5 · **Owner** project author

## 1. Purpose

ProofCell AI audits construction and public-works payment claims. It reads a **work order** (approved items and rates), a **measurement book** (quantities actually measured on site), optional **rate-revision supplements** and the contractor's **invoice**. It then decides whether the claimed amount is supported by the evidence.

Every conclusion must point to the exact place it came from: a page and bounding box in a PDF or scan, or a worksheet cell in a spreadsheet. A conclusion that cannot be supported is not made. In that case the system abstains and says what evidence is missing.

## 2. Users and use

| User | Need |
|---|---|
| Audit / accounts officer | A fast, explainable first pass over each claim: MATCH, REVIEW (with reasons) or ABSTAIN (with what is missing) |
| Internal auditor | A traceable calculation for every flagged rupee, so the finding can be independently re-checked |
| Data scientist (this project) | Reproducible pipelines, leakage-free evaluation, measurable hypotheses |

ProofCell **never authorises payment**. A MATCH only means "consistent under these rules".

## 3. Functional requirements (Phases 0–5)

| ID | Requirement | Implemented in | Verified by |
|---|---|---|---|
| FR-1 | Ingest digital PDF, scanned PDF/image, XLSX, CSV, DOCX and SQLite into one canonical schema | `ingestion/pipeline.py` | `tests/unit/test_ingestion.py`, Phase 3 report §1 |
| FR-2 | Every extracted block/cell carries provenance: page + normalised bbox, or sheet!cell | `ingestion/schema.py` (validator rejects blocks without it) | Phase 3 report: 100% located |
| FR-3 | Stable document identity (UUID5 of logical path), versioning on byte change, SHA-256 duplicate detection | `ingestion/registry.py` | unit test + Phase 3 report |
| FR-4 | Scanned pages: deskew with invertible transform; boxes reported on the **original** scan | `ingestion/preprocess.py`, `scanned.py` | unit test (round-trip) |
| FR-5 | OCR on CPU without paid services | PP-OCRv4 ONNX on OpenVINO (`ingestion/ocr.py`) | Phase 3 report §2 |
| FR-6 | Three-way match WO ↔ MB ↔ invoice with Decimal arithmetic and a full calculation trace | `anomaly/rules.py`, `core/money.py` | unit + integration tests |
| FR-7 | Conditional evidence: a referenced rate revision must be supplied; unreferenced supplements are flagged | `anomaly/rules.py` | PC-0002 (MATCH), missing_supplement scenario |
| FR-8 | Duplicate-invoice detection across the audited stream | `anomaly/rules.py` | PC-0003 |
| FR-9 | Abstain, never guess, when evidence is missing, unreadable, contradictory, or (on scans) unconfirmed | `RuleAuditor` evidence-integrity gate | Phase 3 report §3: 0 false alarms |
| FR-10 | Self-supervised scan enhancement model trained without labels, exported to ONNX | `ssl/*` | Phase 4 report |
| FR-11 | ML anomaly detection for behavioural anomalies rules cannot see (rate spikes, quantity spikes, near-threshold splitting) | `anomaly/ml_detector.py` | Phase 5 report |
| FR-12 | Per-case explanation of every ML score | `anomaly/shap_explainer.py` | Phase 5 SHAP figures |
| FR-13 | One command line for every step | `proofcell` CLI | `tests/unit/test_data_and_ml.py` |

## 4. Non-functional requirements

| ID | Requirement | Target | Status |
|---|---|---|---|
| NFR-1 | Runs on the development laptop: 2-core i3-1115G4, 7.8 GB RAM, no CUDA | All Phase 0–5 steps | Met (see feasibility.md) |
| NFR-2 | Python 3.15 for the entire project | `requires-python >=3.15` | Met (substitutions in ADR-0001/0002) |
| NFR-3 | Reproducibility | fixed seeds, deterministic synthetic suite (byte-identical PDFs), DVC-tracked data, MLflow-tracked runs | Met |
| NFR-4 | No leakage between train / validation / test | vendor-grouped splits; SSL-DAE trained on train vendors only; thresholds chosen on validation | Checked by EDA + tests |
| NFR-5 | Latency (CPU) | digital case < 1 s; scanned invoice < 5 s | ~0.15 s; median 4.3–4.5 s for a case with a scanned invoice, both OCR readers (met). The mean is 4.45–6.0 s because other work on the laptop causes occasional stalls (Phase 3 runs, 2026-12-24/25) |
| NFR-6 | Privacy | synthetic documents are fictional and labelled as such; no real personal data; API keys only via `.env` | Met |
| NFR-7 | Explainability | every REVIEW lists reasons, evidence locations and the calculation trace | Met |

## 5. Outcome definitions (data contract)

| Status | Category | Meaning |
|---|---|---|
| MATCH | NONE | Consistent under the rules. Not a payment authorisation. |
| REVIEW | CONFIRMED_CALCULATION_DISCREPANCY | Arithmetic or cross-document mismatch proven from trustworthy evidence |
| REVIEW | POSSIBLE_DOCUMENTATION_ISSUE | e.g. duplicate invoice number, or a referenced supplement is missing that would explain the difference |
| ABSTAIN | (reason list) | Evidence missing, unreadable, contradictory, or OCR values not independently confirmed (UNVERIFIED_OCR_READING) |
| ML score | suspected anomaly | Probability plus SHAP drivers. It is advisory only and never overrides a rule finding. |

## 6. Out of scope for Phases 0–5

Retrieval/RAG over policy documents (Phase 6), the LLM agent and math sandbox API (Phase 7), the web UI, and deployment. The interfaces they will use already exist: the `calc()` trace contract, the canonical schema, and the `z` page embedding.

## 7. Acceptance criteria for Phases 0–5

1. `pytest` passes (unit + integration).
2. The Phase 3 validation report shows 100% provenance coverage and **zero unsafe scan decisions** (no false alarm, no missed discrepancy).
3. The Phase 4 report states, with a confidence interval, whether the SSL-DAE helps OCR. A negative result is acceptable if it is reported honestly.
4. The Phase 5 report shows the hybrid (rules + ML) detector's test-set PR-AUC and F1 against the rules-only baseline, with vendor-cluster bootstrap CIs and McNemar's test.
