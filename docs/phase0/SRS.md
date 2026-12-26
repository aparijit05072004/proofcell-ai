# ProofCell AI: Software Requirements Specification (Phase 0)

**Version** 1.0 (Phases 0–14) · **Status** implemented; public deployment (Phase 15) needs the owner's accounts · **Owner** project author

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

## 3. Functional requirements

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
| FR-14 | Structure-aware chunks that keep page, box or cell range; hybrid search (BM25 + dense, RRF, optional cross-encoder) with metadata filters | `rag/*` | `test_rag.py`, Phase 6 report (EXP-2) |
| FR-15 | Model access by role with fallback, JSON schema enforcement, response cache, token budget; PII masked before any external call | `llm/router.py`, `security/pii.py` | `test_llm.py` |
| FR-16 | Arithmetic in answers only through a Decimal sandbox with a fixed list of operations | `llm/math_sandbox.py` | `test_llm.py` |
| FR-17 | Bounded agent workflow: at most two replays, then a verified answer or an abstention that names the missing evidence | `agents/graph.py`, `agents/rag_replay.py` | `test_agents.py`, Phase 9 report (EXP-4) |
| FR-18 | Read-only MCP server for ERP history and case documents | `agents/mcp_server.py` | `test_mcp.py` |
| FR-19 | REST API: upload, ingestion status, audit query, page rendering with highlighted evidence, decision, PDF/XLSX/DOCX export, monitoring | `api/*`, `reporting/export.py` | `test_api.py` |
| FR-20 | Human decision with mandatory notes, final once made; the person who ran an audit cannot decide it (four-eyes rule) | `api/routes/audit.py` | `test_api.py` |
| FR-21 | Append-only, hash-chained event log that can be verified on request | `api/db.py` | `test_api.py` (tampering is detected) |
| FR-22 | Dashboard with six workspaces that uses only the public API | `ui/*` | `test_ui.py` |
| FR-23 | Retrieval drift alert when average top-1 similarity falls more than 15% | `monitoring/drift.py` | `test_api.py` |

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
| NFR-8 | Prompt-injection resistance | 100% of the adversarial suite | Met: ten payloads, visible and hidden, in real PDFs, plus a model that obeys the attacker (`test_prompt_injection.py`) |
| NFR-9 | Test coverage | ≥ 80% on core math, ingestion and RAG | Met, enforced in CI by `eval/coverage_gate.py` |
| NFR-10 | Regression safety | retrieval may not fall below the stored baseline | `proofcell rag check` in CI |
| NFR-11 | Packaging | Docker image and Compose stack start and answer | Smoke-tested in CI (`docker/smoke-test.sh`) |

## 5. Outcome definitions (data contract)

| Status | Category | Meaning |
|---|---|---|
| MATCH | NONE | Consistent under the rules. Not a payment authorisation. |
| REVIEW | CONFIRMED_CALCULATION_DISCREPANCY | Arithmetic or cross-document mismatch proven from trustworthy evidence |
| REVIEW | POSSIBLE_DOCUMENTATION_ISSUE | e.g. duplicate invoice number, or a referenced supplement is missing that would explain the difference |
| ABSTAIN | (reason list) | Evidence missing, unreadable, contradictory, or OCR values not independently confirmed (UNVERIFIED_OCR_READING) |
| ML score | suspected anomaly | Probability plus SHAP drivers. It is advisory only and never overrides a rule finding. |

## 6. Out of scope

Payment authorisation, contract interpretation, real ERP write access, handwriting, languages other than English, and any use on real
personal data without a separate privacy review.

## 7. Acceptance criteria for Phases 0–5

1. `pytest` passes (unit + integration).
2. The Phase 3 validation report shows 100% provenance coverage and **zero unsafe scan decisions** (no false alarm, no missed discrepancy).
3. The Phase 4 report states, with a confidence interval, whether the SSL-DAE helps OCR. A negative result is acceptable if it is reported honestly.
4. The Phase 5 report shows the hybrid (rules + ML) detector's test-set PR-AUC and F1 against the rules-only baseline, with vendor-cluster bootstrap CIs and McNemar's test.

## 8. Acceptance criteria for Phases 6–14

1. EXP-2 and EXP-4 are reported with confidence intervals and judged by the rules fixed in `research_hypotheses.md`, whatever the outcome.
2. The prompt-injection suite passes completely, and the coverage gate holds in CI.
3. Upload → ingestion → audit → citations → human decision → export works through the API (`test_api.py`).
4. No figure appears in a released answer unless it is in a cited passage or is the result of a checked calculation.
