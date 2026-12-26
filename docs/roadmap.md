# Roadmap

Phases 0-5 of the blueprint are built and reproducible (`dvc repro` or `proofcell reproduce`).
This page records what each later phase can rely on, so work on it starts from existing interfaces
rather than from scratch.

## Done

| Phase | Deliverable | Evidence |
|---|---|---|
| 0 Research and requirements | SRS, hypotheses (RQ1-RQ5), feasibility on this laptop | `docs/phase0/`, ADR-0001...0007 |
| 1 Environment and project | Python 3.15 venv outside OneDrive, `pyproject.toml` + `requirements.lock`, `proofcell` CLI, config + env overrides, logging, MLflow, DVC, CI, tests | `pyproject.toml`, `dvc.yaml`, `.github/workflows/ci.yml`, `tests/` |
| 2 Data | Synthetic suite v2 (500 cases, 11 scenarios, vendor-grouped splits), 200 degraded scans, FUNSD/TAT-DQA/FinQA/DocLayNet sample, 8 data-quality checks | `reports/phase2_eda.md` |
| 3 Ingestion | Canonical schema with bbox/cell provenance for every value, doc registry (UUID5 id, SHA-256 dedup, versions), PP-OCRv4 on OpenVINO + second reader, evidence-integrity gate | `reports/phase3_ingestion_validation.md` |
| 4 SSL-DAE | U-Net-style denoising autoencoder (0.5 M params), CPU and Colab-T4 profiles, ONNX/OpenVINO export, tiled inference, 256-d page embedding, EXP-1 | `reports/phase4_ssl_dae_report.md` |
| 5 Anomaly ML | 19 leakage-checked features, Isolation Forest + XGBoost, hybrids with rules, SHAP, EXP-3 with vendor-cluster bootstrap + McNemar | `reports/phase5_anomaly_report.md` |

## Next: Phase 6 (retrieval / RAG)

- Index canonical documents (`data/processed/canonical/*.json`): each chunk keeps its `doc_id`,
  page and bbox, so a retrieved passage is citable exactly like a rule's evidence.
- Start from `rag/lexical.py` (BM25) as the baseline; add dense retrieval and compare on TAT-DQA
  test questions (page-hit and cell-hit rates, not answer text alone).
- Candidate dense features: the SSL-DAE page embedding (`Denoiser.embed`) for layout similarity.
- Keep the clean digital twin of any evaluated scan out of the index.

## Phase 7 (LLM reasoning + math sandbox)

- The model proposes operations; arithmetic happens only in `core/money.py: calc()`, which returns a
  Decimal result plus a trace. The finding schema (`Finding.calculations`) already stores these traces.
- Prompt templates live in `configs/prompts.yaml`; provider keys in `.env` (template: `.env.example`).
- Evaluate on FinQA dev: execution accuracy of generated operation programs. Dataset text is never
  executed.

## Constraints later phases inherit

- **ABSTAIN is a first-class outcome** (Phase 9). The OCR gate returns `UNVERIFIED_OCR_READING` with
  the page, bbox and both readings that need a human look.
- **A MATCH never authorises payment** (Phase 11 human approval). The system recommends; a person decides.
- **Evaluation matrix** (Phase 12) reuses `eval/metrics.py` (cluster bootstrap, McNemar) and the
  vendor-grouped splits. The test split stays untouched until final reporting.
- Phases 8-15 (UI, API, deployment, and the rest) follow the blueprint document.
