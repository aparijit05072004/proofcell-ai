# Phase status

All 16 phases of the blueprint are built. This page says where each deliverable is and where the build differs from the plan.

| Phase | Deliverable | Where |
|---|---|---|
| 0 Requirements | SRS, hypotheses with acceptance rules, feasibility on an 8 GB laptop | [docs/phase0](phase0) |
| 1 Environment | Python 3.15 project, CLI, configuration, logging, CI | `pyproject.toml`, `configs/`, `.github/workflows/ci.yml` |
| 2 Data | 500-case synthetic suite, 200 degraded scans, four public datasets | [report](../reports/phase2_eda.md), [datasets](datasets.md) |
| 3 Ingestion | Canonical schema with provenance, two OCR readers, integrity gate | [report](../reports/phase3_ingestion_validation.md) |
| 4 SSL-DAE | Denoising masked autoencoder, ONNX export, EXP-1 | [report](../reports/phase4_ssl_dae_report.md) |
| 5 Anomaly detection | Rules, Isolation Forest, XGBoost, SHAP, EXP-3 | [report](../reports/phase5_anomaly_report.md) |
| 6 Retrieval | Structure-aware chunks, BGE + BM25 + RRF + reranker, Qdrant, EXP-2 | [report](../reports/phase6_retrieval_report.md) |
| 7 Language models | Router over Gemini, Groq and Ollama, Decimal sandbox, versioned prompts | `src/proofcell/llm` |
| 8 Agents | LangGraph workflow, read-only MCP server | `src/proofcell/agents` |
| 9 RAG Replay | Claim verification, calibrated confidence, diagnosis, bounded retries, abstention | `src/proofcell/agents/rag_replay.py`, [report](../reports/phase9_rag_replay_report.md) |
| 10 API | FastAPI, SQLite with migrations, roles, append-only log | `src/proofcell/api`, `migrations/` |
| 11 Dashboard | Six workspaces, evidence viewer, report export | `src/proofcell/ui` |
| 12 Evaluation | Four experiments with significance tests | [experiments.md](experiments.md) |
| 13 Security | Adversarial suite, PII masking, coverage gate | [security.md](security.md) |
| 14 MLOps | CI with retrieval regression, DVC, MLflow, Docker, drift alert, dependency scan | `.github/workflows`, `dvc.yaml`, `docker/` |
| 15 Deployment | [Project site](https://aparijit05072004.github.io/proofcell-ai/) on GitHub Pages; self-contained image of the full application, tested in CI | `site/`, [deployment.md](deployment.md) |
| 16 Paper and portfolio | IEEE paper with generated numbers, README, design notes | [paper](paper), [portfolio.md](portfolio.md) |

## Where the build differs from the blueprint

| Blueprint | Built | Why |
|---|---|---|
| Python 3.11 | Python 3.15 | [ADR-0001](adr/0001-python-3.15.md) |
| PaddleOCR | PP-OCRv4 models on OpenVINO, plus a second reader | [ADR-0002](adr/0002-ocr-ppocr-on-openvino.md) |
| ChromaDB, sentence-transformers | Qdrant embedded, OpenVINO text models | [ADR-0008](adr/0008-qdrant-embedded-and-openvino-text-models.md) |
| Cross-encoder reranking by default | Optional, off by default | EXP-2 shows no gain at about 200 times the latency, [ADR-0009](adr/0009-rrf-without-reranker-by-default.md) |
| SSL-DAE in the ingestion path | Optional, off by default | EXP-1 shows no gain on real forms |
| Training on a Colab GPU | 40 minutes on a laptop CPU. The Colab notebook is included | [ADR-0006](adr/0006-ssl-dae-profiles.md) |
| Presidio for PII | Regular expressions with checksums for Indian identifiers | no model download, amounts and invoice numbers must survive |
| RAGAS | Own numeric grader, NLI support score | RAGAS needs a strong judge model. Numeric questions can be graded exactly |

## Open

- Host the full application with sign-in and uploads (needs a Hugging Face account, see [deployment.md](deployment.md)). The project site covers
  everything that works without a server.
- Make RAG Replay answer more often without answering wrongly: calibrate on construction questions, and check that a cited figure comes
  from the row and year that the question names. Both need a fresh test set, because EXP-4 has now been used.
- Evaluate a hosted model in EXP-4. The code path exists, only a key is missing.
- Test on real, anonymised invoices. This is the only way to learn the field accuracy.
