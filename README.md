# ProofCell AI

[![ci](https://github.com/aparijit05072004/proofcell-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/aparijit05072004/proofcell-ai/actions/workflows/ci.yml)
![Python 3.15](https://img.shields.io/badge/python-3.15-blue)

### [Explore the project in your browser](https://aparijit05072004.github.io/proofcell-ai/)

[![Project site: open audit cases, try to cheat the auditor, search the documents, see every experiment](docs/images/site.png)](https://aparijit05072004.github.io/proofcell-ai/)

**Evidence-first auditing of construction invoices.** ProofCell compares a work order (PDF), a measurement book (XLSX) and an
invoice (PDF or scan). Every figure it reports can be traced to a page region or a spreadsheet cell. If the evidence is not
good enough, it abstains and says what is missing.

> **Rules decide, models explain, people approve.** No language model can set an amount, a classification or an approval.

![Discrepancy board: billed 1,500 m3 against 1,250 m3 measured, with the figure highlighted on the invoice](docs/images/discrepancy_board.png)

```text
> proofcell ask "Is the claimed amount supported?" --case PC-0001
ANSWERED  [CONFIRMED_CALCULATION_DISCREPANCY]  confidence 1.00  replays 0

The invoice claims INR 12,00,000.00; the measured quantities at supported rates give INR 10,00,000.00 (difference INR 2,00,000.00).
- EXC: billed 1,500.00 vs measured 1250
  [E1] PC-0001 invoice page 1 [0.52381, 0.288477, 0.638095, 0.309858]: 1,500.00
  [E2] PC-0001 measurement_book page 1 Measurements!E7: 1250
```

## What was measured

Acceptance rules were written down before each test run, and failed hypotheses are reported as such.
Details: [docs/experiments.md](docs/experiments.md).

| Question | Result | Verdict |
|---|---|---|
| Do scanned invoices cause wrong decisions? | 200 degraded scans: 0 false alarms, 0 missed discrepancies, 8% abstentions | Safe on this suite |
| EXP-1: does self-supervised denoising improve OCR over thresholding? | Numeric recall +13.3 points, but the character error rate does not differ reliably | H1 **not** supported |
| EXP-2: does hybrid retrieval beat fixed-size dense retrieval? | Recall@5 +0.040 [+0.000, +0.079], MRR +0.058 [+0.027, +0.091] on 1,640 TAT-DQA questions. BM25 alone was better still | H2 supported, narrowly |
| EXP-3: does ML find what rules cannot? | F1 0.759 for rules, 0.959 with XGBoost, on vendors never seen in training | H4 supported |
| EXP-4: does RAG Replay reduce unsupported answers? | Wrong answers fall from 34.8% to 1.4% of 210 questions, but only because 96% of the answerable ones are refused as well. Exact calculation alone: 26.2% wrong, and as many correct answers | H3 **not** supported |

## How it works

```mermaid
flowchart LR
  IN[PDF, XLSX, scan] --> ING[Ingestion<br/>box or cell for every value]
  ING --> GATE{Evidence<br/>integrity gate}
  GATE --> RULES[Three-way match<br/>Decimal arithmetic]
  RULES --> ML[XGBoost + SHAP<br/>advisory]
  ING --> IDX[Hybrid index<br/>BM25 + BGE, RRF]
  IDX --> DRAFT[LLM draft<br/>quotes + proposed operations]
  DRAFT --> MATH[Decimal sandbox]
  MATH --> VER{Verify claims<br/>figures, NLI, trace}
  VER -->|diagnosed cause| REPLAY[Targeted replay<br/>at most 2]
  REPLAY --> IDX
  ML --> OUT[Answer with evidence]
  VER -->|confident| OUT
  VER -->|not proven| ABS[Abstain, name what is missing]
  OUT --> HUMAN[Second person decides<br/>append-only log]
```

- **Provenance is structural.** The schema rejects a value without a location.
- **Scans are read twice** by independent recognisers. A failed check is reported only if both agree on every value involved
  ([ADR-0005](docs/adr/0005-evidence-integrity-gate.md)).
- **Case audits use no language model.** Free questions do, and their claims are checked one by one
  ([ADR-0010](docs/adr/0010-rules-decide-models-explain.md)).
- **RAG Replay repairs the cause, not the symptom.** It tells missing evidence, a passage that is too narrow, scan noise, an
  outdated rate, wrong arithmetic, the wrong operation and unsupported wording apart, and retries accordingly.
- **The reviewer cannot be the requester,** and every step is written to a hash-chained log.

| A draft that is too uncertain is withheld and marked | See why an answer was tried again |
|---|---|
| ![A withheld draft next to its highlighted source page](docs/images/auditor_answer.png) | ![Execution path with the diagnosed cause of a replay](docs/images/replay_path.png) |

## Run it

You need Python 3.15 and [uv](https://docs.astral.sh/uv/). A two-core laptop with 8 GB of RAM and no GPU is enough.

```powershell
git clone https://github.com/aparijit05072004/proofcell-ai; cd proofcell-ai
uv venv --python 3.15 $env:USERPROFILE\.venvs\proofcell-ai          # outside OneDrive, see ADR-0004
& $env:USERPROFILE\.venvs\proofcell-ai\Scripts\Activate.ps1
uv pip install -r requirements.lock; uv pip install -e . --no-deps

proofcell data generate            # 500 fictional cases, 25 s
proofcell models download-ocr      # 24 MB
proofcell models download-text     # 600 MB: embeddings, reranker, NLI
proofcell anomaly train --rebuild  # 2 min
proofcell rag index                # 3 min

proofcell user add you@example.com --role auditor
proofcell user add colleague@example.com --role reviewer
proofcell serve                    # terminal 1: API, http://localhost:8000/docs
proofcell ui                       # terminal 2: dashboard, http://localhost:8501
```

Free questions need a language model: either [Ollama](https://ollama.com) with `ollama pull qwen2.5:1.5b`, or a free Gemini or
Groq key in `.env` (copy `.env.example`). Without one, audits work fully and free questions abstain. The 1.5B model fits into 8 GB,
but its answers are always shown as withheld drafts. With 16 GB, [use `qwen2.5:7b`](docs/deployment.md#docker-compose).

**Docker:** `docker compose up --build`. **Public demo on Hugging Face Spaces and other hosts:**
[docs/deployment.md](docs/deployment.md). **As tools for an AI assistant:** `proofcell mcp` starts a read-only MCP server on stdio.

## Reproduce the results

```powershell
proofcell reproduce           # every step in order, several hours on two cores
dvc repro                     # the same pipeline, but only stages whose inputs changed
proofcell replay calibrate; proofcell replay eval    # EXP-4, needs Ollama; or run the workflow "exp4" on GitHub
```

| Step | Command | Output | Time (i3-1115G4) |
|---|---|---|---|
| Data | `proofcell data generate`, `scans`, `download`, `eda` | [phase 2 report](reports/phase2_eda.md) | 3 min + download (550 MB) |
| Ingestion check | `proofcell validate-ingestion` | [phase 3 report](reports/phase3_ingestion_validation.md) | 16-20 min |
| SSL-DAE | `proofcell ssl train`, `export`, `eval` | [phase 4 report](reports/phase4_ssl_dae_report.md) | about 65 min |
| Anomaly models | `proofcell anomaly train --rebuild` | [phase 5 report](reports/phase5_anomaly_report.md) | 2 min |
| Retrieval | `proofcell rag eval` | [phase 6 report](reports/phase6_retrieval_report.md) | long, mostly the reranker |
| RAG Replay | `proofcell replay calibrate`, `eval` | [phase 9 report](reports/phase9_rag_replay_report.md) | about 2 h on 16 GitHub runners |

Tests: `pytest tests/unit` (276 tests, 1-3 min) and `pytest -m integration` (needs the generated data and models). CI runs both, a
coverage gate of 80%, a retrieval regression check and a smoke test of the Docker stack.

## Repository map

| Path | Contents |
|---|---|
| `src/proofcell/ingestion` | readers with provenance, OCR, form parser, document registry |
| `src/proofcell/ssl` | self-supervised denoising autoencoder |
| `src/proofcell/anomaly` | three-way match rules, integrity gate, features, Isolation Forest, XGBoost, SHAP |
| `src/proofcell/rag` | chunking, embeddings, BM25, Qdrant index, fusion, reranking |
| `src/proofcell/llm` | model router, prompt rendering, Decimal sandbox, response cache, token budget |
| `src/proofcell/agents` | LangGraph workflow, claim verification, RAG Replay, MCP server |
| `src/proofcell/api`, `ui`, `reporting` | FastAPI service, Streamlit dashboard, PDF / XLSX / DOCX reports |
| `src/proofcell/security`, `monitoring` | PII masking, prompt-injection handling, drift alert |
| `src/proofcell/eval` | experiments, metrics, significance tests, regression and coverage gates |
| `configs` | every tunable value (`base.yaml`, override with `PROOFCELL_<SECTION>__<KEY>`), versioned prompts |
| `docs` | [requirements](docs/phase0/SRS.md), [hypotheses](docs/phase0/research_hypotheses.md), [11 decision records](docs/adr), [datasets](docs/datasets.md), [security report](docs/security.md), [phase status](docs/roadmap.md), [paper](docs/paper), [design questions and answers](docs/portfolio.md) |
| `notebooks` | quick start, Colab training, data exploration, OCR walkthrough, results |

Data and models are versioned with DVC. The DVC cache is local, so a fresh clone generates or downloads them with the commands
above. Experiment runs are logged to MLflow (`mlflow ui --backend-store-uri sqlite:///mlflow.db`).

## Limits

- The audit suite is **synthetic**: fictional vendors, single-page invoices, half of the cases anomalous. The results show that the
  method works under controlled conditions, not how accurate it is on real invoices.
- **Free questions work, but mostly end with a person.** The measured local models are right too rarely to pass the release threshold.
  Most drafts are shown as withheld, including many correct ones ([EXP-4](docs/experiments.md#exp-4)). Case audits are not affected.
- Hosted models are supported and covered by tests with simulated responses. They have not been evaluated with real keys.
- A match is a recommendation, never a payment authorisation.

Code licence: [LICENSE](LICENSE). Datasets keep their own licences: [docs/datasets.md](docs/datasets.md).
