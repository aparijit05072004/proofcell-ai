# ProofCell AI

**Evidence-first auditing of construction invoices.** ProofCell reconciles a work order (PDF), a
measurement book (XLSX) and an invoice (digital PDF *or* a phone-quality scan). Every number it uses
is traced to a **page + bounding box** or a **sheet!cell**. Every calculation is a Decimal trace,
never an estimate. When the evidence is not good enough, it says **ABSTAIN** and lists what a person
should check.

```text
> proofcell audit PC-0001
PC-0001: REVIEW  [CONFIRMED_CALCULATION_DISCREPANCY]  invoice source: digital PDF
  duplicate check: against 0 earlier invoices
  claimed INR 1200000.00 | supported INR 1000000.00 | difference INR 200000.00
  - quantity_mismatch: EXC: billed 1500.00 vs measured 1250
      evidence: '1,500.00' (doc 2a10b70f, page 1, bbox [0.52381, 0.288477, 0.638095, 0.309858], native)
      evidence: '1250' (doc 990c9956, page 1, cell Measurements!E7, native)
  - amount_differs_from_supported: Claimed 1200000.00 vs supported 1000000.00 (difference 200000.00)
      evidence: '12,00,000.00' (doc 2a10b70f, page 1, bbox [0.71373, 0.348073, 0.904206, 0.369454], native)
```

Status: **Phases 0-5 of the 16-phase blueprint are complete** and reproducible on a 2-core laptop
with no GPU. See [docs/roadmap.md](docs/roadmap.md) for what comes next.

## Results

Every number below is produced by the commands in [Reproduce everything](#reproduce-everything) and
stored in `reports/metrics/*.json`. Thresholds and design choices were made on validation data.

### Phase 3: ingestion with provenance ([report](reports/phase3_ingestion_validation.md))

All 200 synthetic invoice scans (nothing is trained on them) plus 35 documents for the provenance check
(synthetic PDFs, TAT-DQA financial reports, FUNSD scans, XLSX).

| Check | Result |
|---|---|
| Documents passing every provenance check | 35/35 |
| Text blocks / table cells with a valid location | 995/995 / 1227/1227 |
| OCR field accuracy on degraded invoice scans | 99.0% |
| Scans whose every field is correct | 89.5% |
| Same decision as on the digital original | 89.0% |
| Scans that ABSTAIN and ask for a human check | 16 (8%) |
| **False alarms / missed discrepancies caused by OCR** | **0 / 0** |
| Time per scan (detector + 2 recognisers, CPU) | 4.5 s |

### Phase 4: SSL-DAE and EXP-1 ([report](reports/phase4_ssl_dae_report.md))

Self-supervised pre-training (515,473 parameters, 40 min on CPU, no labels): validation PSNR
21.33 → **27.46 dB**, SSIM 0.732 → **0.925** on held-out corrupted patches.

EXP-1 asks whether the denoiser helps OCR (34 test-vendor scans; 50 FUNSD test forms with real noise):

| Pre-processing | Numeric recall | Field accuracy | Same decision as digital | FUNSD word F1 | s/page |
|---|---|---|---|---|---|
| none | 91.0% | 99.3% | 91.2% | 0.557 | 4.3 |
| Otsu threshold | 84.4% | 81.2% | 35.3% | 0.117 | 3.7 |
| SSL-DAE | **97.6%** | 98.3% | **94.1%** | 0.530 | 10.4 |

- **vs thresholding:** better on numeric recall (+13.3 pts), field accuracy (+17.2 pts) and FUNSD
  recall (+36.4 pts); the CER difference is not significant, so H1 is *not* supported under the
  pre-registered rule that every metric must improve.
- **vs no enhancement:** numeric recall +6.7 pts (significant) and more cases decided, at 2.4x the
  time; slightly worse on real FUNSD scans (borderline). `enhance=none` stays the default and
  `--enhance ssl_dae` is opt-in.
- **0 unsafe decisions under every condition**: the evidence gate holds whatever the pre-processing.

### Phase 5: anomaly detection on test vendors ([report](reports/phase5_anomaly_report.md))

75 held-out cases from 15 vendors never seen in training, 36 of them anomalous.

| Method | Precision | Recall | F1 | PR-AUC | False-positive rate |
|---|---|---|---|---|---|
| Rules only | 1.000 | 0.611 | 0.759 | 0.798 | 0.000 |
| Isolation Forest | 0.587 | 0.750 | 0.659 | 0.656 | 0.487 |
| XGBoost | 0.946 | 0.972 | 0.959 | 0.993 | 0.051 |
| Rules + Isolation Forest | 0.673 | 0.972 | 0.795 | 0.952 | 0.436 |
| **Rules + XGBoost** | **0.946** | **0.972** | **0.959** | **0.995** | 0.051 |

Rules + XGBoost vs rules alone: F1 +0.203, 95% CI [+0.098, +0.317] (vendor-cluster bootstrap,
2,000 resamples), McNemar p = 0.0074. Rules alone never raise a false alarm but miss every anomaly
that is only visible against vendor history; SHAP shows which features drove each score.

## Setup (Windows, Python 3.15)

The virtual environment lives **outside OneDrive**: syncing thousands of package files is slow and
can lock DLLs ([ADR-0004](docs/adr/0004-storage-outside-onedrive.md)).

```powershell
# 1. environment (uv is the installer; plain `py -3.15 -m venv` + pip also works)
uv venv --python 3.15 $env:USERPROFILE\.venvs\proofcell-ai
$py = "$env:USERPROFILE\.venvs\proofcell-ai\Scripts\python.exe"
uv pip install --python $py -r requirements.lock
uv pip install --python $py -e . --no-deps

# 2. activate (once per terminal), then check the machine
& $env:USERPROFILE\.venvs\proofcell-ai\Scripts\Activate.ps1
proofcell info
```

If PowerShell refuses `Activate.ps1`, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once,
or call the tools directly, e.g. `& $env:USERPROFILE\.venvs\proofcell-ai\Scripts\proofcell.exe info`.
In VS Code the interpreter is preselected by `.vscode/settings.json`.

## Reproduce everything

```powershell
proofcell reproduce          # every step below, in order (about 2 hours on a 2-core CPU)
dvc repro                    # same pipeline via dvc.yaml; re-runs only stages whose inputs changed
```

| Step | Command | Output | Time (i3-1115G4) |
|---|---|---|---|
| Synthetic suite | `proofcell data generate` | `data/synthetic/` (500 cases) | 25 s |
| Degraded scans | `proofcell data scans` | `data/derived/scans/` (200) | 2 min |
| OCR models | `proofcell models download-ocr` | `models/ocr/` (24 MB) | 1 min |
| Public data | `proofcell data download` | `data/raw/` (550 MB) | 20-30 min (network) |
| Phase 2 EDA | `proofcell data eda` | `reports/phase2_eda.md` | 10 s |
| Phase 3 validation | `proofcell validate-ingestion` | `reports/phase3_ingestion_validation.md` | 16-20 min |
| Phase 4 training | `proofcell ssl train` | `models/ssl_dae.pt` | 40 min (time-boxed) |
| Phase 4 export | `proofcell ssl export` | `models/ssl_dae.onnx` | 1 min |
| Phase 4 EXP-1 | `proofcell ssl eval` | `reports/phase4_ssl_dae_report.md` | 20-24 min |
| Phase 5 | `proofcell anomaly train --rebuild` | `reports/phase5_anomaly_report.md` | 2 min |

`proofcell ssl eval --report-only` re-renders the EXP-1 report from the saved per-page results in seconds.

Tests: `pytest tests/unit` (fast) and `pytest -m integration` (needs the generated data and OCR models).

## How it works

```mermaid
flowchart LR
  A[PDF / XLSX / scan] --> R[router + registry<br/>UUID5 doc_id, SHA-256 dedup]
  R -->|native text| D[PyMuPDF + pdfplumber]
  R -->|cells| X[openpyxl]
  R -->|image / scanned PDF| P[deskew -> polarity -> rule removal<br/>optional SSL-DAE denoise]
  P --> O[PP-OCRv4 on OpenVINO<br/>+ second reader]
  D & X & O --> C[canonical JSON<br/>bbox / cell for every value]
  C --> F[form parser<br/>header, lines, totals]
  F --> G{evidence-integrity gate}
  G --> RU[three-way match rules<br/>Decimal calc trace]
  F --> FE[19 features + vendor ERP history]
  FE --> ML[Isolation Forest + XGBoost<br/>SHAP]
  RU & ML --> OUT[MATCH / REVIEW / ABSTAIN<br/>with evidence]
```

- **Provenance is structural.** The canonical schema rejects a value without a location.
- **OCR is double-read.** A failed check is asserted only when two independent recognisers agree on
  every value it uses, the row is self-consistent, and no line item is missing. Otherwise the case
  ABSTAINs ([ADR-0005](docs/adr/0005-evidence-integrity-gate.md)).
- **ML finds what rules cannot.** Rate spikes and near-threshold invoices are internally consistent;
  only vendor history shows them. SHAP says which feature drove each score.
- **SSL-DAE** learns document structure without labels (masked + degraded patch reconstruction). It
  is evaluated as an OCR pre-processor in EXP-1, and its 256-d embedding is kept for Phase 6.

## Repository map

| Path | Contents |
|---|---|
| `src/proofcell/core` | config (YAML + env overrides), logging, exceptions, Decimal money + `calc()`, MLflow helper |
| `src/proofcell/data` | synthetic generator, scan degradation, public downloads, splits, EDA |
| `src/proofcell/ingestion` | schema, router, registry, PDF/XLSX/OCR readers, preprocessing, form parser, Phase 3 validation |
| `src/proofcell/ssl` | SSL-DAE model, corruptions, losses, training, ONNX export, OpenVINO inference, EXP-1 |
| `src/proofcell/anomaly` | case extraction, rules + gate, features, Isolation Forest / XGBoost, SHAP, EXP-3 |
| `src/proofcell/eval` | metrics, vendor-cluster bootstrap, McNemar |
| `notebooks/` | 00 quick start, 01 Colab GPU training, 02 EDA, 03 OCR walkthrough, 04 SSL results, 05 SHAP |
| `docs/phase0/` | SRS, research hypotheses, feasibility |
| `docs/adr/` | architecture decision records 0001-0007 |
| `reports/` | generated reports, metrics JSON and figures |
| `configs/base.yaml` | every tunable value; override with `PROOFCELL_<SECTION>__<KEY>` |

Data and models are versioned with DVC (cache outside OneDrive); MLflow runs are in `mlflow.db`
(`mlflow ui --backend-store-uri sqlite:///mlflow.db`).

## Limits, stated plainly

- The audit suite is **synthetic** (fictional vendors, 50% anomaly rate, single-page invoices).
  Results show the method works under controlled conditions, not real-world accuracy.
- Scans are synthetic degradations of clean renders. FUNSD adds real scan noise for OCR only.
- The SSL-DAE was trained for 40 minutes on CPU; `notebooks/01_ssl_dae_training_colab.ipynb`
  runs the larger profile on a free T4.
- A MATCH is a recommendation, never a payment authorisation.

Datasets and licences: [docs/datasets.md](docs/datasets.md).
