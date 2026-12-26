# Feasibility study (Phase 0)

Measured on the development machine on 2026-12-24. Re-check any time with `proofcell info`.

## 1. Hardware

| Resource | Measured | Consequence |
|---|---|---|
| CPU | Intel i3-1115G4, 2 cores / 4 threads; `torch.get_num_threads()` = 2 | CNN training is time-boxed (`cpu_local` SSL profile: 128 px patches, about 40 min). The full-size profile (`colab_t4`) runs in `notebooks/01_ssl_dae_training_colab.ipynb` on a free Colab T4. |
| GPU | none for CUDA; Intel Iris Xe iGPU is visible to OpenVINO as `GPU` | All inference runs through OpenVINO (CPU by default; `ingestion.ocr_device: GPU` is optional) |
| RAM | 7.8 GB | The SSL page pool is capped (≈600 DocLayNet pages + 120 synthetic pages ≈ 1.2 GB). The DocLayNet 28 GB archive is never downloaded: pages are streamed. |
| Disk | ≈63 GB free | The virtual environment (≈1.5 GB with torch) and DVC cache live **outside OneDrive** (ADR-0004) |
| Network | intermittent timeouts on large downloads | Every download resumes with HTTP Range, verifies archives, and records SHA-256 in `data/raw/sources.json` |

## 2. Software on Python 3.15 (wheel availability, December 2026)

| Need | Blueprint suggestion | Available on 3.15? | Decision |
|---|---|---|---|
| Numerics / ML | numpy, pandas, scikit-learn, xgboost, shap | yes | used as planned |
| Deep learning | PyTorch | yes (2.16 CPU) | used |
| ONNX runtime | onnxruntime | **no wheel** | **OpenVINO 2026.5** runs the ONNX graphs (ADR-0002) |
| OCR | PaddleOCR (paddlepaddle) | **no wheel** | PP-OCRv4 ONNX models + own DB/CTC post-processing on OpenVINO (ADR-0002) |
| OCR alternatives | rapidocr, python-doctr | **blocked** (pyclipper has no 3.15 wheel) | unclip implemented with a minimum-area rectangle |
| Tesseract | pytesseract | Python wrapper yes, binary not installed | optional fallback engine only |
| PDF | PyMuPDF, pdfplumber | yes | used |
| MLOps | DVC, MLflow | yes | used (sqlite tracking store) |
| Config | pydantic-settings | yes | used (YAML + .env + env vars) |

## 3. Data

| Source | Use | Licence | Size used |
|---|---|---|---|
| Synthetic suite v2 (this project) | audit cases with exact labels; scans for OCR evaluation | own work, all entities fictional | 500 cases, 200 scans, 4.3 k ERP rows |
| DocLayNet v1.2 (financial reports, tenders) | unlabelled pages for SSL-DAE | CDLA-Permissive-1.0 | ≈600 streamed pages |
| FUNSD | real noisy scanned forms (EXP-1 set B) | research use | 199 forms |
| TAT-DQA | real financial report pages (provenance tests; later RAG) | CC BY 4.0 | dev + test documents |
| FinQA | numerical reasoning programs (later math-sandbox tests) | MIT | 8.3 k QA |

## 4. Measured cost of each step (this laptop)

| Step | Time |
|---|---|
| Generate 500-case suite | ≈25 s |
| Degrade 200 scans | ≈100 s |
| Ingest + audit one digital case | ≈0.15 s |
| Load one case with a scanned invoice (OCR with both readers + digital documents) | median ≈4.3–4.5 s (Phase 3 runs) |
| Phase 3 validation (200 scans) | ≈16-20 min (median 4.3-4.5 s per scan; longer when the laptop is busy) |
| SSL-DAE training (`cpu_local`) | 40 min time box, measured: 10 epochs x 100 steps (175-330 s/epoch), val SSIM 0.732 -> 0.925 |
| SSL-DAE ONNX export + OpenVINO parity | ≈1 min, max abs diff 1.7e-6 |
| Phase 5 rebuild + training + SHAP | ≈1.5 min |

## 5. Risk register

| Risk | Likelihood | Impact | Mitigation | Status |
|---|---|---|---|---|
| Package gaps on Python 3.15 | high | high | OpenVINO substitutes for onnxruntime and paddle (ADR-0002) | resolved |
| OCR misreads create false accusations | high | high | dual-reader verification, row consistency, completeness gate (ADR-0005) | resolved: 0 false alarms in 200 scans |
| CPU-only training too slow | high | medium | time-boxed `cpu_local` profile; Colab T4 notebook for the full profile | managed |
| Synthetic data too easy (rules solve everything) | medium | high | behavioural anomalies that only ML can detect; reported per `detectable_by` | resolved |
| Data leakage | medium | high | vendor-grouped splits, leakage asserts, SSL trained on train vendors only | resolved |
| OneDrive sync conflicts with large files | medium | medium | venv + DVC cache outside OneDrive; archive verification with retry | resolved |
| Over-claiming results | medium | high | CIs, paired tests, negative results reported as such | process |
