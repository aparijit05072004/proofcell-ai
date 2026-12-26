# ADR-0002: PP-OCRv4 ONNX models on OpenVINO instead of PaddleOCR / onnxruntime

* **Status:** accepted
* **Context:** We need a free, CPU-fast OCR with line polygons and confidences, on Python 3.15 (ADR-0001). PaddleOCR's PP-OCRv4 models are strong on printed documents, and RapidOCR publishes them as ONNX. onnxruntime has no 3.15 wheel, but OpenVINO 2026.5 does, and it loads ONNX directly on the CPU and on the Intel iGPU.
* **Decision:** Run `ch_PP-OCRv4_det` (DBNet) and `ch_PP-OCRv4_rec` (SVTR-LCNet, CTC) on OpenVINO. Implement DB post-processing (threshold 0.3, box score 0.5, unclip ratio 1.6 on a minimum-area rectangle), rotated crops and greedy CTC decoding in `ingestion/ocr.py`. Load the character set from the ONNX metadata. Add `en_PP-OCRv3_rec` as an **independent second reader** for numeric lines (ADR-0005). Tesseract remains an optional fallback.
* **Consequences:**
  * (+) About 1.3–3 s per page on a 2-core CPU, with confidence 0.94–0.96 on degraded scans.
  * (+) The same runtime (OpenVINO) also serves the SSL-DAE.
  * (−) The post-processing is our own code. Parity with PaddleOCR is not guaranteed, so accuracy is measured in the Phase 3 report rather than assumed.
