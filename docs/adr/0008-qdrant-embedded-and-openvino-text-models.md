# ADR-0008: Embedded Qdrant and OpenVINO text models instead of ChromaDB and sentence-transformers

* **Status:** accepted
* **Context:** The blueprint recommends ChromaDB and lists Qdrant as the alternative. ChromaDB depends on onnxruntime, which has no Python 3.15 wheel (ADR-0001). sentence-transformers would load PyTorch into the application process, on a machine with 8 GB of RAM.
* **Decision:** Use Qdrant in embedded local mode: a folder on disk, no server. Run bge-small-en-v1.5, ms-marco-MiniLM and nli-deberta-v3-small as ONNX graphs on OpenVINO, tokenised with `tokenizers`. Every file is pinned to a revision and a SHA-256 checksum.
* **Consequences:**
  * (+) One inference runtime for OCR, the denoiser, embeddings, reranking and NLI. The API image does not contain PyTorch.
  * (+) A Qdrant server can replace the folder later without changing the queries.
  * (−) The folder can be opened by one process at a time. The API owns it, and the CLI says so when it is locked.
  * (−) DeBERTa runs only with a fixed input shape, so short texts cost as much as long ones.
