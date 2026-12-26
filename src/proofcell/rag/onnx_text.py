"""Small transformer encoders on OpenVINO: BGE-small embeddings, MiniLM reranker, DeBERTa NLI.

The project already ships OpenVINO for OCR and the SSL-DAE (ADR-0002), so text models use the same
runtime. Query-time code therefore needs neither torch nor transformers, which saves about 1 GB of RAM.
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
from tokenizers import Padding, Tokenizer, Truncation

from proofcell.core.config import get_settings
from proofcell.core.exceptions import ModelNotFoundError

# name -> (Hugging Face repo, pinned revision, ONNX file, licence, SHA-256 of the ONNX file)
TEXT_MODELS = {
    "bge-small": ("BAAI/bge-small-en-v1.5", "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a", "onnx/model.onnx", "MIT",
                  "828e1496d7fabb79cfa4dcd84fa38625c0d3d21da474a00f08db0f559940cf35"),
    "reranker": ("cross-encoder/ms-marco-MiniLM-L6-v2", "233902d25c440f23af6f7d6e94d2946bac0bee0a",
                 "onnx/model.onnx", "Apache-2.0",
                 "5d3e70fd0c9ff14b9b5169a51e957b7a9c74897afd0a35ce4bd318150c1d4d4a"),
    "nli": ("cross-encoder/nli-deberta-v3-small", "fa2804872c3b4bd748f38c0185cc85775361e735",
            "onnx/model_quint8_avx2.onnx", "Apache-2.0",
            "03c2221313dc0c3eac9cec1f746d1319d33f2c2901fcce1c0f08f4daac9b6dae"),
}
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class OnnxTextModel:
    """Tokenise, pad and run one encoder. Batches are length-sorted so short texts stay cheap.

    `static_batch` compiles the network for a fixed (batch, max_length) shape. DeBERTa needs it: its ONNX
    export contains an `If` node that OpenVINO can only resolve when the shape is known.
    """

    def __init__(self, folder: Path, max_length: int = 512, threads: int | None = None, static_batch: int | None = None):
        import openvino as ov

        if not (folder / "model.onnx").exists():
            raise ModelNotFoundError(f"{folder}/model.onnx missing: run `proofcell models download-text`")
        self.config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json")).compile()  # tokenizers >= 1.0
        self.static_batch = static_batch
        self.padding = Padding(pad_id=self.config.get("pad_token_id") or 0, length=max_length if static_batch else None)
        self.truncation = Truncation(max_length)
        core = ov.Core()
        graph = core.read_model(str(folder / "model.onnx"))
        if static_batch:
            graph.reshape({i.any_name: ov.PartialShape([static_batch, max_length]) for i in graph.inputs})
        cache = get_settings().paths.data_dir / "interim" / "openvino_cache"  # models/ may be mounted read-only
        cache.mkdir(parents=True, exist_ok=True)
        self.model = core.compile_model(graph, "CPU", {
            "PERFORMANCE_HINT": "LATENCY", "CACHE_DIR": str(cache), "INFERENCE_NUM_THREADS": threads or max(1, (os.cpu_count() or 2) // 2)})
        self.inputs = [i.any_name for i in self.model.inputs]

    def run(self, items: list, batch_size: int = 16) -> np.ndarray:
        """`items` are strings or (a, b) pairs. Returns the first model output, in input order."""
        batch_size = self.static_batch or batch_size
        order = sorted(range(len(items)), key=lambda i: len(items[i]) if isinstance(items[i], str)
                       else len(items[i][0]) + len(items[i][1]))
        rows: list = [None] * len(items)
        for start in range(0, len(order), batch_size):
            idx = order[start:start + batch_size]
            batch = [items[i] for i in idx]
            if self.static_batch:
                batch += [batch[-1]] * (self.static_batch - len(batch))  # fill the fixed shape; extras are ignored
            enc = self.tokenizer.encode_batch(batch, padding=self.padding, truncation=self.truncation)
            feed = {"input_ids": np.array([e.ids for e in enc], np.int64),
                    "attention_mask": np.array([e.attention_mask for e in enc], np.int64),
                    "token_type_ids": np.array([e.type_ids for e in enc], np.int64)}
            out = np.asarray(self.model({k: v for k, v in feed.items() if k in self.inputs})[0])
            for j, i in enumerate(idx):
                rows[i] = out[j, 0].copy() if out.ndim == 3 else out[j].copy()  # CLS vector, or logits
        return np.stack(rows)


class Embedder:
    """BGE-small-en-v1.5: CLS pooling, L2-normalised, so dot product equals cosine similarity."""

    dim = 384

    def __init__(self, folder: Path | None = None):
        self.net = OnnxTextModel(folder or get_settings().paths.models_dir / "rag" / "bge-small")

    @staticmethod
    def _unit(x: np.ndarray) -> np.ndarray:
        return (x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)).astype(np.float32)

    def passages(self, texts: list[str]) -> np.ndarray:
        return self._unit(self.net.run(texts)) if texts else np.zeros((0, self.dim), np.float32)

    def query(self, text: str) -> np.ndarray:
        return self._unit(self.net.run([QUERY_PREFIX + text]))[0]


class Reranker:
    def __init__(self, folder: Path | None = None):
        self.net = OnnxTextModel(folder or get_settings().paths.models_dir / "rag" / "reranker")

    def score(self, query: str, passages: list[str]) -> np.ndarray:
        """Relevance in (0, 1): the sigmoid of the cross-encoder logit."""
        if not passages:
            return np.zeros(0)
        logits = self.net.run([(query, p) for p in passages]).reshape(-1).astype(np.float64)
        return 1.0 / (1.0 + np.exp(-logits))


@lru_cache(maxsize=1)
def get_embedder() -> Embedder:
    return Embedder()


@lru_cache(maxsize=1)
def get_reranker() -> Reranker:
    return Reranker()


@lru_cache(maxsize=1)
def token_counter():
    """Token counts from the embedder's own vocabulary, without loading the network."""
    folder = get_settings().paths.models_dir / "rag" / "bge-small"
    if not (folder / "tokenizer.json").exists():
        return lambda texts: [max(1, round(len(t) / 4)) for t in texts]  # rough estimate without the model
    tok = Tokenizer.from_file(str(folder / "tokenizer.json")).compile()
    return lambda texts: [len(e.ids) for e in tok.encode_batch(
        list(texts), add_special_tokens=False, padding=None, truncation=None)]
