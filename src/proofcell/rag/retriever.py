"""Hybrid retrieval (Blueprint Phase 6, Figure 4): dense + BM25 -> RRF -> cross-encoder.

Vectors live in an embedded Qdrant collection (a local folder, no server). BM25 is rebuilt from the
stored chunks in milliseconds. Every hit keeps its rank and score from each stage; the RAG Replay
diagnosis (Phase 9) and the retrieval inspector in the UI (Phase 11) read that trace.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from proofcell.core.config import get_settings
from proofcell.core.exceptions import ProofCellError
from proofcell.rag.bm25 import BM25
from proofcell.rag.chunker import Chunk

COLLECTION = "chunks"
MODES = ("dense", "bm25", "rrf", "rerank")
FILTER_FIELDS = ("doc_id", "doc_type", "case_id", "page_num", "chunk_type")


@dataclass
class Hit:
    chunk: Chunk
    score: float
    dense_rank: int | None = None
    dense_score: float | None = None
    bm25_rank: int | None = None
    bm25_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None

    def trace(self) -> dict:
        row = {k: v for k, v in self.__dict__.items() if k != "chunk"}
        return {"chunk_id": self.chunk.chunk_id, "doc_id": self.chunk.doc_id, "page": self.chunk.page_num,
                "doc_type": self.chunk.doc_type, "case_id": self.chunk.case_id,
                **{k: round(v, 6) if isinstance(v, float) else v for k, v in row.items()}}


@dataclass
class Retrieval:
    query: str
    mode: str
    hits: list[Hit]
    filters: dict = field(default_factory=dict)
    n_candidates: int = 0

    def trace(self) -> dict:
        return {"query": self.query, "mode": self.mode, "filters": self.filters, "n_candidates": self.n_candidates,
                "hits": [h.trace() for h in self.hits]}


def rrf_fuse(rankings: list[list[int]], k: int = 60) -> list[tuple[int, float]]:
    """Reciprocal Rank Fusion: score(d) = sum over rankers of 1 / (k + rank), with rank starting at 1."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, 1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))


class HybridIndex:
    def __init__(self, chunks: list[Chunk], client, embedder=None, reranker=None, folder: Path | None = None):
        self.chunks, self.folder = chunks, folder
        self.client = client
        self._embedder, self._reranker = embedder, reranker
        self.bm25 = BM25([c.index_text for c in chunks])
        self.cfg = get_settings().rag

    # -------------------------------------------------------------------------- build / open
    @classmethod
    def build(cls, chunks: list[Chunk], folder: Path | None = None, embedder=None, reranker=None) -> HybridIndex:
        """`folder=None` keeps the collection in memory (tests, experiments)."""
        from qdrant_client import QdrantClient, models

        if not chunks:
            raise ProofCellError("Nothing to index: no chunks")
        embedder = embedder or _default_embedder()
        vectors = embedder.passages([c.index_text for c in chunks])
        if folder is not None:
            shutil.rmtree(folder / "qdrant", ignore_errors=True)
            folder.mkdir(parents=True, exist_ok=True)
        client = QdrantClient(":memory:") if folder is None else QdrantClient(path=str(folder / "qdrant"))
        client.create_collection(COLLECTION, vectors_config=models.VectorParams(size=vectors.shape[1],
                                                                                 distance=models.Distance.COSINE))
        for start in range(0, len(chunks), 256):
            part = chunks[start:start + 256]
            client.upsert(COLLECTION, points=[
                models.PointStruct(id=start + j, vector=vectors[start + j].tolist(),
                                   payload={f: getattr(c, f) for f in FILTER_FIELDS}) for j, c in enumerate(part)])
        if folder is not None:
            with (folder / "chunks.jsonl").open("w", encoding="utf-8", newline="\n") as f:
                f.writelines(c.model_dump_json() + "\n" for c in chunks)
        return cls(chunks, client, embedder, reranker, folder)

    @classmethod
    def open(cls, folder: Path | None = None, embedder=None, reranker=None) -> HybridIndex:
        from qdrant_client import QdrantClient

        folder = folder or get_settings().paths.vector_dir
        if not (folder / "chunks.jsonl").exists():
            raise ProofCellError(f"No index in {folder}: run `proofcell rag index`")
        with (folder / "chunks.jsonl").open(encoding="utf-8") as f:
            chunks = [Chunk.model_validate(json.loads(line)) for line in f]
        try:
            client = QdrantClient(path=str(folder / "qdrant"))
        except RuntimeError as exc:
            raise ProofCellError("The vector store is in use by another process (stop the API or CLI that holds it)") from exc
        return cls(chunks, client, embedder, reranker, folder)

    def add(self, chunks: list[Chunk]) -> None:
        """Append chunks of a newly ingested document and rebuild BM25."""
        from qdrant_client import models

        start, vectors = len(self.chunks), self.embedder.passages([c.index_text for c in chunks])
        self.client.upsert(COLLECTION, points=[
            models.PointStruct(id=start + j, vector=vectors[j].tolist(), payload={f: getattr(c, f) for f in FILTER_FIELDS})
            for j, c in enumerate(chunks)])
        self.chunks = [*self.chunks, *chunks]
        self.bm25 = BM25([c.index_text for c in self.chunks])
        if self.folder is not None:
            with (self.folder / "chunks.jsonl").open("a", encoding="utf-8", newline="\n") as f:
                f.writelines(c.model_dump_json() + "\n" for c in chunks)

    def close(self) -> None:
        self.client.close()

    # ------------------------------------------------------------------------------ search
    @property
    def embedder(self):
        self._embedder = self._embedder or _default_embedder()
        return self._embedder

    @property
    def reranker(self):
        if self._reranker is None:
            from proofcell.rag.onnx_text import get_reranker

            self._reranker = get_reranker()
        return self._reranker

    def _allowed(self, filters: dict) -> np.ndarray:
        mask = np.ones(len(self.chunks), bool)
        for key, want in filters.items():
            if key not in FILTER_FIELDS:
                raise ValueError(f"Unknown filter {key!r}; use one of {FILTER_FIELDS}")
            values = set(want) if isinstance(want, (list, tuple, set)) else {want}
            mask &= np.fromiter((getattr(c, key) in values for c in self.chunks), bool, len(self.chunks))
        return mask

    def dense(self, query: str, top: int, filters: dict | None = None) -> list[tuple[int, float]]:
        from qdrant_client import models

        must = []
        for key, want in (filters or {}).items():
            many = isinstance(want, (list, tuple, set))
            match = models.MatchAny(any=list(want)) if many else models.MatchValue(value=want)
            must.append(models.FieldCondition(key=key, match=match))
        found = self.client.query_points(COLLECTION, query=self.embedder.query(query).tolist(), limit=top,
                                         query_filter=models.Filter(must=must) if must else None).points
        return [(int(p.id), float(p.score)) for p in found]

    def sparse(self, query: str, top: int, filters: dict | None = None) -> list[tuple[int, float]]:
        scores = self.bm25.scores(query)
        if filters:
            scores = np.where(self._allowed(filters), scores, 0.0)
        order = np.argsort(-scores, kind="stable")[:top]
        return [(int(i), float(scores[i])) for i in order if scores[i] > 0]

    def search(self, query: str, k: int | None = None, mode: str = "rerank", filters: dict | None = None,
               expand: int = 1) -> Retrieval:
        """`expand` multiplies the candidate depth; RAG Replay raises it when evidence looks incomplete."""
        if mode not in MODES:
            raise ValueError(f"Unknown mode {mode!r}; use one of {MODES}")
        cfg, filters = self.cfg, {a: b for a, b in (filters or {}).items() if b not in (None, "", [])}
        self._allowed({k_: v for k_, v in filters.items() if k_ not in FILTER_FIELDS})  # reject unknown filters early
        k = k or cfg.final_k
        dense = self.dense(query, cfg.dense_top_k * expand, filters) if mode != "bm25" else []
        lexical = self.sparse(query, cfg.bm25_top_k * expand, filters) if mode != "dense" else []
        d_rank = {i: (r, s) for r, (i, s) in enumerate(dense, 1)}
        b_rank = {i: (r, s) for r, (i, s) in enumerate(lexical, 1)}
        if mode == "dense":
            ranked = dense
        elif mode == "bm25":
            ranked = lexical
        else:
            ranked = rrf_fuse([[i for i, _ in dense], [i for i, _ in lexical]], cfg.rrf_k)
        fused = dict(ranked)
        rerank: dict[int, float] = {}
        if mode == "rerank" and ranked:
            pool = [i for i, _ in ranked[:cfg.rerank_candidates * expand]]
            scores = self.reranker.score(query, [self.chunks[i].index_text for i in pool])
            rerank = dict(zip(pool, map(float, scores), strict=True))
            ranked = sorted(rerank.items(), key=lambda kv: -kv[1])
        hits = [Hit(self.chunks[i], score, *d_rank.get(i, (None, None)), *b_rank.get(i, (None, None)),
                    rrf_score=fused.get(i) if mode in ("rrf", "rerank") else None, rerank_score=rerank.get(i))
                for i, score in ranked[:k]]
        return Retrieval(query, mode, hits, filters, len(set(d_rank) | set(b_rank)))


def _default_embedder():
    from proofcell.rag.onnx_text import get_embedder

    return get_embedder()
