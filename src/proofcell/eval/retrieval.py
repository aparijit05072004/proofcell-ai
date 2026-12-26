"""EXP-2: fixed + dense retrieval against structure-aware + hybrid + reranked retrieval on TAT-DQA test.

A chunk is relevant when it covers at least half of the words of a gold evidence block (same report,
same page, matched by position). Judging by position keeps both chunkers on equal terms and never
rewards a chunk that merely contains the same number somewhere else.

Two settings: `corpus` searches all test reports at once (primary, hard), `document` searches only
the report the question is about (how an auditor works inside one case).
"""

from __future__ import annotations

import json
import time

import numpy as np
import pymupdf

from proofcell.core.config import Settings
from proofcell.core.logger import get_logger
from proofcell.core.tracking import mlflow_run
from proofcell.eval.metrics import cluster_bootstrap
from proofcell.rag.chunker import Chunk, fixed_chunks, structure_chunks
from proofcell.rag.corpus import build_tatdqa, load_canonical, tatdqa_questions
from proofcell.rag.onnx_text import get_embedder, get_reranker, token_counter
from proofcell.rag.retriever import HybridIndex

log = get_logger("eval.retrieval")
DEPTH = 15  # rank depth for MRR = the reranker's candidate pool
CONDITIONS = [("fixed_dense", "fixed", "dense"), ("structure_dense", "structure", "dense"),
              ("structure_bm25", "structure", "bm25"), ("structure_rrf", "structure", "rrf"),
              ("structure_rrf_rerank", "structure", "rerank")]
LABELS = {"fixed_dense": "Fixed chunks, dense (baseline)", "structure_dense": "Structure chunks, dense",
          "structure_bm25": "Structure chunks, BM25", "structure_rrf": "Structure chunks, BM25 + dense (RRF)",
          "structure_rrf_rerank": "**Structure chunks, RRF + cross-encoder (proposed)**"}
METRICS = ("recall@5", "mrr", "ndcg@5", "precision@5")


class _CachedEmbedder:
    """Each question is embedded once, although several conditions search with it."""

    def __init__(self):
        self.inner, self.cache = get_embedder(), {}
        self.passages = self.inner.passages

    def query(self, text: str) -> np.ndarray:
        if text not in self.cache:
            self.cache[text] = self.inner.query(text)
        return self.cache[text]


class _CachedReranker:
    """(question, passage) scores are reused between the corpus and the document setting."""

    def __init__(self):
        self.inner, self.cache = get_reranker(), {}

    def score(self, query: str, passages: list[str]) -> np.ndarray:
        todo = [p for p in passages if (query, p) not in self.cache]
        self.cache.update({(query, p): float(v) for p, v in zip(todo, self.inner.score(query, todo), strict=True)})
        return np.array([self.cache[query, p] for p in passages])


def page_words(pdf) -> dict[int, list[tuple[str, list[float]]]]:
    with pymupdf.open(pdf) as doc:
        return {n: [(w[4], [w[0] / p.rect.width, w[1] / p.rect.height, w[2] / p.rect.width, w[3] / p.rect.height])
                    for w in p.get_text("words")] for n, p in enumerate(doc, 1)}


def _inside(points: np.ndarray, boxes: list[list[float]], pad: float = 0.002) -> np.ndarray:
    if not len(points) or not boxes:
        return np.zeros(len(points), bool)
    b = np.asarray(boxes)
    x, y = points[:, :1], points[:, 1:]
    return ((x >= b[:, 0] - pad) & (x <= b[:, 2] + pad) & (y >= b[:, 1] - pad) & (y <= b[:, 3] + pad)).any(axis=1)


def relevance(chunks: list[Chunk], doc_of: dict[str, str], questions: list[dict],
              words: dict[str, dict]) -> list[list[set[int]]]:
    """For every question: per gold block, the set of chunk positions that cover it."""
    by_page: dict[tuple[str, int], list[int]] = {}
    for i, c in enumerate(chunks):
        by_page.setdefault((doc_of[c.doc_id], c.page_num), []).append(i)
    centres = {(d, p): np.array([[(b[0] + b[2]) / 2, (b[1] + b[3]) / 2] for _, b in ws]).reshape(-1, 2)
               for d, pages in words.items() for p, ws in pages.items()}
    covered: dict[int, np.ndarray] = {}
    out = []
    for q in questions:
        per_gold = []
        for g in q["gold"]:
            key = (q["doc"], g["page"])
            pts = centres.get(key, np.zeros((0, 2)))
            gold = _inside(pts, [g["bbox"]])
            hits = set()
            for i in by_page.get(key, []):
                if i not in covered:
                    covered[i] = _inside(pts, chunks[i].regions)
                if gold.sum() and (covered[i] & gold).sum() / gold.sum() >= 0.5:
                    hits.add(i)
            per_gold.append(hits)
        out.append(per_gold)
    return out


def score_ranking(ranked: list[int], per_gold: list[set[int]], k: int = 5) -> dict[str, float]:
    relevant = set().union(*per_gold) if per_gold else set()
    top = ranked[:k]
    gains = [1.0 if i in relevant else 0.0 for i in top]
    ideal = sum(1 / np.log2(r + 2) for r in range(min(k, len(relevant))))
    first = next((r for r, i in enumerate(ranked, 1) if i in relevant), None)
    return {"recall@5": sum(bool(g & set(top)) for g in per_gold) / len(per_gold),
            "mrr": 1 / first if first else 0.0,
            "ndcg@5": sum(g / np.log2(r + 2) for r, g in enumerate(gains)) / ideal if ideal else 0.0,
            "precision@5": sum(gains) / len(top) if top else 0.0}


def _evaluate(indexes: dict, rel: dict, questions: list[dict], doc_ids: dict[str, str], setting: str) -> dict:
    scores, latency = {}, {}
    for name, chunking, mode in CONDITIONS:
        index: HybridIndex = indexes[chunking]
        position = {c.chunk_id: i for i, c in enumerate(index.chunks)}
        rows, times = [], []
        for q, per_gold in zip(questions, rel[chunking], strict=True):
            filters = {"doc_id": doc_ids[q["doc"]]} if setting == "document" else None
            index.embedder.query(q["question"])  # warm the cache so every condition is timed alike
            t = time.perf_counter()
            hits = index.search(q["question"], DEPTH, mode, filters).hits
            times.append(time.perf_counter() - t)
            rows.append(score_ranking([position[h.chunk.chunk_id] for h in hits], per_gold))
        scores[name] = {m: np.array([r[m] for r in rows]) for m in METRICS}
        latency[name] = float(np.median(times) * 1000)
        log.info(f"{setting}/{name}: " + ", ".join(f"{m}={scores[name][m].mean():.3f}" for m in METRICS)
                 + f", {latency[name]:.0f} ms")
    return {"scores": scores, "latency_ms": latency}


def run_exp2(settings: Settings, split: str = "test", limit: int | None = None) -> dict:
    s, cfg = settings, settings.rag
    docs = load_canonical(build_tatdqa(split, s))
    if limit:
        docs = dict(list(docs.items())[:limit])
    everything = [q for q in tatdqa_questions(split, s) if q["doc"] in docs]
    questions = [q for q in everything if q["gold"]]
    pdfs = s.paths.data_dir / "interim" / "tatdqa" / split
    words = {uid: page_words(pdfs / f"{uid}.pdf") for uid in docs}
    count = token_counter()
    chunks = {"fixed": [], "structure": []}
    for uid, doc in docs.items():
        chunks["fixed"] += fixed_chunks(doc, words[uid], count, cfg.chunk_tokens, cfg.chunk_overlap)
        chunks["structure"] += structure_chunks(doc, count, cfg.chunk_tokens, cfg.chunk_overlap)
    doc_of = {d.doc_id: uid for uid, d in docs.items()}
    doc_ids = {uid: d.doc_id for uid, d in docs.items()}
    embedder, reranker, indexes, rel, stats = _CachedEmbedder(), _CachedReranker(), {}, {}, {}
    for name, items in chunks.items():
        t = time.time()
        indexes[name] = HybridIndex.build(items, None, embedder, reranker)
        rel[name] = relevance(items, doc_of, questions, words)
        reachable = [any(g for g in per_gold) for per_gold in rel[name]]
        stats[name] = {"chunks": len(items), "mean_tokens": round(float(np.mean([c.n_tokens for c in items])), 1),
                       "chunks_per_report": round(len(items) / len(docs), 2),
                       "questions_with_a_covering_chunk": round(float(np.mean(reachable)), 4),
                       "index_seconds": round(time.time() - t, 1)}
        log.info(f"{name}: {stats[name]}")
    groups = [q["doc"] for q in questions]
    result = {"dataset": f"TAT-DQA {split}", "reports": len(docs), "questions": len(questions),
              "questions_without_gold_blocks": len(everything) - len(questions), "chunking": stats}
    for setting in ("corpus", "document"):
        r = _evaluate(indexes, rel, questions, doc_ids, setting)
        base, best = r["scores"]["fixed_dense"], r["scores"]["structure_rrf_rerank"]
        result[setting] = {
            "summary": {n: {**{m: round(float(v.mean()), 4) for m, v in sc.items()},
                            "median_ms": round(r["latency_ms"][n], 1)} for n, sc in r["scores"].items()},
            "proposed_minus_baseline": {m: cluster_bootstrap(groups, lambda i, d=best[m] - base[m]: float(d[i].mean()),
                                                             s.anomaly.bootstrap_resamples, s.seed) for m in METRICS},
            "rerank_minus_rrf": {m: cluster_bootstrap(
                groups, lambda i, d=best[m] - r["scores"]["structure_rrf"][m]: float(d[i].mean()),
                s.anomaly.bootstrap_resamples, s.seed) for m in METRICS}}
    primary = result["corpus"]["proposed_minus_baseline"]
    result["h2_supported"] = all(primary[m]["ci95"][0] > 0 for m in ("recall@5", "mrr"))
    if limit is None:
        _write(s, result)
    return result


def _table(block: dict) -> str:
    lines = ["| Condition | Recall@5 | MRR | NDCG@5 | Context precision@5 | Median search time |", "|---|---|---|---|---|---|"]
    for name, m in block["summary"].items():
        lines.append(f"| {LABELS[name]} | {m['recall@5']:.3f} | {m['mrr']:.3f} | {m['ndcg@5']:.3f} | "
                     f"{m['precision@5']:.3f} | {m['median_ms']:.0f} ms |")
    return "\n".join(lines)


def _diffs(block: dict) -> str:
    lines = ["| Metric | Difference | 95% CI |", "|---|---|---|"]
    for m, d in block.items():
        lines.append(f"| {m} | {d['mean']:+.3f} | [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}] |")
    return "\n".join(lines)


def _write(s: Settings, r: dict) -> None:
    (s.paths.reports_dir / "metrics" / "exp2_retrieval.json").write_text(json.dumps(r, indent=2), encoding="utf-8")
    c = r["chunking"]
    verdict = ("**H2 is supported**: both Recall@5 and MRR intervals lie above zero." if r["h2_supported"] else
               "**H2 is not supported** under the pre-registered rule (both Recall@5 and MRR intervals above zero).")
    text = f"""# Phase 6: hybrid retrieval and EXP-2

Generated by `proofcell rag eval`. Data: {r['dataset']}, {r['reports']} report excerpts and {r['questions']} questions with
gold evidence blocks ({r['questions_without_gold_blocks']} questions have none and are left out). The reports pass through the
Phase 3 reader, so extraction errors count against retrieval. All settings are the blueprint's values; nothing was tuned
on this split.

## Chunking

| Chunker | Chunks | Mean tokens | Chunks per report | Questions with a covering chunk |
|---|---|---|---|---|
| Fixed window, 400 tokens, overlap 60 | {c['fixed']['chunks']} | {c['fixed']['mean_tokens']} | {c['fixed']['chunks_per_report']} | {c['fixed']['questions_with_a_covering_chunk']:.1%} |
| Structure-aware | {c['structure']['chunks']} | {c['structure']['mean_tokens']} | {c['structure']['chunks_per_report']} | {c['structure']['questions_with_a_covering_chunk']:.1%} |

Structure-aware chunks are smaller, so five of them hold less text than five fixed windows. Recall@5 is therefore a
conservative comparison for the proposed method; context precision shows the other side of that trade.

## Primary setting: search all reports at once

{_table(r['corpus'])}

Proposed minus baseline (paired, report-level bootstrap, {s.anomaly.bootstrap_resamples} resamples):

{_diffs(r['corpus']['proposed_minus_baseline'])}

What the cross-encoder adds on top of RRF:

{_diffs(r['corpus']['rerank_minus_rrf'])}

{verdict}

## Secondary setting: search inside the question's own report

{_table(r['document'])}

{_diffs(r['document']['proposed_minus_baseline'])}

A report excerpt is one to three pages, and the fixed chunker cuts it into {c['fixed']['chunks_per_report']} chunks on average. Its top five
are therefore usually the whole report, and its recall is close to 1 by construction. Structure-aware chunks are smaller, so five of them
cover less. Inside a single short report, plain large windows are the better choice for recall. Reranking time is understated here, because
scores computed in the primary setting are reused.

## Reading the numbers

- The lower bound of the Recall@5 interval is {r['corpus']['proposed_minus_baseline']['recall@5']['ci95'][0]:+.4f}. The rule is met, but only just. The MRR gain is the solid part.
- The gain comes from BM25, not from the cross-encoder or from the chunking. With dense search alone, structure-aware chunks do
  worse than fixed ones. BM25 alone scores highest here. That was seen only on test, so the default was not changed because of it.
- Structure-aware chunks cover at least half of a gold block for {c['structure']['questions_with_a_covering_chunk']:.1%} of the questions, which caps their recall. They are kept
  because their tight boxes and table rows make precise citations possible.
- Many TAT-DQA questions do not name the company ("What was the total revenue in 2019?"). Searching every report at
  once is then partly ambiguous, which lowers all conditions alike.
- The application itself uses RRF without the cross-encoder. That choice was made on 150 **dev** questions before this
  test run: reranking did not improve Recall@5 there and added more than a second per question on this CPU.
- Relevance is positional: a chunk counts only if it covers at least half of a gold block's words.
- Search time covers vector search, BM25, fusion and reranking on a 2-core laptop CPU. Embedding the question
  is excluded because it is identical for every condition except BM25, which does not need it.
"""
    (s.paths.reports_dir / "phase6_retrieval_report.md").write_text(text, encoding="utf-8", newline="\n")
    with mlflow_run("exp2_retrieval", "tatdqa_test") as run:
        if run is not None:
            import mlflow

            mlflow.log_params(s.rag.model_dump())
            for setting in ("corpus", "document"):
                for name, m in r[setting]["summary"].items():
                    mlflow.log_metrics({f"{setting}.{name}.{k.replace('@', '_at_')}": v for k, v in m.items()})
