"""EXP-5: does confirmation by independent derivations make RAG Replay useful? Follow-up of EXP-4, on unused reports.

EXP-4 showed that the figures of a wrong answer are usually real and correctly calculated, but read from the wrong row
or year. No check of a single draft sees that. Here every question is derived several times, independently:

    base            the draft of the audit graph (greedy)
    s1 .. s4        same prompt, sampled at temperature 0.7
    page            greedy, but the evidence is the whole page instead of the retrieved passages
    second          greedy, by a model of another family
    single          the baseline of EXP-4: one free-text answer

`prepare` picks reports and questions once, `collect` answers a shard of them, and everything is stored, so that ways to
combine the derivations can be compared on dev without running a model again. The reports come from the TAT-DQA train
split, which no earlier experiment took questions from. Dev and test share no company.
"""

from __future__ import annotations

import json
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from decimal import Decimal
from pathlib import Path

import numpy as np

from proofcell.agents.derive import Derivation, derive, grounded_prompt
from proofcell.agents.graph import AuditGraph
from proofcell.agents.rag_replay import Calibration, ReplayEngine
from proofcell.agents.tools import AuditTools
from proofcell.agents.trace_model import trace_features
from proofcell.agents.verify import numbers_in, verify_claims
from proofcell.core.config import Settings
from proofcell.core.logger import get_logger
from proofcell.eval.replay import Rows, answer_single, is_correct, pick_synthetic, pick_tatdqa, take_shard
from proofcell.llm.clients import LLMError
from proofcell.llm.router import Router
from proofcell.rag.chunker import Chunk, structure_chunks
from proofcell.rag.corpus import _ingest_many, load_canonical
from proofcell.rag.index_audit import document_chunks
from proofcell.rag.onnx_text import token_counter
from proofcell.rag.retriever import Hit, HybridIndex

log = get_logger("eval.exp5")
SEED = 2026
TEST_COMPANIES = 60  # of 172
SIZES = {"dev": (300, 150, 40), "test": (300, 150, 30)}  # TAT-DQA answerable, TAT-DQA unanswerable, synthetic (half and half)
SYNTHETIC_CASES = {"dev": "train", "test": "val"}  # EXP-4 used the test cases
SAMPLES, TEMPERATURE = 4, 0.7
PAGE_TOKENS = 3500  # whole pages are cut here, so that the prompt fits the context window
PROBE = ("Check your answer against the evidence. Is it taken from the row, column and year that the question names, with the operation "
         "the question asks for? Reply with one word: yes or no.")


# --------------------------------------------------------------------------------------- questions
def company(entry: dict) -> str:
    return entry["doc"]["source"].rsplit("_", 1)[0]


def split_by_company(entries: list[dict]) -> dict[str, list[dict]]:
    names = sorted({company(e) for e in entries})
    test = {names[i] for i in np.random.default_rng(SEED).permutation(len(names))[:TEST_COMPANIES]}
    return {"dev": [e for e in entries if company(e) not in test], "test": [e for e in entries if company(e) in test]}


def folder(s: Settings, split: str) -> Path:
    return s.paths.data_dir / "interim" / "exp5" / split


def prepare(s: Settings, split: str, workers: int = 2) -> dict:
    """Pick the reports, ingest them, build the index and fix the questions. Runs once per split."""
    raw, work = s.paths.raw_dir / "tatdqa", folder(s, split)
    entries = split_by_company(json.loads((raw / "tatdqa_dataset_train.json").read_text(encoding="utf-8")))[split]
    n_yes, n_no, n_syn = SIZES[split]
    want = int((n_yes + n_no) * 1.35)  # some questions are too generic for an unanswerable item
    chosen = [entries[i] for i in np.random.default_rng(SEED).permutation(len(entries))[:want]]
    pdfs, canonical = work / "pdf", work / "canonical"
    pdfs.mkdir(parents=True, exist_ok=True)
    canonical.mkdir(parents=True, exist_ok=True)
    names = {f"{e['doc']['uid']}.pdf" for e in chosen}
    with zipfile.ZipFile(raw / "tatdqa_docs_train.zip") as z:
        for member in z.namelist():
            if Path(member).name in names and "checkpoint" not in member:
                (pdfs / Path(member).name).write_bytes(z.read(member))
    jobs = [(str(p), str(canonical / f"{p.stem}.json")) for p in sorted(pdfs.glob("*.pdf"))]
    with ProcessPoolExecutor(workers) as pool:
        for failed in pool.map(_ingest_many, [jobs[i::workers] for i in range(workers)]):
            for f in failed:
                log.warning(f)
    docs = load_canonical(canonical)
    count, tools, chunks = token_counter(), AuditTools(s), []
    for d in docs.values():
        chunks += structure_chunks(d, count, s.rag.chunk_tokens, s.rag.chunk_overlap)
    synthetic = pick_synthetic(s, SYNTHETIC_CASES[split], n_syn, SEED)
    for q in synthetic:
        for path in sorted((s.paths.synthetic_dir / "cases" / q["group"]).glob("*.*")):
            chunks += document_chunks(path, tools.ingestor, s, q["group"])
    index = HybridIndex.build(chunks, work / "index")
    pool_ = [{"qid": q["uid"], "doc": e["doc"]["uid"], "source": e["doc"]["source"], "question": q["question"], "answer": q["answer"],
              "answer_type": q["answer_type"], "gold": q["block_mapping"]} for e in chosen for q in e["questions"]]
    questions = pick_tatdqa(pool_, index, docs, n_yes, n_no, SEED) + synthetic
    index.close()
    of = {e["doc"]["uid"]: company(e) for e in chosen}
    questions = [q | {"report": q["group"], "group": of.get(q["group"], q["group"])} for q in questions]  # cluster = company
    order = np.random.default_rng(SEED).permutation(len(questions))
    (work / "questions.json").write_text(json.dumps([questions[i] for i in order]), encoding="utf-8")
    return {"split": split, "reports": len(docs), "chunks": len(chunks), "questions": len(questions),
            "answerable": sum(q["answerable"] for q in questions), "groups": len({q["group"] for q in questions})}


# -------------------------------------------------------------------------------------- collection
def figures(answer: str, question: str) -> list[str]:
    """What an answer asserts: its figures without those that the question already names."""
    given = {v for _, v in numbers_in(question)}
    return [str(v) for _, v in numbers_in(answer) if v not in given]


def whole_pages(index: HybridIndex, chunks: list[Chunk], budget: int = PAGE_TOKENS, pages: int = 2) -> list[Chunk]:
    """The full pages behind the best passages, in reading order, cut at `budget` tokens."""
    out, used = [], 0
    for parent in list(dict.fromkeys(c.parent_id for c in chunks))[:pages]:
        lines = []
        for part in (c for c in index.chunks if c.parent_id == parent):
            if used + part.n_tokens > budget:
                break
            used += part.n_tokens
            lines.append(part)
        if lines:
            out.append(lines[0].model_copy(update={"text": "\n".join(c.text for c in lines), "regions": [r for c in lines for r in c.regions]}))
    return out


def _attempt(d: Derivation, question: str) -> dict:
    return {"answer": d.answer, "figures": figures(d.answer, question), "evidence_found": d.evidence_found, "quotes": d.quotes,
            "cited": sorted({i for _, c in d.claims for i in c}), "calculations": [c.model_dump() for c in d.calculations],
            "problems": d.problems, "seconds": round(d.routed.seconds, 2), "model": d.routed.model}


def collect(s: Settings, split: str, shard: str | None = None, limit: int | None = None) -> dict:
    """Two passes, so that only one large model is in memory at a time. Each finished question is saved at once."""
    work, part = folder(s, split), f"-{shard.split('/')[0]}" if shard else ""
    index = HybridIndex.open(work / "index")
    questions = take_shard(json.loads((work / "questions.json").read_text(encoding="utf-8")), shard)[:limit]
    graph = AuditGraph(index, Router(s), settings=s, replay=ReplayEngine(Calibration()))
    rows, seconds = Rows(work / f"rows{part}.jsonl"), Rows(work / f"second{part}.jsonl")
    hits = {q["qid"]: index.search(q["question"], None, s.rag.mode, q["filters"]).hits for q in questions}
    for n, q in enumerate(questions, 1):
        if q["qid"] in rows.done:
            continue
        try:
            row = derive_all(graph, index, s, q, hits[q["qid"]])
        except LLMError as exc:  # a missing question is visible in the counts and can be collected again
            log.warning(f"{q['qid']}: {exc}")
            continue
        rows.add(row)
        ok = q["answerable"] and is_correct(row["attempts"]["base"]["answer"], Decimal(q["gold"]), q["question"])
        log.info(f"{split} {n}/{len(questions)} {row['seconds']:.0f}s gold={q['gold']} base_ok={ok} "
                 + " | ".join(f"{k}:{','.join(a['figures'][:2]) or '-'}" for k, a in row["attempts"].items()))
    for q in questions:
        if q["qid"] in seconds.done:
            continue
        try:
            d = derive(graph.router, q["question"], [h.chunk for h in hits[q["qid"]]], role="second")
            seconds.add({"qid": q["qid"], "second": _attempt(d, q["question"])})
        except LLMError as exc:
            log.warning(f"{q['qid']}, second model: {exc}")
    index.close()
    return {"split": split, "shard": shard, "questions": len(questions), "collected": len(rows.done), "second": len(seconds.done)}


def derive_all(graph: AuditGraph, index: HybridIndex, s: Settings, q: dict, hits: list[Hit]) -> dict:
    start, text, router, chunks = time.perf_counter(), q["question"], graph.router, [h.chunk for h in hits]
    client = router.clients["ollama"]

    def probe(d: Derivation, evidence: list[Chunk]) -> float | None:
        system, user, _ = grounded_prompt(text, evidence)
        return client.yes_probability(d.routed.model.split(":", 1)[1], [
            {"role": "system", "content": system}, {"role": "user", "content": user},
            {"role": "assistant", "content": d.routed.text}, {"role": "user", "content": PROBE}])

    base = derive(router, text, chunks)
    drafts = {"base": base} | {f"s{k}": derive(router, text, chunks, temperature=TEMPERATURE, seed=k) for k in range(1, SAMPLES + 1)}
    out, probes = {}, {}
    for name, d in drafts.items():  # one probe per distinct answer; all of them reuse the cached prompt
        out[name] = _attempt(d, text)
        key = json.dumps(out[name]["figures"])
        if key not in probes:
            probes[key] = probe(d, chunks)
        out[name]["p_yes"] = probes[key]
    pages = whole_pages(index, chunks)
    d = derive(router, text, pages)
    out["page"] = _attempt(d, text) | {"p_yes": probe(d, pages)}
    claims = verify_claims(base.claims, chunks, base.calculations, text)
    return q | {"attempts": out, "single": answer_single(graph, index, s, q), "claims": [c.to_dict() for c in claims],
                "features": graph.replay_engine.features(claims, hits), "trace": trace_features(hits).tolist(),
                "evidence": [c.index_text for c in chunks], "pages": [c.index_text for c in pages],
                "seconds": round(time.perf_counter() - start, 1)}
