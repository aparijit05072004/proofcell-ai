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
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from decimal import Decimal
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from proofcell.agents.confirm import Vote, agree, key_figure, winner
from proofcell.agents.derive import Derivation, derive, grounded_prompt
from proofcell.agents.graph import AuditGraph
from proofcell.agents.rag_replay import Calibration, ReplayEngine
from proofcell.agents.tools import AuditTools
from proofcell.agents.trace_model import trace_features
from proofcell.agents.verify import numbers_in, split_claims, verify_claims
from proofcell.core.config import Settings
from proofcell.core.logger import get_logger
from proofcell.eval.replay import (
    REFUSAL,
    WRONG_ANSWER_COST,
    Rows,
    answer_single,
    ece,
    fit_weights,
    is_correct,
    pick_l2,
    pick_synthetic,
    pick_tatdqa,
    take_shard,
)
from proofcell.llm.clients import LLMError
from proofcell.llm.math_sandbox import CalcResult
from proofcell.llm.router import LLMUnavailableError, Routed, Router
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


def attempt(work: Callable[[], Derivation]) -> Derivation:
    """A derivation in which the model wrote nothing usable (endless repetition, broken JSON twice) is one without an answer, as
    in the audit graph. Leaving such questions out would favour the models, since they fail on the hard ones."""
    try:
        return work()
    except LLMUnavailableError as exc:
        if not exc.bad_reply:
            raise  # a crash says nothing about the question: it is asked again
        return Derivation("", [], [], [str(exc)], False, [], Routed("", ""))


def stored(work: Path, name: str) -> dict[str, dict]:
    """All collected lines of one kind by question, also those of earlier runs in subfolders."""
    return {r["qid"]: r for p in sorted(work.rglob(f"{name}*.jsonl")) for r in map(json.loads, p.read_text(encoding="utf-8").splitlines())}


def patiently[T](work: Callable[[], T], pause: float, tries: int = 4) -> T | None:
    """A crashed local model comes back after a moment. Without the wait, the router's cooldown fails all later questions at once."""
    for attempt in range(1, tries + 1):
        try:
            return work()
        except LLMError as exc:
            log.warning(f"attempt {attempt} of {tries}: {exc}")
            if attempt < tries:
                time.sleep(pause)
    return None


def collect(s: Settings, split: str, shard: str | None = None, limit: int | None = None) -> dict:
    """Two passes, so that only one large model is in memory at a time. Each finished question is saved at once.
    Questions that an earlier run has answered (rows in `earlier/`) are not asked again."""
    work, part, pause = folder(s, split), f"-{shard.split('/')[0]}" if shard else "", s.llm.cooldown_s + 5
    old_rows, old_seconds = stored(work / "earlier", "rows"), stored(work / "earlier", "second")
    questions = [q for q in json.loads((work / "questions.json").read_text(encoding="utf-8"))
                 if q["qid"] not in old_rows or q["qid"] not in old_seconds]
    questions = take_shard(questions, shard)[:limit]
    index = HybridIndex.open(work / "index")
    graph = AuditGraph(index, Router(s), settings=s, replay=ReplayEngine(Calibration()))
    rows, seconds = Rows(work / f"rows{part}.jsonl"), Rows(work / f"second{part}.jsonl")
    hits = {q["qid"]: index.search(q["question"], None, s.rag.mode, q["filters"]).hits for q in questions}
    for n, q in enumerate(questions, 1):
        if q["qid"] in rows.done or q["qid"] in old_rows:
            continue
        row = patiently(lambda q=q: derive_all(graph, index, s, q, hits[q["qid"]]), pause)
        if row is None:
            continue
        rows.add(row)
        ok = q["answerable"] and is_correct(row["attempts"]["base"]["answer"], Decimal(q["gold"]), q["question"])
        log.info(f"{split} {n}/{len(questions)} {row['seconds']:.0f}s gold={q['gold']} base_ok={ok} "
                 + " | ".join(f"{k}:{','.join(a['figures'][:2]) or '-'}" for k, a in row["attempts"].items()))
    for q in questions:
        if q["qid"] in seconds.done or q["qid"] in old_seconds:
            continue
        d = patiently(lambda q=q: attempt(lambda: derive(graph.router, q["question"], [h.chunk for h in hits[q["qid"]]], role="second")), pause)
        if d is not None:
            seconds.add({"qid": q["qid"], "second": _attempt(d, q["question"])})
    index.close()
    complete = (rows.done.keys() | old_rows.keys()) & (seconds.done.keys() | old_seconds.keys())
    return {"split": split, "shard": shard, "questions": len(questions), "missing": sum(q["qid"] not in complete for q in questions)}


def derive_all(graph: AuditGraph, index: HybridIndex, s: Settings, q: dict, hits: list[Hit]) -> dict:
    start, text, router, chunks = time.perf_counter(), q["question"], graph.router, [h.chunk for h in hits]
    client = router.clients["ollama"]

    def probe(d: Derivation, evidence: list[Chunk]) -> float | None:
        if not d.routed.text:
            return None
        system, user, _ = grounded_prompt(text, evidence)
        return client.yes_probability(d.routed.model.split(":", 1)[1], [
            {"role": "system", "content": system}, {"role": "user", "content": user},
            {"role": "assistant", "content": d.routed.text}, {"role": "user", "content": PROBE}])

    base = attempt(lambda: derive(router, text, chunks))
    drafts = {"base": base} | {f"s{k}": attempt(lambda k=k: derive(router, text, chunks, temperature=TEMPERATURE, seed=k)) for k in range(1, SAMPLES + 1)}
    out, probes = {}, {}
    for name, d in drafts.items():  # one probe per distinct answer; all of them reuse the cached prompt
        out[name] = _attempt(d, text)
        key = json.dumps(out[name]["figures"])
        if probes.get(key) is None:
            probes[key] = probe(d, chunks)
        out[name]["p_yes"] = probes[key]
    pages = whole_pages(index, chunks)
    d = attempt(lambda: derive(router, text, pages))
    out["page"] = _attempt(d, text) | {"p_yes": probe(d, pages)}
    try:
        single = answer_single(graph, index, s, q)
    except LLMUnavailableError as exc:
        if not exc.bad_reply:
            raise
        single = {"answer": "", "released": False, "seconds": None, "supported": None, "llm_calls": 1}
    claims = verify_claims(base.claims, chunks, base.calculations, text)
    return q | {"attempts": out, "single": single, "claims": [c.to_dict() for c in claims],
                "features": graph.replay_engine.features(claims, hits), "trace": trace_features(hits).tolist(),
                "evidence": [c.index_text for c in chunks], "pages": [c.index_text for c in pages],
                "seconds": round(time.perf_counter() - start, 1)}


# ---------------------------------------------------------------------------------------- analysis
SAMPLE_NAMES = [f"s{k}" for k in range(1, SAMPLES + 1)]
VOTERS = ["base", "page", *SAMPLE_NAMES, "second", "single"]  # order = preference in a tie
# Candidate confidence models, listed before any dev answer was seen. Each is tried on the draft and on the majority answer.
CANDIDATES = {
    "exp4": ["nli", "numbers", "trace"],
    "samples": ["samples", "numbers"],
    "page": ["page", "numbers"],
    "second": ["second", "numbers"],
    "samples+page": ["samples", "page", "numbers"],
    "samples+page+second": ["samples", "page", "second", "numbers"],
    "all votes": ["samples", "page", "second", "single", "numbers"],
    "all votes+self-check": ["samples", "page", "second", "single", "p_yes", "numbers"],
    "everything": ["samples", "page", "second", "single", "p_yes", "numbers", "nli", "trace"],
}


def load_rows(work: Path) -> list[dict]:
    """Collected shards, joined with the answers of the second model, in the order of questions.json."""
    rows, second = stored(work, "rows"), stored(work, "second")
    order = [q["qid"] for q in json.loads((work / "questions.json").read_text(encoding="utf-8"))]
    return [rows[i] | {"attempts": rows[i]["attempts"] | {"second": second[i]["second"]}} for i in order if i in rows and i in second]


def votes_of(row: dict) -> list[Vote]:
    out = []
    for name in VOTERS:
        a = row["single"] if name == "single" else row["attempts"][name]
        refused = bool(REFUSAL.search(a["answer"])) or not a.get("evidence_found", True)
        out.append(Vote(name, key_figure(a["answer"], row["question"], not refused, [c["result"] for c in a.get("calculations", [])])))
    return out


def numbers_verified(row: dict, name: str) -> bool:
    """The deterministic checks of `verify` for one derivation: figures, calculations, operation, citations."""
    if name == "single":
        return False  # free text without calculations or reliable citations is never released, it only votes
    a = row["attempts"][name]
    texts = row["pages"] if name == "page" else row["evidence"]
    chunks = [Chunk(chunk_id=str(i), doc_id="d", page_num=1, chunk_type="prose", text=t) for i, t in enumerate(texts)]
    claims = verify_claims([(c, a["cited"]) for c in split_claims(a["answer"])], chunks, [CalcResult(**c) for c in a["calculations"]],
                           row["question"], nli=lambda pairs: np.zeros((len(pairs), 2)))
    return bool(claims) and all(c.numbers_ok and c.citation_ok for c in claims)


def candidate_answer(row: dict, majority: bool) -> dict | None:
    """The answer that would be released, with its features and its grade. None if nothing is asserted."""
    votes = votes_of(row)
    pick = winner([v for v in votes if majority or v.name == "base"])
    if pick is None:
        return None
    names = [v.name for v in votes if agree(v.key, pick.key)]
    name = next((n for n in names if numbers_verified(row, n)), None)
    text = row["attempts"][name]["answer"] if name else ""
    others = [n for n in SAMPLE_NAMES if n != name]
    x = {"samples": sum(n in names for n in others) / len(others), "page": float("page" in names), "second": float("second" in names),
         "single": float("single" in names), "numbers": float(name is not None), "nli": row["features"][0], "trace": row["features"][2],
         "p_yes": (row["attempts"][name].get("p_yes") if name else None) or 0.0}
    ok = bool(name and row["answerable"] and is_correct(text, Decimal(row["gold"]), row["question"]))
    return {"x": x, "correct": ok, "answer": text, "from": name}


def compare(rows: list[dict], folds: int = 10) -> list[dict]:
    """Grouped (by company) cross-validation of every candidate at the fixed release threshold of 2/3."""
    low, out = WRONG_ANSWER_COST / (1 + WRONG_ANSWER_COST), []
    n_yes = sum(r["answerable"] for r in rows)
    for majority in (False, True):
        answers = [(r, a) for r in rows if (a := candidate_answer(r, majority)) and a["from"]]
        y, groups = np.array([float(a["correct"]) for _, a in answers]), [r["group"] for r, _ in answers]
        for name, cols in CANDIDATES.items():
            x, p = np.array([[a["x"][c] for c in cols] for _, a in answers]), np.zeros(len(y))
            for i, j in GroupKFold(folds).split(x, y, groups):
                w, bias = fit_weights(x[i], y[i], pick_l2(x[i], y[i], [groups[k] for k in i]))
                p[j] = 1 / (1 + np.exp(-(x[j] @ w + bias)))
            go = p >= low
            right, wrong = int((go * y).sum()), int((go * (1 - y)).sum())
            out.append({"model": name, "answer": "majority" if majority else "draft", "asserted": len(y), "auroc": round(float(roc_auc_score(y, p)), 3),
                        "ece": round(ece(p, y), 3), "released": right + wrong, "correct": right, "wrong": wrong,
                        "coverage": round(right / n_yes, 3), "net_benefit": round(float(right - WRONG_ANSWER_COST * wrong) / len(rows), 4)})
    return sorted(out, key=lambda r: -r["net_benefit"])
