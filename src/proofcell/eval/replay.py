"""Calibration of RAG Replay on TAT-DQA dev, and EXP-4 on TAT-DQA test (Blueprint Phases 9 and 12).

Three arms answer the same questions over the same retrieval index:
    single   one LLM call, free-text answer, any arithmetic done by the model (baseline)
    math     structured answer, arithmetic by the Decimal sandbox, no verification
    replay   math + claim verification + calibrated confidence + at most two targeted replays

Only questions with a numeric gold answer are used, so grading needs no judge model. Rows are appended to a
JSONL file as they finish, which makes a run on a slow laptop resumable.
"""

from __future__ import annotations

import json
import os
import platform
import re
import time
from collections import Counter
from decimal import Decimal
from pathlib import Path

import numpy as np
from pydantic import BaseModel, Field
from scipy.optimize import minimize, minimize_scalar
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from proofcell.agents.derive import evidence_block, parse_refs
from proofcell.agents.graph import AuditGraph
from proofcell.agents.rag_replay import Calibration, ReplayEngine, Verdict
from proofcell.agents.tools import AuditTools
from proofcell.agents.trace_model import TraceModel, trace_features
from proofcell.agents.verify import UNRESOLVED, numbers_in, split_claims, verify_claims
from proofcell.core.config import Settings
from proofcell.core.logger import get_logger
from proofcell.core.money import to_decimal
from proofcell.core.tracking import mlflow_run
from proofcell.eval.metrics import cluster_bootstrap, mcnemar_exact
from proofcell.eval.retrieval import page_words, relevance
from proofcell.llm.router import Router, render
from proofcell.rag.chunker import structure_chunks
from proofcell.rag.corpus import build_tatdqa, load_canonical, tatdqa_questions
from proofcell.rag.index_audit import document_chunks
from proofcell.rag.onnx_text import token_counter
from proofcell.rag.retriever import HybridIndex

log = get_logger("eval.replay")
ARMS = {"single": "Single LLM, free text (baseline)", "math": "+ structured output and Decimal math",
        "replay": "**+ verification and RAG Replay (proposed)**"}
SIZES = {"dev": (120, 60, 20), "test": (120, 60, 30)}  # TAT-DQA answerable, TAT-DQA unanswerable, synthetic (half and half)
WRONG_ANSWER_COST = 2.0  # one wrong figure costs as much as two correct ones earn: answer only above cost / (1 + cost)
REFUSAL = re.compile(r"\b(cannot|can't|unable|insufficient|no (information|evidence|data|mention|specific)|unknown|"
                     r"(not|n't) (\w+ ){0,3}(stated|provid\w*|available|found|mention\w*|specif\w*|contain\w*|includ\w*|given|"
                     r"disclos\w*|present|possible|have|answer\w*|state|indicate\w*))\b", re.IGNORECASE)
STOP = set(re.findall(r"\w+", "what which when where were was the and for from with that this have has had does did how much many between into over than "
           "their there under about each other total amount value year years ended change percentage percent respective respectively "
           "compared company increase decrease average difference ratio"))
SCALES = [Decimal(1), Decimal(1000), Decimal(10) ** 6, Decimal(10) ** 9]


class FreeAnswer(BaseModel):
    answer: str = ""
    citations: list[str] = Field(default_factory=list, max_length=8)


class NoVerification(ReplayEngine):
    """The `math` arm: release whatever the model asserts, unless it says itself that evidence is missing."""

    def __init__(self):
        super().__init__(Calibration(), None, Path("does-not-exist"))

    def judge(self, claims, hits, retry, max_retries, evidence_found=True, page_text="", writer=None) -> Verdict:
        ok = bool(claims) and evidence_found and not any(UNRESOLVED in c.text for c in claims)
        return Verdict(claims, [0.0, 0.0, 0.0], float(ok), "answer" if ok else "abstain", None if ok else "MISSING_EVIDENCE")


# --------------------------------------------------------------------------------------- questions
def numeric_gold(q: dict) -> Decimal | None:
    raw = q["answer"][0] if isinstance(q["answer"], list) and len(q["answer"]) == 1 else q["answer"]
    if isinstance(raw, list) or q["answer_type"] == "multi-span":
        return None
    text = str(raw).strip()
    if not re.fullmatch(r"[-($€£]*\s*[\d,]*\.?\d+\s*[%)]*", text) or re.fullmatch(r"(19|20)\d\d", text):
        return None  # words, dates and bare years are not figures
    try:
        return abs(to_decimal(re.sub(r"[%$€£()\s-]", "", text)))
    except ValueError:
        return None


def same_figure(value: Decimal, gold: Decimal) -> bool:
    """Equal at the coarser written precision. Signs are ignored: 'fell by 5.2%' answers a gold of -5.2."""
    if value == gold:
        return True
    places = min(max(0, -value.as_tuple().exponent), max(0, -gold.as_tuple().exponent))
    unit = Decimal(10) ** -places
    return value.quantize(unit) == gold.quantize(unit) and abs(value - gold) <= abs(gold) * Decimal("0.01")


def is_correct(answer: str, gold: Decimal, question: str) -> bool:
    given = {v for _, v in numbers_in(question)}
    found = [v for _, v in numbers_in(answer) if v not in given or v == gold]
    return any(same_figure(v * a, gold * b) for v in found for a in SCALES for b in SCALES if a == 1 or b == 1)


def content_words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]{4,}", text.lower())} - STOP


def pick_tatdqa(questions: list[dict], index: HybridIndex, docs: dict, n_yes: int, n_no: int, seed: int) -> list[dict]:
    """One question per report. An unanswerable item asks a question of a similar report of another company in which
    the question's two rarest content words and the gold figure do not occur."""
    rng = np.random.default_rng(seed)
    usable = [q | {"gold_value": numeric_gold(q)} for q in questions if q["gold"] and q["doc"] in docs]
    by_doc: dict[str, list[dict]] = {}
    for q in usable:
        if q["gold_value"] is not None:
            by_doc.setdefault(q["doc"], []).append(q)
    order = [str(d) for d in rng.permutation(sorted(by_doc))]
    chosen = [by_doc[d][int(rng.integers(len(by_doc[d])))] for d in order]
    out = [{"qid": q["qid"], "kind": "tatdqa", "answerable": True, "group": q["doc"], "question": q["question"],
            "gold": str(q["gold_value"]), "filters": {"doc_id": docs[q["doc"]].doc_id}} for q in chosen[:n_yes]]
    texts = {uid: " ".join(b.text for b in d.blocks) for uid, d in docs.items()}
    words = {uid: content_words(t) for uid, t in texts.items()}
    df = Counter(w for ws in words.values() for w in ws)
    company = {q["doc"]: q["source"].rsplit("_", 1)[0] for q in usable}
    uid_of = {d.doc_id: uid for uid, d in docs.items()}
    used: set[str] = set()
    for q in chosen[n_yes:]:
        if len(out) >= n_yes + n_no:
            break
        rare = sorted((w for w in content_words(q["question"]) if df[w] <= 0.25 * len(docs)), key=lambda w: (df[w], w))[:2]
        if len(rare) < 2:
            continue  # too generic: some other report may well answer it
        for i, _ in index.dense(q["question"], 200):
            uid = uid_of.get(index.chunks[i].doc_id)
            if (uid is None or uid in used or uid not in company or company[uid] == company[q["doc"]] or set(rare) & words[uid]
                    or q["gold_value"] in {v for _, v in numbers_in(texts[uid])}):
                continue
            used.add(uid)
            out.append({"qid": f"{q['qid']}@{uid}", "kind": "tatdqa", "answerable": False, "group": q["doc"],
                        "question": q["question"], "gold": None, "absent_words": rare, "filters": {"doc_id": docs[uid].doc_id}})
            break
    return out


ABSENT_TERMS = ["retention money percentage", "liquidated damages per week of delay", "mobilisation advance",
                "performance bank guarantee amount", "defect liability period in months"]


def pick_synthetic(s: Settings, case_split: str, n: int, seed: int) -> list[dict]:
    """Questions about construction documents: look-ups, products, and contract terms that no document states."""
    rng = np.random.default_rng(seed)
    rows = [json.loads(x) for x in (s.paths.synthetic_dir / "labels.jsonl").read_text(encoding="utf-8").splitlines()]
    cases = [r["case_id"] for r in rows if r["split"] == case_split and r["scenario"] in ("clean", "quantity_mismatch")]
    tools, out = AuditTools(s), []
    for i, cid in enumerate(str(c) for c in rng.permutation(cases)):
        if len(out) >= n:
            break
        lines = tools.audit_case(cid, explain=False).finding.lines
        line = lines[int(rng.integers(len(lines)))] if lines else None
        if not line or not (line.get("measured_qty") and line.get("supported_rate")):
            continue
        qty, rate, item = Decimal(line["measured_qty"]), Decimal(line["supported_rate"]), line.get("description") or line["item_code"]
        if i % 2:
            term = ABSENT_TERMS[(i // 2) % len(ABSENT_TERMS)]
            q, gold = f"What is the {term} in {cid}?", None
        else:
            q, gold = [(f"What quantity of {item} is recorded in the measurement book of {cid}?", qty),
                       (f"What is the work order rate of {item} in {cid}, in INR?", rate),
                       (f"For {cid}, what is the measured quantity of {item} multiplied by its work order rate, in INR?", qty * rate),
                       ][(i // 2) % 3]
        out.append({"qid": f"{cid}-{i}", "kind": "synthetic", "answerable": gold is not None, "group": cid, "question": q,
                    "gold": str(gold) if gold is not None else None, "filters": {"case_id": cid}})
    return out


# ------------------------------------------------------------------------------------------- setup
def prepare(s: Settings, split: str) -> tuple[HybridIndex, dict, list[dict]]:
    docs = load_canonical(build_tatdqa(split, s))
    n_yes, n_no, n_syn = SIZES[split]
    synthetic = pick_synthetic(s, "train" if split == "dev" else "test", n_syn, s.seed)
    folder = s.paths.data_dir / "interim" / "replay_index" / split
    stamp = folder / "cases.json"
    cases = [q["group"] for q in synthetic]
    if stamp.exists() and json.loads(stamp.read_text(encoding="utf-8")) == cases:
        index = HybridIndex.open(folder)
    else:
        ing, count, chunks = AuditTools(s).ingestor, token_counter(), []
        for d in docs.values():
            chunks += structure_chunks(d, count, s.rag.chunk_tokens, s.rag.chunk_overlap)
        for cid in cases:
            for path in sorted((s.paths.synthetic_dir / "cases" / cid).glob("*.*")):
                chunks += document_chunks(path, ing, s, cid)
        index = HybridIndex.build(chunks, folder)
        stamp.write_text(json.dumps(cases), encoding="utf-8")
    questions = pick_tatdqa(tatdqa_questions(split), index, docs, n_yes, n_no, s.seed) + synthetic
    order = np.random.default_rng(s.seed).permutation(len(questions))  # a partial run is a random sample of all groups
    return index, docs, [questions[i] for i in order]


class Rows:
    """Append-only JSONL, keyed by question id. A finished question is never computed twice."""

    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
        self.done = {r["qid"]: r for r in map(json.loads, lines)}

    def add(self, row: dict) -> None:
        with self.path.open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(row) + "\n")
        self.done[row["qid"]] = row


# ------------------------------------------------------------------------------------- calibration
def fit_weights(x: np.ndarray, y: np.ndarray, l2: float = 0.05) -> tuple[np.ndarray, float]:
    """Logistic regression with weights >= 0: better evidence must never lower the confidence."""
    def loss(p):
        z = x @ p[:-1] + p[-1]
        return float(np.mean(np.logaddexp(0, z) - y * z) + l2 * np.sum(p[:-1] ** 2) / 2)

    r = minimize(loss, np.r_[np.ones(x.shape[1]), -1.0], method="L-BFGS-B", bounds=[(0, None)] * x.shape[1] + [(None, None)])
    return r.x[:-1], float(r.x[-1])


def pick_l2(x: np.ndarray, y: np.ndarray, groups: list[str]) -> float:
    """Penalty with the lowest grouped cross-validated log loss. A fixed one would decide how sure the system may ever be."""
    def cv(l2: float) -> float:
        z = np.zeros(len(y))
        for a, b in GroupKFold(min(5, len(set(groups)))).split(x, y, groups):
            w, bias = fit_weights(x[a], y[a], l2)
            z[b] = x[b] @ w + bias
        return float(np.mean(np.logaddexp(0, z) - y * z))

    return min((0.05, 0.02, 0.01, 0.005, 0.002, 0.001), key=cv)


def fit_temperature(z: np.ndarray, y: np.ndarray) -> float:
    r = minimize_scalar(lambda t: float(np.mean(np.logaddexp(0, z / t) - y * z / t)), bounds=(0.25, 10), method="bounded")
    return float(r.x)


def ece(p: np.ndarray, y: np.ndarray, bins: int = 5) -> float:
    cut = np.array_split(np.argsort(p), bins)
    return float(sum(len(i) / len(p) * abs(p[i].mean() - y[i].mean()) for i in cut if len(i)))


def take_shard(questions: list[dict], shard: str | None) -> list[dict]:
    """`shard` = "2/4" takes the second of every four questions. Shards never overlap and together cover everything."""
    if not shard:
        return questions
    part, parts = (int(x) for x in shard.split("/"))
    if not 1 <= part <= parts:
        raise ValueError(f"shard {shard}: the part must lie between 1 and {parts}")
    return questions[part - 1::parts]


def fit_trace_model(s: Settings, index: HybridIndex, docs: dict) -> tuple[TraceModel, dict]:
    """Self-supervised: learn successful dev retrievals, then check that questions put to a wrong report look unusual."""
    qs = [q for q in tatdqa_questions("dev", s) if q["gold"] and q["doc"] in docs]
    pdfs = s.paths.data_dir / "interim" / "tatdqa" / "dev"
    rel = relevance(index.chunks, {d.doc_id: u for u, d in docs.items()} | {c.doc_id: "-" for c in index.chunks if c.case_id}, qs,
                    {u: page_words(pdfs / f"{u}.pdf") for u in docs})
    pos = {c.chunk_id: i for i, c in enumerate(index.chunks)}
    uids, rng = sorted(docs), np.random.default_rng(s.seed)
    held = {str(u) for u in rng.permutation(uids)[: len(uids) // 4]}
    good, good_held, wrong_held = [], [], []
    for q, per_gold in zip(qs, rel, strict=True):
        hits = index.search(q["question"], None, s.rag.mode, {"doc_id": docs[q["doc"]].doc_id}).hits
        if any(pos[h.chunk.chunk_id] in g for h in hits for g in per_gold):
            (good_held if q["doc"] in held else good).append(trace_features(hits))
        if q["doc"] in held:
            other = str(rng.choice([u for u in uids if u != q["doc"]]))
            wrong = index.search(q["question"], None, s.rag.mode, {"doc_id": docs[other].doc_id}).hits
            if wrong:
                wrong_held.append(trace_features(wrong))
    model = TraceModel(s.seed).fit(np.array(good))
    a, b = model.score(np.array(good_held)), model.score(np.array(wrong_held))
    auc = roc_auc_score(np.r_[np.ones(len(a)), np.zeros(len(b))], np.r_[a, b])
    return model, {"fit_traces": len(good), "held_out_successful": len(a), "held_out_wrong_report": len(b),
                   "auroc_successful_vs_wrong_report": round(float(auc), 4)}


def calibrate(s: Settings, limit: int | None = None, shard: str | None = None) -> dict:
    """With `shard` only the drafts are written and nothing is fitted; the JSONL files can be merged later."""
    index, docs, questions = prepare(s, "dev")
    questions = take_shard(questions, shard)
    folder = s.paths.models_dir / "replay"
    trace, trace_stats = fit_trace_model(s, index, docs)
    trace.save(folder / "trace_autoencoder.json")
    log.info(f"trace model: {trace_stats}")
    graph = AuditGraph(index, Router(s), replay=ReplayEngine(Calibration(), trace), settings=s)
    rows = Rows(s.paths.data_dir / "interim" / "replay" / "dev.jsonl")
    for n, q in enumerate(questions[:limit], 1):
        if q["qid"] not in rows.done:
            r = graph.run(q["question"], None, q["filters"], max_retries=0)
            v = r["verdict"]
            released = bool(v.get("claims")) and any(t.get("evidence_found") for t in r["trace"])
            draft = " ".join(c["text"] for c in v.get("claims", []))
            ok = q["answerable"] and is_correct(draft, Decimal(q["gold"]), q["question"])
            rows.add(q | {"features": list(v["features"].values()), "asserted": released and not REFUSAL.search(draft), "correct": ok,
                          "draft": draft, "writer": next((m["model"] for m in r["llm"] if m["role"] == "reason"), None),
                          "seconds": sum(m["seconds"] for m in r["llm"])})
            log.info(f"dev {n}/{len(questions)} answerable={q['answerable']} asserted={released} correct={ok}: {draft[:90]}")
    index.close()
    if shard:
        return {"shard": shard, "questions": len(questions[:limit])}
    used = [rows.done[q["qid"]] for q in questions[:limit] if q["qid"] in rows.done]
    fit = [r for r in used if r["asserted"]]
    x, y = np.array([r["features"] for r in fit]), np.array([float(r["correct"]) for r in fit])
    groups = [r["group"] for r in fit]
    oof, l2 = np.zeros(len(y)), pick_l2(x, y, groups)
    for a, b in GroupKFold(min(5, len(set(groups)))).split(x, y, groups):
        w, bias = fit_weights(x[a], y[a], l2)
        oof[b] = x[b] @ w + bias
    temperature = fit_temperature(oof, y)
    p = 1 / (1 + np.exp(-oof / temperature))
    w, bias = fit_weights(x, y, l2)
    low = WRONG_ANSWER_COST / (1 + WRONG_ANSWER_COST)
    cal = Calibration([round(float(v), 4) for v in w], round(bias, 4), round(temperature, 4), 0.80, round(low, 4),
                      f"TAT-DQA dev + synthetic train, {len(fit)} asserted drafts")
    writers = Counter(r.get("writer") or s.llm.roles["reason"][0] for r in used)
    if len(writers) > 1:
        raise SystemExit(f"The dev answers come from different writers: {dict(writers)}. Remove {rows.path} and start again.")
    writer = next(iter(writers))
    cal.save(folder / "calibration.json", writer)
    curve = [{"threshold": t, "released": int((p >= t).sum()), "wrong_share": round(float(1 - y[p >= t].mean()), 4) if (p >= t).any()
              else None} for t in (0.0, 0.4, 0.5, 0.6, 0.6667, 0.7, 0.8)]
    out = {"questions": len(used), "asserted": len(fit), "asserted_correct": int(y.sum()), "weights": cal.weights, "bias": cal.bias,
           "l2": l2, "highest_confidence": round(float(cal.confidence(np.ones(3))[0]), 4), "temperature": cal.temperature,
           "high": cal.high, "low": cal.low, "cv_auroc": round(float(roc_auc_score(y, p)), 4),
           "cv_ece": round(ece(p, y), 4), "cv_brier": round(float(np.mean((p - y) ** 2)), 4),
           "brier_of_base_rate": round(float(y.mean() * (1 - y.mean())), 4), "cv_release_curve": curve, "trace_model": trace_stats,
           "writer": writer}
    if limit is None:
        (s.paths.reports_dir / "metrics" / "replay_calibration.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
        with mlflow_run("replay_calibration", "tatdqa_dev") as run:
            if run is not None:
                import mlflow

                mlflow.log_metrics({k: v for k, v in out.items() if isinstance(v, (int, float))})
    return out


# ------------------------------------------------------------------------------------------- EXP-4
def answer_single(graph: AuditGraph, index: HybridIndex, s: Settings, q: dict) -> dict:
    t = time.perf_counter()
    chunks = [h.chunk for h in index.search(q["question"], None, s.rag.mode, q["filters"]).hits]
    text, version = render("single_pass_answer", evidence=evidence_block(chunks), question=q["question"])
    r = graph.router.ask("reason", "You are a financial auditing assistant. Answer only from the evidence. If the evidence does not "
                         "contain the answer, say that it is not stated.", text, FreeAnswer, version)
    answer = r.parsed.answer.strip()
    cited = parse_refs(r.parsed.citations, len(chunks)) or list(range(len(chunks)))
    claims = verify_claims([(c, cited) for c in split_claims(answer)], chunks, [], q["question"]) if answer else []
    return {"answer": answer, "released": bool(answer), "seconds": time.perf_counter() - t if not r.cached else None,
            "supported": _supported([c.to_dict() for c in claims]), "llm_calls": 1}


def _supported(claims: list[dict]) -> float | None:
    """Share of claims whose figures are grounded and which the NLI model does not reject."""
    return float(np.mean([c["numbers_ok"] and c["entailment"] >= 0.5 for c in claims])) if claims else None


def answer_graph(graph: AuditGraph, q: dict) -> dict:
    t = time.perf_counter()
    r = graph.run(q["question"], None, q["filters"])
    calls = [m for m in r["llm"] if m["role"] == "reason"]
    return {"answer": r["answer"] if r["status"] == "ANSWERED" else "", "released": r["status"] == "ANSWERED",
            "elapsed": time.perf_counter() - t, "cached_calls": sum(m["cached"] for m in calls), "llm_calls": len(calls),
            "llm_seconds": sum(m["seconds"] for m in calls), "confidence": r["confidence"], "replays": r["replay_count"],
            "causes": [x["cause"] for x in r["trace"] if x["node"] == "replay"],
            "supported": _supported((r["verdict"] or {}).get("claims") or []) if r["status"] == "ANSWERED" else None}


def grade(row: dict, q: dict) -> dict:
    asserted = row["released"] and not REFUSAL.search(row["answer"])
    correct = bool(asserted and q["answerable"] and is_correct(row["answer"], Decimal(q["gold"]), q["question"]))
    return row | {"asserted": asserted, "correct": correct, "hallucinated": asserted and not correct}


def run_exp4(s: Settings, limit: int | None = None, shard: str | None = None) -> dict:
    """`shard` = "2/4" answers every fourth question only and writes no report; its JSONL file can be merged later."""
    if not set(s.llm.roles["reason"]) & set(Calibration.load_all(s.paths.models_dir / "replay" / "calibration.json")):
        raise SystemExit("No calibration for this writer. Run `proofcell replay calibrate` first")
    index, _, questions = prepare(s, "test")
    router = Router(s)
    full = AuditGraph(index, router, settings=s)
    plain = AuditGraph(index, router, replay=NoVerification(), nli=lambda pairs: np.zeros((len(pairs), 2)), settings=s)
    rows = Rows(s.paths.data_dir / "interim" / "replay" / "test.jsonl")
    questions = take_shard(questions, shard)
    for n, q in enumerate(questions[:limit], 1):
        if q["qid"] in rows.done:
            continue
        single, math, replay = answer_single(full, index, s, q), answer_graph(plain, q), answer_graph(full, q)
        # The first draft is identical in both graph arms and comes from the cache the second time: add its model time back.
        math["seconds"] = math["elapsed"] if not math["cached_calls"] else None
        replay["seconds"] = replay["elapsed"] + math["llm_seconds"] if math["seconds"] is not None else None
        rows.add(q | {"single": single, "math": math, "replay": replay})
        log.info(f"test {n}/{len(questions)} gold={q['gold']} | {single['answer'][:60]!r} | {math['answer'][:60]!r} | "
                 f"{replay['answer'][:60]!r} ({replay['replays']} replays)")
    index.close()
    data = [rows.done[q["qid"]] for q in questions[:limit] if q["qid"] in rows.done]
    if shard:
        return {"shard": shard, "questions": len(data)}
    result = summarise(data, s)
    result["platform"] = {"cpu_count": os.cpu_count(), "machine": platform.platform()}
    if limit is None:
        _write(s, result, data)
    return result


def summarise(data: list[dict], s: Settings) -> dict:
    graded = {a: [grade(d[a], d) for d in data] for a in ARMS}
    yes, no = np.array([d["answerable"] for d in data]), np.array([not d["answerable"] for d in data])
    kinds, groups = np.array([d["kind"] for d in data]), np.array([d["group"] for d in data])
    col = {a: {k: np.array([bool(r[k]) for r in g], float) for k in ("asserted", "correct", "hallucinated")} for a, g in graded.items()}

    def block(mask: np.ndarray) -> dict:
        out = {}
        for a in ARMS:
            c, m_yes, m_no = col[a], mask & yes, mask & no
            sec = [r["seconds"] for r, m in zip(graded[a], mask, strict=True) if m and r["seconds"] is not None]
            # The math arm runs without the language check, so it has no value here
            sup = [r["supported"] for r, m in zip(graded[a], mask, strict=True)
                   if a != "math" and m and r["asserted"] and r["supported"] is not None]
            released = c["asserted"][mask].sum()
            out[a] = {"hallucination_rate": float(c["hallucinated"][mask].mean()),
                      "wrong_among_answers": float(c["hallucinated"][mask].sum() / released) if released else None,
                      "numerical_exact_match": float(c["correct"][m_yes].mean()) if m_yes.any() else None,
                      "abstention_accuracy": float(1 - c["asserted"][m_no].mean()) if m_no.any() else None,
                      "abstained_on_answerable": float(1 - c["asserted"][m_yes].mean()) if m_yes.any() else None,
                      "supported_claims": float(np.mean(sup)) if sup else None,
                      "net_benefit": float((c["correct"] - WRONG_ANSWER_COST * c["hallucinated"])[mask].mean()),
                      "median_seconds": float(np.median(sec)) if sec else None, "answers": int(released)}
        return out

    def compare(a: str, b: str) -> dict:
        out = {}
        for name, key, mask, sign in (("hallucination_rate", "hallucinated", yes | no, 1), ("abstention_accuracy", "asserted", no, -1),
                                      ("numerical_exact_match", "correct", yes, 1)):
            d = (sign * (col[b][key] - col[a][key]))[mask]
            boot = cluster_bootstrap(groups[mask], lambda i, d=d: float(d[i].mean()), s.anomaly.bootstrap_resamples, s.seed)
            test = mcnemar_exact(np.zeros(mask.sum()), col[a][key][mask], col[b][key][mask])
            out[name] = {"difference": float(d.mean()), "ci95": boot["ci95"], "mcnemar_p": test["p_value"],
                         "changed_pairs": test["only_a_correct"] + test["only_b_correct"]}
        return out

    main, overall = compare("single", "replay"), block(yes | no)
    causes = Counter(c for d in data for c in d["replay"]["causes"])
    changed = Counter(("fixed" if b["correct"] and not a["correct"] else "withdrawn, was wrong" if a["hallucinated"] and not b["asserted"]
                       else "withdrawn, was correct" if a["correct"] and not b["asserted"] else "broken" if a["correct"] else "other")
                      for a, b in zip(graded["math"], graded["replay"], strict=True)
                      if (a["correct"], a["asserted"]) != (b["correct"], b["asserted"]))
    return {"questions": len(data), "answerable": int(yes.sum()), "unanswerable": int(no.sum()), "writer": s.llm.roles["reason"],
            "overall": overall, **{k: block(kinds == k) for k in ("tatdqa", "synthetic") if (kinds == k).any()},
            "replay_vs_single": main, "replay_vs_math": compare("math", "replay"), "math_vs_single": compare("single", "math"),
            "replay_causes": dict(causes), "effect_of_verification": dict(changed),
            "h3_supported": main["hallucination_rate"]["ci95"][1] < 0 and main["abstention_accuracy"]["ci95"][0] > 0
            and overall["replay"]["net_benefit"] > 0}


def _fmt(v, pct: bool = True) -> str:
    return "–" if v is None else f"{v:.1%}" if pct else f"{v:.0f} s"


def _table(block: dict) -> str:
    cols = [("hallucination_rate", True), ("wrong_among_answers", True), ("numerical_exact_match", True), ("abstention_accuracy", True),
            ("abstained_on_answerable", True), ("net_benefit", True), ("supported_claims", True), ("median_seconds", False)]
    lines = ["| Arm | Answers | Hallucination rate | Wrong among answers | Numerical exact match | Abstention accuracy | Abstained though answerable | "
             "Net benefit | Supported claims (automatic) | Median time |", "|---|---|---|---|---|---|---|---|---|---|"]
    for a, label in ARMS.items():
        lines.append(f"| {label} | {block[a]['answers']} | " + " | ".join(_fmt(block[a][k], p) for k, p in cols) + " |")
    return "\n".join(lines)


def _compare(block: dict) -> str:
    lines = ["| Metric | Difference | 95% CI | McNemar p | Changed pairs |", "|---|---|---|---|---|"]
    for k, v in block.items():
        lines.append(f"| {k.replace('_', ' ')} | {v['difference']:+.1%} | [{v['ci95'][0]:+.1%}, {v['ci95'][1]:+.1%}] | "
                     f"{v['mcnemar_p']:.4f} | {v['changed_pairs']} |".replace(" 0.0000 ", " < 0.0001 "))
    return "\n".join(lines)


def _write(s: Settings, r: dict, data: list[dict]) -> None:
    metrics = s.paths.reports_dir / "metrics"
    (metrics / "exp4_replay.json").write_text(json.dumps(r, indent=2), encoding="utf-8")
    c = json.loads((metrics / "replay_calibration.json").read_text(encoding="utf-8"))
    curve = "\n".join(f"| {x['threshold']:.2f} | {x['released']} | {_fmt(x['wrong_share'])} |" for x in c["cv_release_curve"])
    verdict = ("**H3 is supported**: the hallucination interval lies below zero, the abstention interval above zero, and answering pays off."
               if r["h3_supported"] else
               "**H3 is not supported** under the pre-registered rule (hallucination interval below zero, abstention interval above zero, "
               "positive net benefit).")
    causes = ", ".join(f"{k.replace('_', ' ').lower()} {v}" for k, v in sorted(r["replay_causes"].items(), key=lambda x: -x[1])) or "none"
    effect = ", ".join(f"{k}: {v}" for k, v in r["effect_of_verification"].items()) or "none"
    text = f"""# Phase 9: RAG Replay and EXP-4

Generated by `proofcell replay calibrate` and `proofcell replay eval`. All three arms use the same model (`{'`, `'.join(r['writer'])}`,
first available) and the same retrieval, so the differences come from the pipeline around the model, not from the model.

## Calibration (dev only)

{c['questions']} dev questions gave {c['asserted']} drafts that assert an answer, {c['asserted_correct']} of them correct.

    C = sigmoid(({c['weights'][0]:.2f} * mean P_NLI + {c['weights'][1]:.2f} * V_num + {c['weights'][2]:.2f} * S_trace {c['bias']:+.2f}) / {c['temperature']:.2f})

| Check (grouped 5-fold, out of fold) | Value |
|---|---|
| AUROC, correct against wrong drafts | {c['cv_auroc']:.3f} |
| Expected calibration error | {c['cv_ece']:.3f} |
| Brier score (always guessing the base rate) | {c['cv_brier']:.3f} ({c['brier_of_base_rate']:.3f}) |
| Trace autoencoder: AUROC, successful retrieval against wrong report | {c['trace_model']['auroc_successful_vs_wrong_report']:.3f} |

| Release at C >= | Drafts released | Wrong among them |
|---|---|---|
{curve}

Answer at once at C >= {c['high']:.2f} (the blueprint's value). After the last replay, answer at C >= {c['low']:.2f}, which is the
break-even point when a wrong figure costs twice what a correct one earns. Neither threshold was tuned.

## EXP-4 (test only)

{r['questions']} questions: {r['answerable']} answerable, {r['unanswerable']} unanswerable, from TAT-DQA test and synthetic test cases.

{_table(r['overall'])}

RAG Replay against the single LLM (paired, cluster bootstrap, {s.anomaly.bootstrap_resamples} resamples; exact McNemar test):

{_compare(r['replay_vs_single'])}

{verdict}

RAG Replay against the same pipeline without verification (what verification itself adds):

{_compare(r['replay_vs_math'])}

Diagnosed causes of replays: {causes}. Effect of verification on single answers: {effect}.

### TAT-DQA

{_table(r['tatdqa'])}

### Synthetic construction documents

{_table(r['synthetic'])}

## How to read this

- **Hallucination rate** counts asserted answers that are wrong or that answer an unanswerable question, over all questions.
  A system can lower it by refusing more often, so exact match and "abstained though answerable" belong next to it.
- **Net benefit** per 100 questions: a correct figure earns 1, a wrong one costs {WRONG_ANSWER_COST:.0f}, an abstention 0. A system that never
  answers scores 0, so only a positive value shows that answering is worthwhile.
- Unanswerable TAT-DQA questions are put to a similar report of another company in which the question's two rarest content
  words and the gold figure do not occur. Synthetic ones ask for contract terms that no document states.
- Grading is numeric and automatic: an answer is correct if it contains the gold figure at the coarser written precision. Signs
  and scale words are ignored, and restating the working next to a figure is not penalised.
- "Supported claims" uses the system's own checks, so it favours the proposed arm by construction. It is a diagnostic, not
  evidence for H3. The math arm runs without the language check and has no value. The metric stands in for RAGAS faithfulness, which needs a strong judge model and therefore an API key.
- Ran on `{r['platform']['machine']}` with {r['platform']['cpu_count']} CPU threads. Times are comparable between the arms, not with other reports.
- Small local model, one question per report: absolute numbers would be higher with a hosted model.
"""
    (s.paths.reports_dir / "phase9_rag_replay_report.md").write_text(text, encoding="utf-8", newline="\n")
    with (metrics / "exp4_rows.jsonl").open("w", encoding="utf-8", newline="\n") as f:  # every graded answer, for inspection
        for d in data:
            f.write(json.dumps({k: d[k] for k in ("qid", "kind", "answerable", "question", "gold")} | {
                a: {k: grade(d[a], d)[k] for k in ("answer", "asserted", "correct")} for a in ARMS}, ensure_ascii=False) + "\n")
    with mlflow_run("exp4_replay", "tatdqa_test_synthetic") as run:
        if run is not None:
            import mlflow

            for a in ARMS:
                mlflow.log_metrics({f"{a}.{k}": v for k, v in r["overall"][a].items() if v is not None})
