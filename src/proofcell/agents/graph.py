"""Bounded LangGraph workflow (Blueprint Figure 5).

    supervisor -> retrieve -> numeric -> [supplement search] -> [visual check] -> draft -> verify
    verify -> report            confidence is high enough
    verify -> replay -> retrieve   at most `max_retries` times, with a fix chosen from the diagnosis
    verify -> abstain           retries used up and still unproven

A case audit takes its conclusion from the rule engine, never from a language model. The model writes
answers to free questions, and each of its claims must survive `verify`. Every result ends as
PENDING_HUMAN_REVIEW: the graph recommends, a person decides.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from typing import Any

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from proofcell.agents.rag_replay import CAUSES, ReplayEngine, replay_plan
from proofcell.agents.state import AuditState
from proofcell.agents.tools import CASE_ID, AuditTools, CaseAudit, crop_png
from proofcell.agents.verify import UNRESOLVED, split_claims, verify_claims
from proofcell.core.config import Settings, get_settings
from proofcell.core.exceptions import EvidenceError
from proofcell.core.logger import get_logger
from proofcell.core.money import format_inr, group_amounts
from proofcell.llm.math_sandbox import CalcCall, CalcResult, execute
from proofcell.llm.router import LLMUnavailableError, Router, render
from proofcell.rag.chunker import Chunk
from proofcell.rag.retriever import Hit, HybridIndex
from proofcell.security.untrusted import injection_hits, wrap

log = get_logger("agents")
ABSTAIN_TEXT = "Insufficient verified evidence to confirm this claim."
AUDIT_WORDS = ("audit", "discrepan", "overcharg", "overbill", "anomal", "suspicious", "check", "verify", "review", "flag")
# These also occur in plain lookups ("the approved rate"), so one of them is not enough in a what/which/who question.
WEAK_AUDIT_WORDS = ("support", "match", "approve", "pay", "claim", "correct", "exceed", "differ")
LOOKUP = re.compile(r"(what|which|who|whom|whose|when|where|how|list|show|name|give)\b", re.I)
LABEL = {"CONFIRMED_CALCULATION_DISCREPANCY": "Confirmed calculation discrepancy",
         "POSSIBLE_DOCUMENTATION_ISSUE": "Possible documentation issue", "SUSPECTED_ANOMALY": "Suspected anomaly",
         "NO_DISCREPANCY": "No discrepancy found", "INSUFFICIENT_EVIDENCE": "Insufficient evidence"}


def wants_audit(query: str) -> bool:
    """Does the user want the case audited, rather than one fact read from its documents?"""
    q = query.lower().strip()
    weak = sum(w in q for w in WEAK_AUDIT_WORDS)
    return any(w in q for w in AUDIT_WORDS) or weak >= (2 if LOOKUP.match(q) else 1)


class Decomposition(BaseModel):
    queries: list[str] = Field(min_length=1, max_length=3)


class GroundedAnswer(BaseModel):
    """Field order is generation order under a JSON grammar: look first, judge last."""

    quotes: list[str] = Field(max_length=6)
    calculations: list[CalcCall] = Field(max_length=6)
    answer: str
    citations: list[str] = Field(max_length=6)
    evidence_found: bool


class CriticVerdict(BaseModel):
    verdict: str
    reason: str = ""


class VisualReading(BaseModel):
    reading: str = ""
    legible: bool = False


def evidence_block(chunks: list[Chunk]) -> str:
    return "\n".join(wrap(c.index_text, f"E{i}", c.page_num, c.doc_type) for i, c in enumerate(chunks, 1))


def citation(i: int, c: Chunk) -> dict:
    return {"ref": f"E{i + 1}", "doc_id": c.doc_id, "page": c.page_num, "bbox": c.bbox, "cells": c.cells or None,
            "doc_type": c.doc_type, "case_id": c.case_id, "filename": c.filename, "text": c.text[:600],
            "ocr_confidence": c.ocr_confidence}


class AuditGraph:
    """Owns the tools; `run()` executes one request through the compiled graph."""

    def __init__(self, index: HybridIndex | None = None, router: Router | None = None, tools: AuditTools | None = None,
                 replay: ReplayEngine | None = None, nli: Callable | None = None, settings: Settings | None = None):
        self.s = settings or get_settings()
        self.index, self.router, self.nli = index, router or Router(self.s), nli
        self.tools = tools or AuditTools(self.s)
        self.replay_engine = replay or ReplayEngine()
        self.graph = self._build()

    def _build(self):
        g = StateGraph(AuditState)
        for name in ("supervisor", "retrieve", "numeric", "supplement", "visual", "draft", "verify", "replay", "abstain", "report"):
            g.add_node(name, self._timed(name, getattr(self, f"_{name}")))
        g.add_edge(START, "supervisor")
        g.add_edge("supervisor", "retrieve")
        g.add_edge("retrieve", "numeric")
        g.add_conditional_edges("numeric", self._after_numeric, ["supplement", "visual", "draft"])
        g.add_conditional_edges("supplement", self._after_supplement, ["visual", "draft"])
        g.add_edge("visual", "draft")
        g.add_edge("draft", "verify")
        g.add_conditional_edges("verify", lambda s: s["action"], {"answer": "report", "replay": "replay", "abstain": "abstain"})
        g.add_edge("replay", "retrieve")
        g.add_edge("report", END)
        g.add_edge("abstain", END)
        return g.compile()

    @staticmethod
    def _timed(name: str, fn: Callable[[AuditState], dict]) -> Callable[[AuditState], dict]:
        def node(state: AuditState) -> dict:
            start = time.perf_counter()
            out = fn(state)
            detail = out.pop("_detail", {})
            return {**out, "trace": [{"node": name, "attempt": state.get("retry_count", 0),
                                      "ms": round((time.perf_counter() - start) * 1000), **detail}]}
        return node

    # ------------------------------------------------------------------------------------ nodes
    def _supervisor(self, st: AuditState) -> dict:
        query = st["query"].strip()
        found = CASE_ID.search(query)
        case_id = (st.get("case_id") or (found.group(0) if found else "")).upper() or None
        filters = {k: v for k, v in (st.get("filters") or {}).items() if v}
        if case_id:
            filters["case_id"] = case_id
        audit = bool(case_id or st.get("uploads")) and wants_audit(query)
        queries, meta = [query], []
        multi = not audit and (" and " in query.lower() or query.count("?") > 1) and len(query.split()) > 14
        if multi and self.router.available("decompose"):
            try:
                text, version = render("decompose", question=query)
                r = self.router.ask("decompose", "You plan searches for a financial auditor.", text, Decomposition, version,
                                    max_tokens=200)
                queries = [query, *[q for q in r.parsed.queries if q.strip() and q != query]][:3]
                meta = [{"role": "decompose", **r.meta()}]
            except LLMUnavailableError:
                pass
        intent = "case_audit" if audit else "document_question"
        return {"case_id": case_id, "intent": intent, "queries": queries, "retry_count": 0, "llm": meta,
                "max_retries": st.get("max_retries", self.s.agents.max_retries),
                "search": {"query": query, "filters": filters, "expand": 1, "whole_page": False, "feedback": ""},
                "_detail": {"intent": intent, "case_id": case_id, "queries": queries}}

    def _retrieve(self, st: AuditState) -> dict:
        plan = st["search"]
        if self.index is None:
            return {"hits": [], "_detail": {"error": "no index"}}
        queries = [plan["query"], *st["queries"][1:]]
        merged: dict[str, Hit] = {}
        traces = []
        for q in queries:
            r = self.index.search(q, None, self.s.rag.mode, plan["filters"], plan["expand"])
            traces.append(r.trace())
            for h in r.hits:
                if h.chunk.chunk_id not in merged or h.score > merged[h.chunk.chunk_id].score:
                    merged[h.chunk.chunk_id] = h
        limit = self.s.rag.final_k + (2 if st["retry_count"] else 0)
        hits = sorted(merged.values(), key=lambda h: -h.score)[:limit]
        return {"hits": hits, "_detail": {"retrieval": traces, "whole_page": plan["whole_page"]}}

    def _numeric(self, st: AuditState) -> dict:
        """Deterministic three-way match and ML anomaly score. Runs once; a replay does not change it."""
        if st["intent"] != "case_audit" or st.get("audit") is not None:
            return {}
        try:
            up = st.get("uploads")
            audit = (self.tools.audit_uploads("Uploaded documents", up["paths"], up["earlier"]) if up else
                     self.tools.audit_case(st["case_id"], st.get("use_scan", False)))
        except EvidenceError as exc:
            return {"audit": None, "missing": exc.missing or [str(exc)], "_detail": {"error": str(exc)}}
        return {"audit": audit, "_detail": {"status": audit.finding.status, "category": audit.finding.category,
                                            "codes": audit.finding.codes, "anomaly": audit.anomaly}}

    def _after_numeric(self, st: AuditState) -> str:
        audit: CaseAudit | None = st.get("audit")
        if audit is None:
            return "draft"
        rate_problem = {"rate_mismatch", "missing_referenced_supplement"} & set(audit.finding.codes)
        if rate_problem and "supplement_search" not in st:
            return "supplement"
        return self._after_supplement(st)

    @staticmethod
    def _after_supplement(st: AuditState) -> str:
        audit: CaseAudit = st["audit"]
        return "visual" if audit.finding.category == "UNVERIFIED_OCR_READING" and "visual" not in st else "draft"

    def _supplement(self, st: AuditState) -> dict:
        """Before a rate difference is reported, look for a rate-revision agreement that would explain it."""
        wo = st["audit"].evidence.get("work_order")
        wo_no = wo.value("wo_no") if wo else ""
        query = f"supplementary rate revision agreement revised rate {wo_no}"
        found = self.index.search(query, 3, "rrf", {"doc_type": "supplement"}).hits if self.index else []
        same = [h for h in found if h.chunk.case_id == st["case_id"] or (wo_no and wo_no in h.chunk.text)]
        result = {"query": query, "found": bool(same), "documents": sorted({h.chunk.doc_id for h in same})}
        return {"supplement_search": result, "_detail": result}

    def _visual(self, st: AuditState) -> dict:
        """Ask a vision model to read the crops both OCR readers disagreed on. Advisory: it never clears a check."""
        audit: CaseAudit = st["audit"]
        path = self.tools.scan_path(audit.case_id)
        out = []
        if path and self.router.available("vision"):
            for e in [e for r in audit.finding.unverified for e in r["evidence"] if e.get("verified") is False][:4]:
                try:
                    text, version = render("visual_check")
                    r = self.router.ask("vision", "You read numbers from document crops.", text, VisualReading, version,
                                        images=[crop_png(path, e["page"], e["bbox"])], max_tokens=100)
                    out.append({"bbox": e["bbox"], "ocr": e["text"], "second_reader": e.get("second_reading"),
                                "vision": r.parsed.reading, "legible": r.parsed.legible, "model": r.model})
                except LLMUnavailableError:
                    break
        return {"visual": out, "_detail": {"crops_read": len(out)}}

    def _draft(self, st: AuditState) -> dict:
        if st["intent"] == "case_audit":
            return self._draft_case(st)
        hits = st["hits"]
        if not hits:
            return {"claims": [], "evidence_found": False, "draft": "", "calculations": [], "_detail": {"writer": "none"}}
        chunks = self._context(st)
        user, version = render("grounded_answer", evidence=evidence_block(chunks), question=st["query"],
                               feedback=st["search"]["feedback"])
        system, _ = render("financial_auditor_system")
        try:
            r = self.router.ask("reason", system, user, GroundedAnswer, version)
        except LLMUnavailableError as exc:
            log.warning(f"no reasoning model: {exc}")
            return {"claims": [], "evidence_found": False, "draft": "", "calculations": [],
                    "missing": ["a language model (set an API key in .env or start Ollama)"], "_detail": {"writer": "unavailable"}}
        g: GroundedAnswer = r.parsed
        calcs, problems = run_calculations(g.calculations)
        answer = substitute(g.answer, calcs)
        cited = parse_refs(g.citations, len(chunks)) or locate_quotes(g.quotes, chunks)
        return {"claims": [(c, cited) for c in split_claims(answer)], "evidence_found": g.evidence_found and bool(answer.strip()),
                "draft": answer, "calculations": calcs, "llm": [*st.get("llm", []), {"role": "reason", **r.meta()}],
                "_detail": {"writer": r.model, "cached": r.cached, "calculations": [c.model_dump() for c in calcs],
                            "calculation_errors": problems, "evidence_found": g.evidence_found}}

    def _context(self, st: AuditState) -> list[Chunk]:
        """Child passages, or their whole parent page when the diagnosis said the passage was too narrow."""
        chunks = [h.chunk for h in st["hits"]]
        if not st["search"]["whole_page"] or self.index is None:
            return chunks
        out = []
        for c in chunks[:2]:
            family_ = [x for x in self.index.chunks if x.parent_id == c.parent_id]
            text = "\n".join(x.text for x in family_)
            out.append(c.model_copy(update={"text": text, "regions": [r for x in family_ for r in x.regions]}))
        unique = {c.parent_id: c for c in out}
        return list(unique.values())

    def _draft_case(self, st: AuditState) -> dict:
        audit: CaseAudit | None = st.get("audit")
        if audit is None:
            return {"claims": [], "evidence_found": False, "draft": "", "calculations": [], "_detail": {"writer": "rules"}}
        text = case_narrative(audit, st.get("supplement_search"))
        calcs = [CalcResult(operation=c["operation"], operands=c["operands"], result=c["result"], display=c["result"], unit="INR")
                 for c in audit.finding.calculations]
        return {"claims": [], "evidence_found": audit.finding.status != "ABSTAIN", "draft": text, "calculations": calcs,
                "missing": audit.finding.missing, "_detail": {"writer": "rules"}}

    def _verify(self, st: AuditState) -> dict:
        if st["intent"] == "case_audit":
            return self._verify_case(st)
        chunks = self._context(st) if st["hits"] else []
        claims = verify_claims(st["claims"], chunks, st["calculations"], st["query"], self.nli) if st["claims"] else []
        critic = self._critic(st, claims, chunks)
        page = "\n".join(c.text for c in self.index.chunks if c.parent_id in {x.parent_id for x in chunks}) if self.index else ""
        v = self.replay_engine.judge(claims, st["hits"], st["retry_count"], st["max_retries"],
                                     st["evidence_found"] and critic.get("verdict") != "contradicted", page,
                                     next((m["model"] for m in reversed(st.get("llm", [])) if m["role"] == "reason"), None))
        if "a language model" in " ".join(st.get("missing") or []):
            v.action = "abstain"  # searching again cannot replace a missing model
        verdict = {**v.to_dict(), "critic": critic}
        return {"verdict": verdict, "action": v.action, "confidence": v.confidence, "_detail": {"verdict": verdict}}

    def _critic(self, st: AuditState, claims, chunks) -> dict:
        """Second opinion from another model family, when one is configured. NLI always runs."""
        writer = next((m for m in reversed(st.get("llm", [])) if m["role"] == "reason"), None)
        if not claims or writer is None:
            return {}
        from proofcell.llm.clients import family

        try:
            text, version = render("critic", evidence=evidence_block(chunks), claim=st["draft"])
            r = self.router.ask("critic", "You are an independent audit reviewer.", text, CriticVerdict, version,
                                exclude_family=family(writer["model"]), max_tokens=150)
            return {"verdict": r.parsed.verdict, "reason": r.parsed.reason[:300], **r.meta()}
        except LLMUnavailableError:
            return {}

    def _verify_case(self, st: AuditState) -> dict:
        """The rule engine's figures are recomputed from its trace before they are reported."""
        audit: CaseAudit | None = st.get("audit")
        if audit is None or audit.finding.status == "ABSTAIN":
            verdict = {"confidence": 0.0, "action": "abstain", "cause": "OCR_NOISE" if audit and audit.finding.unverified
                       else "MISSING_EVIDENCE"}
            return {"verdict": verdict, "action": "abstain", "confidence": 0.0, "_detail": {"verdict": verdict}}
        mismatched = []
        for c in audit.finding.calculations:
            again = execute(CalcCall(operation=c["operation"], operands=c["operands"]))
            if again.result != c["result"]:
                mismatched.append(c["label"])
        located = all(r["evidence"] or r["code"] == "duplicate_document_hash" for r in audit.finding.reasons)
        ok = not mismatched and located
        verdict = {"confidence": 1.0 if ok else 0.0, "action": "answer" if ok else "abstain", "cause": None if ok else
                   "ARITHMETIC_ERROR", "recomputed": len(audit.finding.calculations), "mismatched": mismatched,
                   "basis": "deterministic rules; every figure recomputed and located"}
        return {"verdict": verdict, "action": verdict["action"], "confidence": verdict["confidence"], "_detail": {"verdict": verdict}}

    def _replay(self, st: AuditState) -> dict:
        cause = st["verdict"]["cause"]
        claims = verify_claims([], [], []) if not st["claims"] else [_claim(c) for c in st["verdict"]["claims"]]
        plan = replay_plan(cause, st["query"], claims, st["search"]["filters"], st["search"]["expand"])
        return {"search": plan, "retry_count": st["retry_count"] + 1, "_detail": {"cause": cause, "why": CAUSES[cause], "plan": plan}}

    def _abstain(self, st: AuditState) -> dict:
        cause = st["verdict"].get("cause") or "MISSING_EVIDENCE"
        missing = list(st.get("missing") or []) or [CAUSES[cause]]
        audit: CaseAudit | None = st.get("audit")
        # Every figure was found, only the calibrated confidence is too low: a person may see the draft, marked as withheld.
        checked = (st["verdict"].get("features") or {}).get("numbers_verified") == 1.0 and st.get("evidence_found") \
            and (st["verdict"].get("critic") or {}).get("verdict") != "contradicted"
        return {"status": "ABSTAINED", "answer": ABSTAIN_TEXT, "missing": missing, "classification": "INSUFFICIENT_EVIDENCE",
                "withheld_draft": st["draft"] if checked else None,
                "citations": self._citations(st, audit), "hitl_status": "PENDING_HUMAN_REVIEW", "_detail": {"cause": cause}}

    def _report(self, st: AuditState) -> dict:
        audit: CaseAudit | None = st.get("audit")
        return {"status": "ANSWERED", "answer": st["draft"], "missing": [], "hitl_status": "PENDING_HUMAN_REVIEW",
                "classification": audit.classification if audit else "INFORMATION", "citations": self._citations(st, audit)}

    def _citations(self, st: AuditState, audit: CaseAudit | None) -> list[dict]:
        if audit is not None:
            names = {d.doc_id: (role, d) for role, d in audit.evidence.docs.items()}
            out, seen = [], set()
            for r in [*audit.finding.reasons, *audit.finding.unverified]:
                for e in r["evidence"]:
                    key = (e["doc_id"], e["page"], str(e.get("bbox") or e.get("cell")))
                    if key not in seen:
                        seen.add(key)
                        role = names.get(e["doc_id"], ("document", None))[0]
                        out.append({"ref": f"E{len(out) + 1}", "doc_id": e["doc_id"], "page": e["page"], "bbox": e.get("bbox"),
                                    "cells": e.get("cell"), "doc_type": role, "case_id": audit.case_id, "text": e["text"],
                                    "check": r["code"], "source": e["source"], "ocr_confidence": e["confidence"]})
            if out:
                return out
        chunks = self._context(st) if st.get("hits") else []
        used = sorted({i for c in st.get("verdict", {}).get("claims", []) for i in c["citations"]}) or range(len(chunks))
        return [citation(i, chunks[i]) for i in used if i < len(chunks)]

    # -------------------------------------------------------------------------------------- run
    def run(self, query: str, case_id: str | None = None, filters: dict | None = None, use_scan: bool = False,
            max_retries: int | None = None, uploads: dict | None = None) -> dict[str, Any]:
        state: AuditState = {"query": query, "case_id": case_id, "filters": filters or {}, "use_scan": use_scan, "trace": []}
        if uploads:
            state["uploads"] = uploads
        if max_retries is not None:
            state["max_retries"] = max_retries
        out = self.graph.invoke(state, {"recursion_limit": 40})
        audit: CaseAudit | None = out.get("audit")
        warnings = [{"doc_id": h.chunk.doc_id, "text": t} for h in out.get("hits", []) for t in injection_hits(h.chunk.text)]
        result = {k: out.get(k) for k in ("query", "case_id", "intent", "status", "classification", "answer", "confidence",
                                          "citations", "missing", "withheld_draft", "hitl_status", "verdict", "llm", "trace")}
        result |= {"replay_count": out.get("retry_count", 0), "injection_warnings": warnings,
                   "calculations": [c.model_dump() for c in out.get("calculations", [])],
                   "supplement_search": out.get("supplement_search"), "visual": out.get("visual"),
                   "finding": audit.finding.to_dict() if audit else None, "anomaly": audit.anomaly if audit else None}
        return result


# ------------------------------------------------------------------------------------------ helpers
def _claim(d: dict):
    from proofcell.agents.verify import Claim

    return Claim(**d)


def run_calculations(calls: list[CalcCall]) -> tuple[list[CalcResult], list[str]]:
    results: list[CalcResult] = []
    problems = []
    for c in calls:
        try:
            results.append(execute(c, results))
        except (ValueError, ArithmeticError) as exc:
            problems.append(f"{c.operation}: {exc}")
            break  # later steps may refer to this one
    return results, problems


def substitute(answer: str, calcs: list[CalcResult]) -> str:
    """Put exact results where the model wrote #0, #1, ... An unresolved reference stays visible and fails verification."""
    def repl(m: re.Match) -> str:
        i = int(m.group(1))
        return calcs[i].display if i < len(calcs) else UNRESOLVED

    answer = re.sub(r"#(?=\d[\d,]*[.,]\d)", "", answer)  # "#2.1" is the figure 2.1, not result 2; it is checked like any other
    return re.sub(r"#(\d+)", repl, answer)


def parse_refs(refs: list[str], n: int) -> list[int]:
    import re

    found = [int(m.group(1)) - 1 for r in refs for m in [re.search(r"E?(\d+)", str(r))] if m]
    return [i for i in dict.fromkeys(found) if 0 <= i < n]


def locate_quotes(quotes: list[str], chunks: list[Chunk]) -> list[int]:
    def squash(t: str) -> str:
        return "".join(t.split()).lower()

    return [i for i, c in enumerate(chunks) if any(q.strip() and squash(q) in squash(c.text) for q in quotes)]


def case_narrative(audit: CaseAudit, supplement: dict | None = None) -> str:
    f = audit.finding
    lines = [f"{audit.case_id}: {LABEL[audit.classification]}."]
    if f.claimed_inr and f.supported_inr:
        lines.append(f"The invoice claims INR {format_inr(f.claimed_inr)}; the measured quantities at supported rates give "
                     f"INR {format_inr(f.supported_inr)} (difference INR {format_inr(f.difference_inr)}).")
    lines += [f"- {group_amounts(r['detail'])}" for r in f.reasons]
    if supplement is not None:
        lines.append("A supplementary rate agreement for this work order was found; check that it covers the billed item and date."
                     if supplement["found"] else "No supplementary rate agreement for this work order exists in the document store.")
    a = audit.anomaly
    if a.get("flag"):
        top = ", ".join([f"{c['feature']} = {c['value']}" for c in a.get("shap", []) if c["shap"] > 0][:3])  # only what raised the score
        lines.append(f"The anomaly model scores this invoice {a['xgb_probability']:.2f} (threshold {a['threshold']:.2f})"
                     + (f", driven by {top}." if top else ".") + " This is advisory, not proof.")
    if audit.classification == "NO_DISCREPANCY":
        lines.append("The documents are consistent under the audit rules. This is not a payment authorisation.")
    return "\n".join(lines)
