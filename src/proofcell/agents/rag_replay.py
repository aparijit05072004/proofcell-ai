"""RAG Replay (Blueprint Phase 9, stage 5): calibrated confidence, root-cause diagnosis, targeted retry.

    C = sigmoid((w1 * mean P_NLI + w2 * V_num + w3 * S_trace + bias) / T)

Weights, temperature and thresholds are fitted on the TAT-DQA dev split (`proofcell replay calibrate`).
C >= high: answer. Below it: replay with a fix that matches the diagnosis, at most `max_retries` times.
After that: abstain and name the evidence that is missing. RAG Replay reduces unsupported claims; it cannot
guarantee that none remain.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from proofcell.agents.trace_model import TraceModel, trace_features
from proofcell.agents.verify import UNRESOLVED, Claim, numbers_in
from proofcell.core.config import get_settings
from proofcell.rag.retriever import Hit

CAUSES = {
    "MISSING_EVIDENCE": "The retrieved passages do not contain what the question asks for.",
    "POOR_CHUNKING": "The figure is on the cited page but outside the retrieved passage.",
    "OCR_NOISE": "The evidence comes from a scan that was read with low confidence.",
    "OUTDATED_VERSION": "A later rate revision may replace the cited rate.",
    "ARITHMETIC_ERROR": "A figure is neither in the evidence nor the result of a checked calculation.",
    "NEEDLESS_CALCULATION": "The answer gives a computed figure, but the question asks for one that is printed.",
    "WRONG_OPERATION": "The figure was calculated correctly, but with an operation that does not fit the question.",
    "UNSUPPORTED_CLAIM": "The cited passage does not support the wording of the claim.",
}


@dataclass
class Calibration:
    weights: list[float] = field(default_factory=lambda: [2.0, 3.0, 1.0])  # NLI, numbers, trace
    bias: float = -3.0
    temperature: float = 1.0
    high: float = 0.80
    low: float = 0.6667  # break-even when a wrong figure costs twice what a correct one earns (ADR-0011)
    source: str = "defaults (not calibrated)"

    def confidence(self, x: np.ndarray) -> np.ndarray:
        z = (np.atleast_2d(x) @ np.asarray(self.weights) + self.bias) / self.temperature
        return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))

    def save(self, path: Path, writer: str) -> None:
        """One file holds the calibration of every measured writer, because a confidence is only valid for the model it was fitted on."""
        path.parent.mkdir(parents=True, exist_ok=True)
        known = {w: asdict(c) for w, c in self.load_all(path).items()} | {writer: asdict(self)}
        path.write_text(json.dumps(dict(sorted(known.items())), indent=2) + "\n", encoding="utf-8", newline="\n")

    @classmethod
    def load_all(cls, path: Path) -> dict[str, Calibration]:
        return {w: cls(**c) for w, c in json.loads(path.read_text(encoding="utf-8")).items()} if path.exists() else {}


@dataclass
class Verdict:
    claims: list[Claim]
    features: list[float]  # mean NLI, V_num, S_trace
    confidence: float
    action: str  # answer | replay | abstain
    cause: str | None = None
    calibration: Calibration | None = None

    def to_dict(self) -> dict:
        return {"claims": [c.to_dict() for c in self.claims], "confidence": round(self.confidence, 4), "action": self.action,
                "release_at": self.calibration.low if self.calibration else None,
                "calibration": self.calibration.source if self.calibration else None,
                "cause": self.cause, "cause_detail": CAUSES.get(self.cause or ""),
                "features": dict(zip(("mean_entailment", "numbers_verified", "trace_score"),
                                     [round(f, 4) for f in self.features], strict=True))}


class ReplayEngine:
    def __init__(self, calibration: Calibration | None = None, trace_model: TraceModel | None = None, folder: Path | None = None):
        folder = folder or get_settings().paths.models_dir / "replay"
        self.fixed = calibration
        self.by_writer = {} if calibration else Calibration.load_all(folder / "calibration.json")
        path = folder / "trace_autoencoder.json"
        self.trace = trace_model or (TraceModel.load(path) if path.exists() else None)

    def calibration_for(self, writer: str | None) -> Calibration:
        return self.fixed or self.by_writer.get(writer or "") or Calibration()

    def features(self, claims: list[Claim], hits: list[Hit]) -> list[float]:
        nli = float(np.mean([c.entailment for c in claims])) if claims else 0.0
        numbers = float(bool(claims) and all(c.numbers_ok and c.citation_ok for c in claims))
        trace = float(self.trace.score(trace_features(hits))[0]) if self.trace and hits else 0.5 if hits else 0.0
        return [nli, numbers, trace]

    def judge(self, claims: list[Claim], hits: list[Hit], retry: int, max_retries: int, evidence_found: bool = True,
              page_text: str = "", writer: str | None = None) -> Verdict:
        cal = self.calibration_for(writer)
        x = self.features(claims, hits)
        conf = float(cal.confidence(np.array(x))[0]) if evidence_found and claims else 0.0
        # A figure without a source is never released, whatever the blended score says.
        hard_fail = not evidence_found or not claims or x[1] == 0.0
        if conf >= cal.high and not hard_fail:
            return Verdict(claims, x, conf, "answer", None, cal)
        cause = diagnose(claims, hits, evidence_found, page_text)
        if retry < max_retries:
            return Verdict(claims, x, conf, "replay", cause, cal)
        if conf >= cal.low and not hard_fail:  # plausible but unproven: shown as such, for a person to check
            return Verdict(claims, x, conf, "answer", cause, cal)
        return Verdict(claims, x, conf, "abstain", cause, cal)


def diagnose(claims: list[Claim], hits: list[Hit], evidence_found: bool, page_text: str = "") -> str:
    """Name the most likely root cause; the replay step picks its fix from this."""
    if not hits or not evidence_found:
        return "MISSING_EVIDENCE"
    cited = [hits[i].chunk for c in claims for i in c.citations if i < len(hits)] or [hits[0].chunk]
    if min(c.ocr_confidence for c in cited) < 0.85:
        return "OCR_NOISE"
    if any(c.needless_calc for c in claims):
        return "NEEDLESS_CALCULATION"
    if any(c.wanted_operation for c in claims):
        return "WRONG_OPERATION"
    bad = [b for c in claims for b in c.bad_numbers]
    if bad:
        on_page = {v for _, v in numbers_in(page_text)}
        values = [v for b in bad for _, v in numbers_in(b)]
        if values and all(v in on_page for v in values):
            return "POOR_CHUNKING"
        return "ARITHMETIC_ERROR"
    if any(c.doc_type == "work_order" and re.search(r"\brate\b", " ".join(x.text for x in claims), re.I) for c in cited) \
            and not any(h.chunk.doc_type == "supplement" for h in hits):
        return "OUTDATED_VERSION"
    return "UNSUPPORTED_CLAIM"


def replay_plan(cause: str, question: str, claims: list[Claim], filters: dict, expand: int) -> dict:
    """Search and prompt settings for the next attempt."""
    plan = {"query": question, "filters": dict(filters), "expand": min(expand * 2, 4), "whole_page": False, "feedback": ""}
    if cause == "MISSING_EVIDENCE":
        plan["filters"].pop("doc_type", None)
        plan["query"] = keywords(question)
        plan["feedback"] = "Look again: check table rows, column headers and units before deciding the evidence is missing."
    elif cause == "POOR_CHUNKING":
        plan["whole_page"] = True
    elif cause == "OUTDATED_VERSION":
        plan["query"] = f"{question} revised rate supplementary agreement"
        plan["filters"].pop("doc_type", None)
    elif cause == "ARITHMETIC_ERROR":
        bad = ", ".join(b for c in claims for b in c.bad_numbers if b != UNRESOLVED)
        plan["feedback"] = (f"The figures {bad} are not in the evidence. Copy operands from the evidence and put every computed "
                            "figure into \"calculations\", then refer to it as #0." if bad else
                            "You referred to #0 without a valid calculation. Add the calculation, or copy the printed figure.")
    elif cause == "WRONG_OPERATION":
        want = next((c.wanted_operation for c in claims if c.wanted_operation), "")
        order = " with the later value first" if want in ("subtract", "percent_change") else ""
        plan["feedback"] = f'The question asks for the result of the operation "{want}". Use it in "calculations"{order}.'
    elif cause == "NEEDLESS_CALCULATION":
        plan["feedback"] = ("The figure asked for is printed in the evidence. Leave \"calculations\" empty and copy the figure from "
                            "the column that the question names.")
    elif cause == "UNSUPPORTED_CLAIM":
        plan["whole_page"] = True
        plan["feedback"] = "State only what the evidence says, using its own wording."
    return plan


def keywords(question: str) -> str:
    drop = {"what", "which", "how", "much", "many", "was", "were", "is", "are", "the", "a", "an", "of", "in", "did", "does", "do",
            "respective", "respectively", "and", "for", "to", "from", "by", "between"}
    return " ".join(w for w in re.findall(r"[\w%$.-]+", question) if w.lower() not in drop) or question
