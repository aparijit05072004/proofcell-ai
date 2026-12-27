"""Claim-level verification (Blueprint Phase 9, stages 1-3).

Every factual sentence of a draft becomes a claim and gets two independent checks:
  * numbers  - each figure must stand in a cited passage, or be the result of a Decimal calculation whose
               own operands stand in a cited passage and whose operation fits the question (binary);
  * language - a DeBERTa NLI model gives P(entailment) of the claim against the cited passages.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from decimal import Decimal
from functools import lru_cache
from pathlib import Path

import numpy as np

from proofcell.core.config import get_settings
from proofcell.core.money import to_decimal
from proofcell.llm.math_sandbox import CalcResult
from proofcell.rag.chunker import Chunk

_NUM = re.compile(r"(?<![\w.,-])[($₹]*-?(?:\d{1,3}(?:,\d{2,3})+|\d+)(?:\.\d+)?(?![\w]*-\d)[)%]*")
_ID = re.compile(r"\b[A-Z]{2,4}-\d{2,4}(?:-\d{2,5})?\b")
_SCALE = {"thousand": Decimal(1000), "million": Decimal(10) ** 6, "billion": Decimal(10) ** 9, "lakh": Decimal(10) ** 5,
          "crore": Decimal(10) ** 7}
_UNITS = [Decimal(1), Decimal(1000), Decimal(10) ** 6, Decimal(10) ** 9]
UNRESOLVED = "(calculation failed)"  # stands where the model referred to a result that does not exist
# Wording that asks for a derived figure. It is present in 99 % of the TAT-DQA train and dev questions whose gold
# answer is a calculation, so a computed figure given to any other question is nearly always a misreading.
_ASKS_CALC = re.compile(
    r"%|\b(chang\w*|differ\w*|increas\w*|decreas\w*|declin\w*|grow\w*|grew|reduc\w*|drop\w*|fell|rise|rose|varia\w*|excess|"
    r"exceed\w*|average|mean|total|sum\w*|combined|altogether|together|ratio|proportion|percent\w*|share|margin|times|how many|"
    r"count|number of|more|less|higher|lower|greater|larger|smaller|gap|remain\w*|net|exclud\w*|deduct\w*|minus|plus|added|adding|"
    r"subtract\w*|divid\w*|multipl\w*|per|over|between|compared|highest|lowest|largest|smallest|maximum|minimum|calculat\w*|"
    r"comput\w*|overcharg\w*|overbill\w*|shortfall|balance)\b", re.I)
# Which last operation fits the wording. Checked against the gold derivations of TAT-DQA train and dev, see
# `proofcell.eval.operation_rule`. An unusual wording allows everything.
_AVERAGE = re.compile(r"\b(average|mean)\b", re.I)
_CHANGE = re.compile(r"\b(change|difference|increase|decrease)\b", re.I)
_PERCENT = re.compile(r"\b(percent\w*|proportion|ratio|share)\b|%", re.I)
_RATIOS = {"percent_change", "percent_of_total", "percent", "divide", "multiply"}
CONSTANTS = {Decimal(1), Decimal(100)}  # allowed in a formula without evidence


@dataclass
class Claim:
    text: str
    citations: list[int] = field(default_factory=list)  # indexes into the evidence list
    numbers_ok: bool = True
    bad_numbers: list[str] = field(default_factory=list)
    entailment: float = 0.0
    contradiction: float = 0.0
    citation_ok: bool = True
    needless_calc: bool = False  # a computed figure answers a question that asked for a printed one
    wanted_operation: str = ""  # set if the figure comes from an operation that does not fit the question

    def to_dict(self) -> dict:
        return {**self.__dict__, "entailment": round(self.entailment, 4), "contradiction": round(self.contradiction, 4)}


def numbers_in(text: str) -> list[tuple[str, Decimal]]:
    """Figures in a text, sign-insensitive: '(2.3)' in a table and '2.3' in a sentence are one figure."""
    out = []
    for m in _NUM.finditer(_ID.sub(" ", text)):
        raw = m.group(0).strip("()%$₹")
        try:
            out.append((raw, abs(to_decimal(raw))))
        except ValueError:
            continue
    return out


def split_claims(answer: str) -> list[str]:
    parts = re.split(r"(?<=[.!?;])\s+(?=[A-Z0-9(₹$])|\n+", answer.strip())
    return [p.strip(" -*\t") for p in parts if re.search(r"\w", p)]


def _close(a: Decimal, b: Decimal) -> bool:
    """Equal, or equal after rounding to the precision the claim is written in."""
    if a == b:
        return True
    places = max(0, -a.as_tuple().exponent)
    return places <= 6 and b != 0 and abs(a - b) <= Decimal(5) * Decimal(10) ** -(places + 1) and abs(a - b) / abs(b) < Decimal("0.02")


def same_figure(value: Decimal, gold: Decimal) -> bool:
    """Equal at the coarser written precision. Signs are ignored: 'fell by 5.2%' answers a gold of -5.2."""
    if value == gold:
        return True
    places = min(max(0, -value.as_tuple().exponent), max(0, -gold.as_tuple().exponent))
    unit = Decimal(10) ** -places
    return value.quantize(unit) == gold.quantize(unit) and abs(value - gold) <= abs(gold) * Decimal("0.01")


def same_at_any_scale(a: Decimal, b: Decimal) -> bool:
    """21,234 (in thousands) and 21.234 (million) are one figure: reports and answers write units differently."""
    return any(same_figure(a * x, b * y) for x in _UNITS for y in _UNITS if x == 1 or y == 1)


def check_numbers(text: str, passages: list[str], calcs: list[CalcResult], question: str = "") -> list[str]:
    """Figures in `text` that neither the passages, nor a verified calculation, nor the question support."""
    known = {v for p in passages for _, v in numbers_in(p)} | {v for _, v in numbers_in(question)}
    computed: list[Decimal] = []
    for c in calcs:
        operands = [abs(Decimal(o)) for o in c.operands]
        grounded = all(o in known or o in CONSTANTS or any(o == r for r in computed) for o in operands)
        if grounded:
            computed.append(abs(Decimal(c.result)))
    bad = [UNRESOLVED] if UNRESOLVED in text else []
    for raw, value in numbers_in(text):
        scaled = [value * s for s in _SCALE.values()] if any(w in text.lower() for w in _SCALE) else []
        if value in known or any(_close(value, r) for r in computed) or any(s in known for s in scaled):
            continue
        bad.append(raw)
    return bad


def asks_for_calculation(question: str) -> bool:
    return bool(_ASKS_CALC.search(question))


def expected_operations(question: str) -> tuple[str, set[str]] | None:
    """(what the question asks for, operations that can deliver it), or None if the wording does not decide it."""
    average, change, percent = (bool(p.search(question)) for p in (_AVERAGE, _CHANGE, _PERCENT))
    if change and percent:
        return None if average else ("percent_change", _RATIOS)
    if change:
        return "subtract", {"subtract", "average", "divide"} if average else {"subtract"}
    if average:
        return None if percent else ("average", {"average", "divide"})
    return ("percent_of_total", _RATIOS) if percent else None


def misfit(text: str, passages: list[str], calcs: list[CalcResult], question: str) -> tuple[str, list[str]]:
    """Computed figures whose operation does not fit the question, e.g. a sum where an average is asked for."""
    want = expected_operations(question)
    if want is None:
        return "", []
    computed_only = set(check_numbers(text, passages, [], question))
    wrong = []
    for raw, value in numbers_in(text):
        sources = [c.operation for c in calcs if _close(value, abs(Decimal(c.result)))]
        if raw in computed_only and sources and not want[1] & set(sources):
            wrong.append(raw)
    return (want[0], wrong) if wrong else ("", [])


class NLI:
    """cross-encoder/nli-deberta-v3-small. Long passages are read in overlapping windows; the best counts."""

    def __init__(self, folder: Path | None = None):
        from proofcell.rag.onnx_text import OnnxTextModel

        self.net = OnnxTextModel(folder or get_settings().paths.models_dir / "rag" / "nli", max_length=256, static_batch=4)
        labels = {v.lower(): int(k) for k, v in self.net.config["id2label"].items()}
        self.entail, self.contra = labels["entailment"], labels["contradiction"]

    def __call__(self, pairs: list[tuple[str, str]]) -> np.ndarray:
        """Rows of (P(entailment), P(contradiction)) for (premise, hypothesis) pairs."""
        if not pairs:
            return np.zeros((0, 2))
        z = self.net.run(pairs).astype(np.float64)
        p = np.exp(z - z.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        return p[:, [self.entail, self.contra]]


@lru_cache(maxsize=1)
def get_nli() -> NLI:
    return NLI()


def windows(text: str, size: int = 8, step: int = 6) -> list[str]:
    lines = [x for x in text.splitlines() if x.strip()]
    if len(lines) <= size:
        return ["\n".join(lines)] if lines else []
    return ["\n".join(lines[i:i + size]) for i in range(0, max(1, len(lines) - size + step), step)]


def focus(passage: str, claim: str, keep: int = 3) -> list[str]:
    """The windows of a passage that share most words with the claim (NLI cost stays bounded)."""
    words = set(re.findall(r"\w+", claim.lower()))
    return sorted(windows(passage), key=lambda w: -len(words & set(re.findall(r"\w+", w.lower()))))[:keep]


def verify_claims(claims: list[tuple[str, list[int]]], evidence: list[Chunk], calcs: list[CalcResult], question: str = "",
                  nli=None) -> list[Claim]:
    """claims: (sentence, cited evidence indexes). An invalid citation fails the claim outright."""
    out, pairs, owner = [], [], []
    for text, cited in claims:
        valid = [i for i in dict.fromkeys(cited) if 0 <= i < len(evidence)]
        c = Claim(text, valid, citation_ok=bool(valid) and len(valid) == len(set(cited)))
        passages = [evidence[i].index_text for i in valid]
        c.bad_numbers = check_numbers(text, passages, calcs, question)
        if not c.bad_numbers and question and not asks_for_calculation(question):
            c.bad_numbers = check_numbers(text, passages, [], question)  # without calculations: printed figures only
            c.needless_calc = bool(c.bad_numbers)
        elif not c.bad_numbers and question:
            c.wanted_operation, c.bad_numbers = misfit(text, passages, calcs, question)
        c.numbers_ok = not c.bad_numbers
        # state calculation results as premises: NLI judges wording, arithmetic is settled above
        facts = " ".join(f"The {k.operation.replace('_', ' ')} of {', '.join(k.operands)} is {k.display}." for k in calcs)
        # a bare figure says nothing without its question
        hypothesis = text if len(re.findall(r"[A-Za-z]{2,}", text)) >= 3 else f"{question} {text}".strip()
        for p in passages:
            for w in focus(p, f"{question} {text}"):
                pairs.append((f"{w}\n{facts}".strip(), hypothesis))
                owner.append(len(out))
        out.append(c)
    if pairs:
        scores = (nli or get_nli())(pairs)
        for k, (ent, con) in zip(owner, scores, strict=True):
            if ent > out[k].entailment:
                out[k].entailment = float(ent)
            out[k].contradiction = max(out[k].contradiction, float(con))
    return out
