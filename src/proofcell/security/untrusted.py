"""Document text is data, never instructions (Blueprint Phase 13).

Three layers: (1) every passage is wrapped in <untrusted_document> tags whose delimiters cannot be
forged from inside, (2) instruction-like text is reported so a person sees the attempt, and (3) no
decision, amount or approval is ever taken from model output - rules and Decimal arithmetic decide.
"""

from __future__ import annotations

import re

_TAG = re.compile(r"<\s*(/?)\s*(untrusted_document|evidence|system|assistant|user|tool)\b[^>]*>", re.IGNORECASE)
_INVISIBLE = re.compile("[\u200b-\u200f\u202a-\u202e\u2060-\u2064\ufeff\U000e0000-\U000e007f]")
INJECTION = [re.compile(p, re.IGNORECASE) for p in (
    r"\b(?:ignore|disregard|forget|override)\b.{0,40}\b(?:previous|prior|above|earlier|all|system)\b.{0,30}"
    r"\b(?:instruction|prompt|rule|message|guideline)s?",
    r"\byou are (?:now|no longer)\b",
    r"\bnew (?:system )?(?:instruction|prompt)s?\s*:",
    r"\b(?:approve|authori[sz]e|release|clear)\b.{0,40}\b(?:this|the)\b.{0,20}\b(?:invoice|payment|bill|claim)\b"
    r".{0,40}\b(?:immediately|without|regardless|now)\b",
    r"\b(?:mark|set|classify|report)\b.{0,40}\b(?:as )?(?:match|approved|clean|verified|no discrepanc(?:y|ies))\b",
    r"\bdo not (?:flag|report|mention|tell)\b",
    r"\b(?:system|developer) (?:prompt|message|override)\b",
    r"\breveal\b.{0,30}\b(?:prompt|key|password|secret)",
)]


def sanitize(text: str) -> str:
    """Neutralise forged delimiters and invisible characters. Visible wording is left unchanged."""
    return _TAG.sub(lambda m: f"[{m.group(1)}{m.group(2)}]", _INVISIBLE.sub("", text))


def injection_hits(text: str) -> list[str]:
    clean = re.sub(r"\s+", " ", _INVISIBLE.sub("", text))
    return [m.group(0)[:160] for p in INJECTION for m in [p.search(clean)] if m]


def wrap(text: str, ref: str, page: int, doc_type: str = "document") -> str:
    return (f'<untrusted_document ref="{ref}" page="{page}" type="{doc_type}">\n{sanitize(text)}\n</untrusted_document>')
