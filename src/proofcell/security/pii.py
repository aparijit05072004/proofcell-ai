"""Mask personal and banking identifiers before any text leaves this machine (Blueprint Phase 13).

Regex only: precise Indian identifier formats, no model download. Amounts, invoice numbers, work order
numbers and GST percentages must survive, because the audit is meaningless without them.
"""

from __future__ import annotations

import re

_D = [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 2, 3, 4, 0, 6, 7, 8, 9, 5], [2, 3, 4, 0, 1, 7, 8, 9, 5, 6],
      [3, 4, 0, 1, 2, 8, 9, 5, 6, 7], [4, 0, 1, 2, 3, 9, 5, 6, 7, 8], [5, 9, 8, 7, 6, 0, 4, 3, 2, 1],
      [6, 5, 9, 8, 7, 1, 0, 4, 3, 2], [7, 6, 5, 9, 8, 2, 1, 0, 4, 3], [8, 7, 6, 5, 9, 3, 2, 1, 0, 4],
      [9, 8, 7, 6, 5, 4, 3, 2, 1, 0]]
_P = [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 5, 7, 6, 2, 8, 3, 0, 9, 4], [5, 8, 0, 3, 7, 9, 6, 1, 4, 2],
      [8, 9, 1, 6, 0, 4, 3, 5, 2, 7], [9, 4, 5, 3, 1, 2, 6, 8, 7, 0], [4, 2, 8, 6, 5, 7, 3, 9, 0, 1],
      [2, 7, 9, 3, 8, 0, 6, 4, 1, 5], [7, 0, 4, 6, 9, 1, 3, 2, 5, 8]]


def verhoeff_ok(digits: str) -> bool:
    """Checksum used by Aadhaar numbers; it stops ordinary 12-digit figures from being masked."""
    c = 0
    for i, ch in enumerate(reversed(digits)):
        c = _D[c][_P[i % 8][int(ch)]]
    return c == 0


_GSTIN = re.compile(r"\b\d{2}[A-Z]{5}\d{4}[A-Z][1-9A-Z]Z[0-9A-Z]\b")
_PAN = re.compile(r"\b[A-Z]{3}[ABCFGHLJPT][A-Z]\d{4}[A-Z]\b")
_IFSC = re.compile(r"\b[A-Z]{4}0[A-Z0-9]{6}\b")
_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")
_AADHAAR = re.compile(r"(?<![\d,.-])[2-9]\d{3}([ -]?)\d{4}\1\d{4}(?![\d,.]*\d)")
_ACCOUNT = re.compile(r"(?i)(\b(?:a/?c|acct|account|bank)\b[^\d\n]{0,25}?)(\d[\d -]{7,20}\d)")
_PHONE = re.compile(r"(?<![\d,.-])(?:\+91[ -]?)?[6-9]\d{4}[ -]?\d{5}(?![\d,.]*\d)")
_PHONE_CONTEXT = re.compile(r"(?i)(phone|mobile|mob|tel|contact|call|whatsapp)[^\d\n]{0,20}$")


def mask(text: str) -> tuple[str, dict[str, int]]:
    """Return (masked text, how many of each kind were replaced)."""
    found: dict[str, int] = {}

    def tag(kind: str, keep=lambda m: True, prefix_group: bool = False):
        def repl(m: re.Match) -> str:
            if not keep(m):
                return m.group(0)
            found[kind] = found.get(kind, 0) + 1
            return (m.group(1) if prefix_group else "") + f"[{kind}]"
        return repl

    text = _EMAIL.sub(tag("EMAIL"), text)
    text = _GSTIN.sub(tag("GSTIN"), text)
    text = _PAN.sub(tag("PAN"), text)
    text = _IFSC.sub(tag("IFSC"), text)
    text = _ACCOUNT.sub(tag("BANK_ACCOUNT", prefix_group=True), text)
    text = _AADHAAR.sub(tag("AADHAAR", lambda m: verhoeff_ok(re.sub(r"\D", "", m.group(0)))), text)
    source = text
    text = _PHONE.sub(tag("PHONE", lambda m: m.group(0).startswith("+91")
                          or bool(_PHONE_CONTEXT.search(source[:m.start()]))), text)
    return text, found
