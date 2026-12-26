"""Canonical normaliser: units, dates, whitespace and OCR digit confusions."""

from __future__ import annotations

import re
import unicodedata
from datetime import datetime
from decimal import Decimal

_UNITS = {
    "m3": "m3", "m³": "m3", "cum": "m3", "cu.m": "m3", "cu m": "m3", "cubic metre": "m3", "cubic meter": "m3",
    "m2": "m2", "m²": "m2", "sqm": "m2", "sq.m": "m2", "sq m": "m2", "square metre": "m2",
    "kg": "kg", "kgs": "kg", "kilogram": "kg", "mt": "t", "tonne": "t", "nos": "nos", "no": "nos", "each": "nos",
}
_MIXED_SEP = re.compile(r"(-?\d{1,3}(?:[.,:;]\d{2,3})+)[.,:;](\d{2})")
_MONEY_CHARS = re.compile(r"\d[\d.,:;']*")
_OCR_DIGIT = str.maketrans({"O": "0", "o": "0", "D": "0", "l": "1", "I": "1", "|": "1", "S": "5", "B": "8", "Z": "2"})


def clean_text(text: str) -> str:
    """NFKC (full-width -> ASCII), unify dashes/quotes, collapse whitespace."""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\u2013", "-").replace("\u2014", "-").replace("\u2212", "-")
    return re.sub(r"\s+", " ", text).strip()


def normalize_unit(text: str) -> str:
    key = clean_text(text).lower().rstrip(".")
    return _UNITS.get(key, key)


def is_unit(text: str) -> bool:
    return clean_text(text).lower().rstrip(".") in _UNITS


def fix_numeric_token(token: str) -> str:
    """Repair OCR letter/digit confusions only inside tokens that are clearly numeric."""
    t = clean_text(token).replace(" ", "")
    if not t:
        return t
    digitish = sum(ch.isdigit() or ch in ",.:;" for ch in t)
    if digitish / len(t) >= 0.6:
        t = t.translate(_OCR_DIGIT)
        t = t.rstrip(".,:;'")
        t = re.sub(r"(?<=\d)[:;](?=\d{2}$)", ".", t)  # '76:00' -> '76.00'
    m = _MIXED_SEP.fullmatch(t)
    if m:  # '12,00.000.00' -> '12,00,000.00': with 2+ separators, only the last can be the decimal point
        t = re.sub(r"[.,:;]", ",", m.group(1)) + "." + m.group(2)
    return t


def ocr_money(token: str, decimals: int = 2) -> Decimal | None:
    """Digit-preserving reading of an OCR'd money value printed with a fixed number of decimals.

    OCR drops, duplicates or swaps the separators in '40,05,022.90' ('40.0502290', '4.00.59398')
    far more often than it changes a digit. Since every amount on these documents is printed with
    exactly two decimals, the value is (all digits) / 100: no separator has to be trusted, and no
    digit is ever invented or altered. Returns None unless the token is digits + separators only.
    """
    t = re.sub(r"^(?:₹|INR|Rs\.?)\s*", "", clean_text(token))
    t = fix_numeric_token(t)
    sign = -1 if t.startswith("-") else 1
    t = t.lstrip("-").rstrip(".,:;'")
    if not t or not _MONEY_CHARS.fullmatch(t):
        return None
    digits = re.sub(r"\D", "", t)
    if len(digits) <= decimals:
        return None
    return sign * Decimal(int(digits)).scaleb(-decimals)


def parse_date(text: str) -> str | None:
    t = clean_text(text)
    for fmt in ("%d-%m-%Y", "%d/%m/%Y", "%Y-%m-%d", "%d.%m.%Y", "%d %b %Y"):
        try:
            return datetime.strptime(t, fmt).date().isoformat()
        except ValueError:
            continue
    return None
