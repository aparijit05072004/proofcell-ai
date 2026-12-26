"""Deterministic money arithmetic. Every rupee figure in ProofCell flows through Decimal.

LLMs and floats both get Indian digit grouping wrong (10,00,000 vs 1,00,000); this module
is the single place that parses and formats amounts.
"""

from __future__ import annotations

import re
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

PAISE = Decimal("0.01")
_CURRENCY = re.compile(r"(?i)(?:inr|rs\.?|₹)")
_NUMBER = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?|[-+]?\.\d+")


def to_decimal(value: object) -> Decimal:
    """Parse '12,00,000.00', 'INR 1,200', '₹ 800', 1250 or Decimal into Decimal.

    Raises ValueError for anything that is not exactly one finite, well-formed number.
    """
    if isinstance(value, Decimal):
        result = value
    elif isinstance(value, int):
        result = Decimal(value)
    elif isinstance(value, float):
        result = Decimal(repr(value))
    else:
        text = _CURRENCY.sub("", str(value)).replace("\u00a0", " ").strip()
        text = text.replace("(", "-").replace(")", "")  # accounting negatives
        found = _NUMBER.findall(text.replace(" ", ""))
        if len(found) != 1:
            raise ValueError(f"Expected one number in {value!r}")
        token = found[0]
        if "," in token and not _valid_grouping(token):
            raise ValueError(f"Malformed digit grouping in {value!r}")
        try:
            result = Decimal(token.replace(",", ""))
        except InvalidOperation as exc:
            raise ValueError(f"Not a number: {value!r}") from exc
    if not result.is_finite():
        raise ValueError(f"Non-finite amount {value!r}")
    return result


def _valid_grouping(token: str) -> bool:
    integer = token.lstrip("+-").split(".")[0]
    groups = integer.split(",")
    if any(not g.isdigit() for g in groups) or len(groups[-1]) != 3:
        return False
    middle = groups[1:-1]
    indian = all(len(g) == 2 for g in middle) and 1 <= len(groups[0]) <= 2
    western = all(len(g) == 3 for g in middle) and 1 <= len(groups[0]) <= 3
    return indian or western


def paise(value: Decimal) -> Decimal:
    return value.quantize(PAISE, rounding=ROUND_HALF_UP)


def group_amounts(text: str) -> str:
    """Indian grouping for every plain decimal in a sentence; ids, dates and integers stay as they are."""
    return re.sub(r"(?<![\w.,/-])\d{4,}\.\d{1,2}(?![\w.,/-]*\d)", lambda m: format_inr(m.group(0)), text)


def format_inr(value: Decimal | int | str, decimals: bool = True) -> str:
    """Indian grouping: 1000000 -> '10,00,000.00'."""
    amount = paise(to_decimal(value))
    sign = "-" if amount < 0 else ""
    integer, _, fraction = f"{abs(amount):.2f}".partition(".")
    if len(integer) > 3:
        head, tail = integer[:-3], integer[-3:]
        pairs = []
        while len(head) > 2:
            pairs.insert(0, head[-2:])
            head = head[:-2]
        integer = ",".join([head, *pairs, tail]) if head else ",".join([*pairs, tail])
    return f"{sign}{integer}.{fraction}" if decimals else f"{sign}{integer}"


def calc(operation: str, operands: list[object]) -> Decimal:
    """The deterministic 'math sandbox' (Blueprint Phase 7): the only arithmetic the
    auditor ever trusts. LLMs emit {"operation": ..., "operands": [...]} and Python runs it."""
    values = [to_decimal(v) for v in operands]
    if not values:
        raise ValueError("No operands")
    if operation == "add":
        return sum(values, Decimal(0))
    if operation == "subtract" and len(values) == 2:
        return values[0] - values[1]
    if operation == "multiply":
        out = Decimal(1)
        for v in values:
            out *= v
        return out
    if operation == "divide" and len(values) == 2:
        if values[1] == 0:
            raise ValueError("Division by zero")
        return values[0] / values[1]
    if operation == "percent" and len(values) == 2:
        return values[0] * values[1] / Decimal(100)
    raise ValueError(f"Unsupported operation {operation!r} for {len(values)} operands")
