"""Deterministic arithmetic tool (Blueprint Phase 7 section 3).

A model proposes {"operation": "multiply", "operands": ["800", "1250"], "unit": "INR"}; Python runs it
with Decimal. An operand may be "#0", "#1", ... to use the result of an earlier step. Nothing here
evaluates code: operations are a fixed list, operands must parse as single numbers.
"""

from __future__ import annotations

import re
from decimal import Decimal, localcontext
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from proofcell.core.money import calc, format_inr, to_decimal

Operation = Literal["add", "subtract", "multiply", "divide", "percent", "percent_of_total", "percent_change", "average", "max", "min", "count"]
_REF = re.compile(r"#(\d+)")


class CalcCall(BaseModel):
    operation: Operation
    operands: list[str] = Field(min_length=1, max_length=40)
    unit: str = ""

    @field_validator("operands", mode="before")
    @classmethod
    def _as_text(cls, value):
        items = value if isinstance(value, (list, tuple)) else [value]
        return [str(v) for v in items]


class CalcResult(BaseModel):
    operation: str
    operands: list[str]
    unit: str = ""
    result: str
    display: str


def _run(op: str, x: list[Decimal]) -> Decimal:
    if op == "percent_change":  # (new, old)
        if len(x) != 2:
            raise ValueError("percent_change needs exactly (new, old)")
        return calc("divide", [calc("subtract", x), x[1]]) * 100
    if op == "percent_of_total":  # (part, whole); "percent" is a rate applied to an amount, as in GST
        if len(x) != 2:
            raise ValueError("percent_of_total needs exactly (part, whole)")
        return calc("divide", x) * 100
    if op == "average":
        return calc("divide", [calc("add", x), len(x)])
    if op in ("max", "min"):
        return max(x) if op == "max" else min(x)
    if op == "count":
        return Decimal(len(x))
    return calc(op, x)


def execute(call: CalcCall, earlier: list[CalcResult] | None = None) -> CalcResult:
    """Run one call. Raises ValueError for anything that is not well-formed arithmetic."""
    values = []
    for raw in call.operands:
        ref = _REF.fullmatch(raw.strip())
        if ref:
            if earlier is None or int(ref.group(1)) >= len(earlier):
                raise ValueError(f"{raw} refers to a step that does not exist")
            values.append(Decimal(earlier[int(ref.group(1))].result))
        else:
            if re.search(r"\d\s+\d", raw):  # the OCR-tolerant money parser would join these into one number
                raise ValueError(f"Expected one number in {raw!r}")
            values.append(to_decimal(raw.strip().lstrip("#").replace("%", "")))  # "#2.1" is a figure, not a reference
    with localcontext() as ctx:
        ctx.prec = 40
        result = _run(call.operation, values)
    if not result.is_finite() or abs(result) > Decimal("1e30"):
        raise ValueError("Result is outside the supported range")
    shown = format_inr(result) if call.unit.upper() == "INR" else f"{result.quantize(Decimal('0.0001')).normalize():f}"
    return CalcResult(operation=call.operation, operands=[str(v) for v in values], unit=call.unit, result=str(result),
                      display=shown)


def execute_plan(calls: list[CalcCall]) -> list[CalcResult]:
    if len(calls) > 12:
        raise ValueError("Too many calculation steps")
    results: list[CalcResult] = []
    for c in calls:
        results.append(execute(c, results))
    return results


TOOL_SPEC = {"name": "python_decimal_calc",
             "description": "Exact decimal arithmetic. Use it for every calculation.",
             "parameters": CalcCall.model_json_schema()}
