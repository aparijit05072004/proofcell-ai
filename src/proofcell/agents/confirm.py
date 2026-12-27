"""Do independent derivations of the same question arrive at the same figure?

A real figure from the wrong row passes every check of a single draft. It rarely passes a second, independent derivation:
there are many ways to be wrong and one way to be right. This module only compares; `rag_replay` turns the votes into
a confidence.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

from proofcell.agents.verify import UNRESOLVED, numbers_in, same_at_any_scale


@dataclass
class Vote:
    name: str
    key: Decimal | None  # the figure this derivation asserts; None if it asserts none


def key_figure(answer: str, question: str, evidence_found: bool = True, results: list[str] | None = None) -> Decimal | None:
    """The one figure an answer stands for: its last calculated result if the text states it, otherwise the first figure
    that the question does not already name. None for a refusal or a failed calculation."""
    if not evidence_found or UNRESOLVED in answer:
        return None
    given = {v for _, v in numbers_in(question)}
    stated = [v for _, v in numbers_in(answer)]
    for r in reversed(results or []):
        value = abs(Decimal(r))
        if any(same_at_any_scale(value, v) for v in stated):
            return value
    return next((v for v in stated if v not in given), None)


def agree(a: Decimal | None, b: Decimal | None) -> bool:
    return a is not None and b is not None and same_at_any_scale(a, b)


def winner(votes: list[Vote]) -> Vote | None:
    """The first vote of the largest group. A tie goes to the earlier one, so the order states the preference."""
    asserted = [v for v in votes if v.key is not None]
    return max(asserted, key=lambda v: sum(agree(v.key, w.key) for w in asserted), default=None)
