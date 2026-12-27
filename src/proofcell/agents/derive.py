"""One derivation: a model reads evidence and proposes an answer, Python does the arithmetic.

The audit graph uses it for the draft, and the confirmation step for every independent second derivation.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from pydantic import BaseModel, Field

from proofcell.agents.verify import UNRESOLVED, split_claims
from proofcell.llm.math_sandbox import CalcCall, CalcResult, execute
from proofcell.llm.router import Routed, Router, render
from proofcell.rag.chunker import Chunk
from proofcell.security.untrusted import wrap


class GroundedAnswer(BaseModel):
    """Field order is generation order under a JSON grammar: look first, judge last."""

    quotes: list[str] = Field(max_length=6)
    calculations: list[CalcCall] = Field(max_length=6)
    answer: str
    citations: list[str] = Field(max_length=6)
    evidence_found: bool


@dataclass
class Derivation:
    answer: str
    claims: list[tuple[str, list[int]]]  # (sentence, cited evidence indexes)
    calculations: list[CalcResult]
    problems: list[str]
    evidence_found: bool
    quotes: list[str]
    routed: Routed


def evidence_block(chunks: list[Chunk]) -> str:
    return "\n".join(wrap(c.index_text, f"E{i}", c.page_num, c.doc_type) for i, c in enumerate(chunks, 1))


def grounded_prompt(question: str, chunks: list[Chunk], feedback: str = "") -> tuple[str, str, str]:
    """(system prompt, user prompt, prompt version)"""
    user, version = render("grounded_answer", evidence=evidence_block(chunks), question=question, feedback=feedback)
    return render("financial_auditor_system")[0], user, version


def derive(router: Router, question: str, chunks: list[Chunk], feedback: str = "", role: str = "reason", **options) -> Derivation:
    """Raises LLMUnavailableError if no model of this role can answer. `options` go to `Router.ask`."""
    system, user, version = grounded_prompt(question, chunks, feedback)
    r = router.ask(role, system, user, GroundedAnswer, version, **options)
    g: GroundedAnswer = r.parsed
    calcs, problems = run_calculations(g.calculations)
    answer = substitute(g.answer, calcs)
    cited = parse_refs(g.citations, len(chunks)) or locate_quotes(g.quotes, chunks)
    return Derivation(answer, [(c, cited) for c in split_claims(answer)], calcs, problems, g.evidence_found and bool(answer.strip()),
                      g.quotes, r)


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
    found = [int(m.group(1)) - 1 for r in refs for m in [re.search(r"E?(\d+)", str(r))] if m]
    return [i for i in dict.fromkeys(found) if 0 <= i < n]


def locate_quotes(quotes: list[str], chunks: list[Chunk]) -> list[int]:
    def squash(t: str) -> str:
        return "".join(t.split()).lower()

    return [i for i, c in enumerate(chunks) if any(q.strip() and squash(q) in squash(c.text) for q in quotes)]
