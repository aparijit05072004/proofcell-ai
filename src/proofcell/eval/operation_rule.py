"""How often would the verifier's wording rules reject a correct calculation? Measured on TAT-DQA gold derivations.

    python -m proofcell.eval.operation_rule        prints train and dev; the test split is never read
"""

from __future__ import annotations

import json
import re

from proofcell.agents.verify import asks_for_calculation, expected_operations
from proofcell.core.config import get_settings

_N = r"\(?-?\d*\.?\d+\)?"
_FORMS = (("average", rf"-?\(?{_N}([+-]{_N})+\)?/\d"), ("percent_change", rf"\(?{_N}-{_N}\)?/{_N}(\*100)?|\(?{_N}/{_N}\)?-1"),
          ("subtract", rf"{_N}-{_N}"), ("add", rf"{_N}(\+{_N})+"), ("divide", rf"{_N}/{_N}(\*100)?"))


def gold_operation(derivation: str) -> str | None:
    """Last operation of a gold derivation such as '(3.4 + 4.0) / 2', or None if the form is unusual."""
    text = re.sub(r"[\s$€£,]|(?<=\d)%", "", derivation).replace("[", "(").replace("]", ")").replace("–", "-")
    return next((name for name, form in _FORMS if re.fullmatch(form, text)), None)


def measure(split: str) -> dict:
    path = get_settings().paths.raw_dir / "tatdqa" / f"tatdqa_dataset_{split}.json"
    questions = [q for d in json.loads(path.read_text(encoding="utf-8")) for q in d["questions"] if q["answer_type"] == "arithmetic"]
    known = [(q["question"], op) for q in questions if (op := gold_operation(q["derivation"]))]
    ruled = [(op, want[1], q) for q, op in known if (want := expected_operations(q))]
    return {"calculation_questions": len(questions), "asks_for_calculation": sum(asks_for_calculation(q["question"]) for q in questions) / len(questions),
            "derivations_understood": len(known), "operation_rule_applies": len(ruled),
            "correct_operation_accepted": sum(op in allowed for op, allowed, _ in ruled) / len(ruled)}


def main() -> None:
    for split in ("train", "dev"):
        print(split, {k: round(v, 4) for k, v in measure(split).items()})


if __name__ == "__main__":
    main()
