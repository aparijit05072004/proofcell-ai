"""Blueprint Phase 13 acceptance: at least 80% coverage on core math, ingestion, rules and RAG modules.

    pytest tests/unit --cov --cov-report=json && python -m proofcell.eval.coverage_gate coverage.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

GROUPS = {"core math": ("core/money.py", "llm/math_sandbox.py"), "ingestion": ("ingestion/",), "rules": ("anomaly/rules.py", "anomaly/extract.py"),
          "rag": ("rag/",), "agents": ("agents/",), "security": ("security/",), "api": ("api/",)}
REQUIRED = 80.0


def main(path: str = "coverage.json") -> int:
    files = json.loads(Path(path).read_text(encoding="utf-8"))["files"]
    failed = False
    for name, parts in GROUPS.items():
        rows = [v["summary"] for f, v in files.items() if any(f"proofcell/{p}" in f.replace("\\", "/") for p in parts)]
        total = sum(r["num_statements"] for r in rows)
        pct = 100 * sum(r["covered_lines"] for r in rows) / total if total else 0.0
        failed |= pct < REQUIRED
        print(f"{'ok  ' if pct >= REQUIRED else 'FAIL'} {name:<10} {pct:5.1f}%  ({total} statements)")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main(*sys.argv[1:]))
