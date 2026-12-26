"""Lightweight retrieval regression check for CI (Blueprint Phase 14).

Fixed questions about a small, seeded synthetic suite, each with one known target document. The run fails when
Recall@5 or MRR falls below the committed baseline. It guards the code path; it is not a benchmark.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from proofcell.agents.tools import AuditTools
from proofcell.core.config import Settings
from proofcell.data.synthetic_generator import generate
from proofcell.rag.index_audit import build_audit_index

BASELINE = Path("configs") / "rag_regression.json"
TOLERANCE = 0.02


def questions(suite: Path, tools: AuditTools) -> list[tuple[str, dict, str]]:
    out = []
    for folder in sorted((suite / "cases").iterdir()):
        cid, found = folder.name, {d.doc_type: d for d in (tools.ingestor.ingest(p) for p in sorted(folder.glob("*.*")))}
        ev = tools.audit_case(cid, explain=False).evidence
        invoice, order = ev.get("invoice"), ev.get("work_order")
        if invoice is not None and "invoice" in found:
            out.append((f"What is the grand total of invoice {invoice.value('invoice_no')}?", {}, found["invoice"].doc_id))
        if order is not None and "work_order" in found:
            out.append((f"Which rates were agreed in work order {order.value('wo_no')}?", {}, found["work_order"].doc_id))
        if "measurement_book" in found:
            out.append(("What quantity was measured on site?", {"case_id": cid}, found["measurement_book"].doc_id))
    return out


def run_check(settings: Settings, update: bool = False) -> dict:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        s = settings.model_copy(deep=True)
        s.paths.synthetic_dir = Path(tmp) / "synthetic"
        generate(s.paths.synthetic_dir, seed=42, n_vendors=6, cases_per_vendor=5, erp_min=6, erp_max=8)
        tools = AuditTools(s)
        items = questions(s.paths.synthetic_dir, tools)
        index = build_audit_index(s, folder=Path(tmp) / "index")
        ranks = []
        for q, filters, target in items:
            ids = [h.chunk.doc_id for h in index.search(q, 5, s.rag.mode, filters).hits]
            ranks.append(ids.index(target) + 1 if target in ids else None)
        index.close()
    got = {"questions": len(items), "recall@5": round(sum(r is not None for r in ranks) / len(ranks), 4),
           "mrr": round(sum(1 / r for r in ranks if r) / len(ranks), 4)}
    path = settings.root / BASELINE
    if update:
        path.write_text(json.dumps(got, indent=2) + "\n", encoding="utf-8")
        return got | {"passed": True, "baseline": got}
    base = json.loads(path.read_text(encoding="utf-8"))
    return got | {"passed": all(got[k] >= base[k] - TOLERANCE for k in ("recall@5", "mrr")), "baseline": base}
