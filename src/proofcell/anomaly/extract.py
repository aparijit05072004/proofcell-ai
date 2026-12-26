"""Case folder -> CaseEvidence: every document ingested through the Phase 3 pipeline and parsed."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from proofcell.core.exceptions import ProofCellError
from proofcell.ingestion.forms import AuditDocument, parse
from proofcell.ingestion.pipeline import Ingestor

FILES = {"work_order": "work_order.pdf", "measurement_book": "measurement.xlsx", "invoice": "invoice.pdf",
         "supplement": "supplement.pdf"}


@dataclass
class CaseEvidence:
    case_id: str
    docs: dict[str, AuditDocument]
    errors: dict[str, str]

    def get(self, role: str) -> AuditDocument | None:
        return self.docs.get(role)


def load_case(folder: Path, ingestor: Ingestor, invoice_override: Path | None = None) -> CaseEvidence:
    """`invoice_override` swaps in e.g. a degraded scan of the invoice (OCR path)."""
    docs, errors = {}, {}
    for role, name in FILES.items():
        path = invoice_override if (role == "invoice" and invoice_override) else folder / name
        if not path.exists():
            if role != "supplement":
                errors[role] = f"{name} not found"
            continue
        try:
            docs[role] = parse(ingestor.ingest(path))
        except (ProofCellError, OSError, ValueError) as exc:
            errors[role] = f"{type(exc).__name__}: {exc}"
    return CaseEvidence(folder.name, docs, errors)
