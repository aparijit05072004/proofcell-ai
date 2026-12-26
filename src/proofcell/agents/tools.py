"""Deterministic tools the agents call: case audit, anomaly scoring, scan crops."""

from __future__ import annotations

import base64
import re
from dataclasses import dataclass, field
from decimal import Decimal
from functools import cached_property
from pathlib import Path

import pandas as pd

from proofcell.anomaly.dataset import LEDGER_FILE, replay_invoice_history
from proofcell.anomaly.extract import CaseEvidence, load_case
from proofcell.anomaly.features import ErpStats, case_features
from proofcell.anomaly.rules import Finding, RuleAuditor
from proofcell.core.config import Settings, get_settings
from proofcell.core.exceptions import EvidenceError
from proofcell.ingestion.forms import parse
from proofcell.ingestion.pipeline import Ingestor, doc_id_for

CASE_ID = re.compile(r"\bPC-\d{4}\b", re.IGNORECASE)


class StatelessRegistry:
    """Stable ids without a connection, so jobs may run on any thread. The application database keeps
    versions and duplicates of uploads, and the case files never change."""

    def register(self, logical_key: str, sha256: str) -> tuple[str, int, str | None]:
        return doc_id_for(logical_key), 1, None


@dataclass
class CaseAudit:
    case_id: str
    finding: Finding
    evidence: CaseEvidence
    anomaly: dict = field(default_factory=dict)
    earlier_invoices: int = 0

    @property
    def classification(self) -> str:
        """The blueprint's three classes plus the two non-findings."""
        f = self.finding
        if f.status == "ABSTAIN":
            return "INSUFFICIENT_EVIDENCE"
        if f.status == "REVIEW":
            return f.category
        return "SUSPECTED_ANOMALY" if self.anomaly.get("flag") else "NO_DISCREPANCY"


class AuditTools:
    """Rule engine, ML detector and document access for one workspace. Read-only."""

    def __init__(self, settings: Settings | None = None):
        self.s = settings or get_settings()
        self.ingestor = Ingestor(self.s, registry=StatelessRegistry())

    @cached_property
    def erp(self) -> ErpStats:
        return ErpStats.from_csv(self.s.paths.synthetic_dir / "erp_history.csv")

    @cached_property
    def detector(self):
        from proofcell.anomaly.ml_detector import AnomalyDetector

        folder = self.s.paths.models_dir / "anomaly"
        return AnomalyDetector.load(folder) if (folder / "detector.json").exists() else None

    def case_folder(self, case_id: str) -> Path:
        if not CASE_ID.fullmatch(case_id):  # also stops path traversal through a case id
            raise EvidenceError(f"Invalid case id {case_id!r}", ["a case id such as PC-0001"])
        folder = self.s.paths.synthetic_dir / "cases" / case_id.upper()
        if not folder.is_dir():
            raise EvidenceError(f"Unknown case {case_id}", [f"the documents of case {case_id}"])
        return folder

    def scan_path(self, case_id: str) -> Path | None:
        hits = sorted((self.s.paths.derived_dir / "scans").glob(f"*/{case_id.upper()}.jpg"))
        return hits[0] if hits else None

    def doc_id(self, path: Path) -> str:
        return doc_id_for(self.ingestor._logical_key(path))

    def documents(self, case_id: str) -> dict[str, Path]:
        return {p.name: p for p in sorted(self.case_folder(case_id).iterdir()) if p.is_file()}

    def audit_case(self, case_id: str, use_scan: bool = False, explain: bool = True) -> CaseAudit:
        folder = self.case_folder(case_id)
        case_id = folder.name
        scan = self.scan_path(case_id) if use_scan else None
        if use_scan and scan is None:
            raise EvidenceError(f"{case_id} has no scanned invoice", ["a scan of the invoice"])
        cfg = self.s.anomaly
        auditor = RuleAuditor(Decimal(str(cfg.amount_tolerance_inr)), Decimal(str(cfg.quantity_tolerance)))
        replayed = replay_invoice_history(auditor, self.ingestor, self.s.paths.synthetic_dir, case_id,
                                          self.s.paths.processed_dir / LEDGER_FILE)
        return self._judge(auditor, load_case(folder, self.ingestor, scan), replayed, explain)

    def audit_uploads(self, label: str, paths: dict[str, str], earlier: list[tuple]) -> CaseAudit:
        """Three-way match of uploaded documents. Roles come from their content; `earlier` holds
        (label, supplier code, invoice number, sha256) of invoices uploaded before, for duplicate detection."""
        cfg = self.s.anomaly
        auditor = RuleAuditor(Decimal(str(cfg.amount_tolerance_inr)), Decimal(str(cfg.quantity_tolerance)))
        for item in earlier:
            auditor.remember(*item)
        docs, errors = {}, {}
        for doc_id, path in paths.items():
            doc = self.ingestor.ingest(path)
            doc.doc_id = doc_id
            for part in [*doc.blocks, *doc.tables]:
                part.doc_id = doc_id
            if doc.doc_type == "unknown":
                errors[doc_id] = "document type not recognised"
            elif doc.doc_type in docs:
                raise EvidenceError(f"Two documents look like a {doc.doc_type.replace('_', ' ')}", ["one document of each kind"])
            else:
                docs[doc.doc_type] = parse(doc)
        return self._judge(auditor, CaseEvidence(label, docs, errors), len(earlier), True)

    def _judge(self, auditor: RuleAuditor, ev: CaseEvidence, replayed: int, explain: bool) -> CaseAudit:
        case_id = ev.case_id
        finding = auditor.audit(case_id, ev.docs, ev.errors)
        out = CaseAudit(case_id, finding, ev, earlier_invoices=replayed)
        if self.detector is not None and finding.status != "ABSTAIN" and finding.claimed_inr:
            out.anomaly = self._score(ev, finding, explain)
        return out

    def _score(self, ev: CaseEvidence, finding: Finding, explain: bool) -> dict:
        cfg, det = self.s.anomaly, self.detector
        row = pd.DataFrame([case_features(ev, finding, self.erp, cfg.approval_limits_inr, tuple(cfg.near_threshold_band))])
        s = det.score(row).iloc[0]
        out = {"xgb_probability": round(float(s["xgb_prob"]), 4), "isolation_score": round(float(s["if_score"]), 4),
               "threshold": round(det.thresholds["xgboost"], 4), "flag": bool(s["xgb_prob"] >= det.thresholds["xgboost"])}
        if explain:
            from proofcell.anomaly.shap_explainer import explain_row

            out["shap"] = explain_row(det.xgb, row)["contributions"]
        return out


def crop_png(path: Path, page: int, bbox: list[float], pad: float = 0.01, dpi: int = 200) -> str:
    """Base64 PNG of one region of the untouched original, for visual verification or display."""
    import pymupdf

    with pymupdf.open(path) as doc:
        p = doc[page - 1]
        r = p.rect
        clip = pymupdf.Rect(max(0, bbox[0] - pad) * r.width, max(0, bbox[1] - pad) * r.height,
                            min(1, bbox[2] + pad) * r.width, min(1, bbox[3] + pad) * r.height)
        zoom = dpi / 72 if path.suffix.lower() == ".pdf" else 1.0
        return base64.b64encode(p.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), clip=clip).tobytes("png")).decode()
