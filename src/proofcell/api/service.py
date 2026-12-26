"""Application service shared by the routes: ingestion jobs, audit runs, page rendering."""

from __future__ import annotations

import threading
import time
from functools import cached_property
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from proofcell.agents.graph import AuditGraph
from proofcell.agents.tools import AuditTools
from proofcell.api.db import AuditRecord, CitationTrace, Document, record_event
from proofcell.core.config import Settings
from proofcell.core.exceptions import EvidenceError, ProofCellError
from proofcell.core.logger import get_logger
from proofcell.ingestion.forms import parse
from proofcell.ingestion.pipeline import save

log = get_logger("api.service")


class AuditService:
    def __init__(self, settings: Settings, sessions: sessionmaker[Session], index=None, router=None, nli=None):
        self.s, self.sessions = settings, sessions
        self._index, self._router, self._nli = index, router, nli
        self.lock = threading.Lock()  # one heavy job at a time: the target machine has 8 GB of RAM
        self.tools = AuditTools(settings)

    @cached_property
    def index(self):
        from proofcell.rag.retriever import HybridIndex

        if self._index is not None:
            return self._index
        try:
            return HybridIndex.open(self.s.paths.vector_dir)
        except ProofCellError as exc:
            log.warning(f"retrieval disabled: {exc}")
            return None

    @cached_property
    def graph(self) -> AuditGraph:
        return AuditGraph(self.index, self._router, self.tools, nli=self._nli, settings=self.s)

    # ------------------------------------------------------------------------------ ingestion
    def ingest_job(self, doc_id: str) -> None:
        from proofcell.rag.chunker import structure_chunks
        from proofcell.rag.onnx_text import token_counter

        with self.lock, self.sessions() as db:
            row = db.get(Document, doc_id)
            row.status = "PROCESSING"
            db.commit()
            try:
                doc = self.tools.ingestor.ingest(row.storage_path)
                doc.doc_id, doc.filename = row.doc_id, row.filename
                for part in [*doc.blocks, *doc.tables]:
                    part.doc_id = row.doc_id
                fields = parse(doc)
                save(doc, self.s.paths.processed_dir / "canonical")
                chunks = structure_chunks(doc, token_counter(), self.s.rag.chunk_tokens, self.s.rag.chunk_overlap,
                                          effective_date=fields.value("date") or "")
                if self.index is not None and chunks:
                    self.index.add(chunks)
                row.doc_type, row.chunk_count, row.status = doc.doc_type, len(chunks), "READY"
                row.supplier_code, row.invoice_no = fields.value("supplier_code"), fields.value("invoice_no")
            except Exception as exc:  # the job must end in a state the user can see
                log.exception("ingestion failed")
                row.status, row.error = "FAILED", f"{type(exc).__name__}: {exc}"[:500]
            record_event(db, row.uploaded_by, "DOCUMENT_INGESTED", doc_id, {"status": row.status, "doc_type": row.doc_type})
            db.commit()

    # --------------------------------------------------------------------------------- audit
    def run_audit(self, db: Session, user_id: str, query: str, case_id: str | None, document_ids: list[str],
                  use_scan: bool) -> AuditRecord:
        uploads = None
        filters = {}
        if document_ids:
            rows = db.scalars(select(Document).where(Document.doc_id.in_(document_ids))).all()
            waiting = [r.filename for r in rows if r.status != "READY"]
            if len(rows) != len(set(document_ids)) or waiting:
                raise EvidenceError("Some documents are unknown or not ready", waiting or ["existing document ids"])
            filters = {"doc_id": [r.doc_id for r in rows]}
            first = min(r.created_at for r in rows)
            earlier = db.scalars(select(Document).where(Document.doc_type == "invoice", Document.created_at < first,
                                                        Document.doc_id.not_in(document_ids))).all()
            uploads = {"paths": {r.doc_id: r.storage_path for r in rows},
                       "earlier": [(f"upload {r.doc_id[:8]}", r.supplier_code, r.invoice_no, r.sha256_hash) for r in earlier]}
        start = time.perf_counter()
        with self.lock:
            result = self.graph.run(query, case_id, filters, use_scan, uploads=uploads)
        latency = round((time.perf_counter() - start) * 1000)
        finding, verdict = result.get("finding") or {}, result.get("verdict") or {}
        cosines = [h["dense_score"] for t in result["trace"] for r in t.get("retrieval", []) for h in r["hits"]
                   if h.get("dense_score") is not None]
        record = AuditRecord(requested_by=user_id, case_id=result["case_id"], query_text=query, answer=result["answer"],
                             status=result["status"], classification=result["classification"], confidence=result["confidence"],
                             discrepancy_amount=finding.get("difference_inr"), replay_cnt=result["replay_count"],
                             top1_cosine=max(cosines, default=None), latency_ms=latency, result=result,
                             hitl_status=result["hitl_status"])
        nli = (verdict.get("features") or {}).get("mean_entailment")
        model = next((m["model"] for m in reversed(result.get("llm") or [])), None)
        record.citations = [CitationTrace(doc_id=c["doc_id"], position=i, page_num=c["page"], cell_ref=c.get("cells"),
                                          bbox_json=str(c["bbox"]) if c.get("bbox") else None, nli_score=nli, llm_model_used=model,
                                          anomaly_scr=(result.get("anomaly") or {}).get("xgb_probability"))
                            for i, c in enumerate(result["citations"])]
        db.add(record)
        db.flush()
        record_event(db, user_id, "AUDIT_RUN", record.audit_id, {"case_id": record.case_id, "status": record.status,
                                                                 "classification": record.classification,
                                                                 "confidence": round(record.confidence, 4)})
        db.commit()
        return record

    # -------------------------------------------------------------------------------- viewer
    def original_path(self, db: Session, doc_id: str, case_id: str | None, use_scan: bool = False) -> Path:
        """The untouched original behind a citation. Paths come from the database or the suite, never from the caller."""
        row = db.get(Document, doc_id)
        if row is not None:
            return Path(row.storage_path)
        if case_id:
            candidates = list(self.tools.documents(case_id).values())
            if scan := self.tools.scan_path(case_id):
                candidates.append(scan)
            for p in candidates:
                if self.tools.doc_id(p) == doc_id:
                    return p
        raise EvidenceError(f"Unknown document {doc_id}")


def render_page(path: Path, page: int, boxes: list[list[float]], dpi: int = 110) -> bytes:
    """PNG of the original page with amber boxes drawn on a copy in memory. The file is never modified."""
    import pymupdf

    with pymupdf.open(path) as doc:
        if not 1 <= page <= len(doc):
            raise EvidenceError(f"Page {page} does not exist")
        p = doc[page - 1]
        if not doc.is_pdf:  # images have no drawing layer: convert the page in memory first
            with pymupdf.open("pdf", doc.convert_to_pdf()) as pdf:
                return _draw(pdf[page - 1], boxes, dpi)
        return _draw(p, boxes, dpi)


def _draw(p, boxes: list[list[float]], dpi: int) -> bytes:
    import pymupdf

    w, h = p.rect.width, p.rect.height
    for b in boxes:
        rect = pymupdf.Rect(b[0] * w - 2, b[1] * h - 2, b[2] * w + 2, b[3] * h + 2)
        p.draw_rect(rect, color=(0.85, 0.52, 0.0), fill=(1.0, 0.75, 0.0), fill_opacity=0.25, width=1.4)
    zoom = min(dpi / 72, 1600 / max(w, h))
    return p.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom)).tobytes("png")
