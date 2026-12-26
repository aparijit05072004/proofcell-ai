"""Index the audit suite (work orders, measurement books, invoices, supplements) for the agents."""

from __future__ import annotations

from pathlib import Path

from proofcell.core.config import Settings
from proofcell.core.logger import get_logger
from proofcell.ingestion.forms import parse
from proofcell.ingestion.pipeline import Ingestor
from proofcell.rag.chunker import Chunk, structure_chunks
from proofcell.rag.onnx_text import token_counter
from proofcell.rag.retriever import HybridIndex

log = get_logger("rag.index")


def document_chunks(path: Path, ingestor: Ingestor, settings: Settings, case_id: str = "") -> list[Chunk]:
    doc = ingestor.ingest(path)
    cfg = settings.rag
    return structure_chunks(doc, token_counter(), cfg.chunk_tokens, cfg.chunk_overlap, case_id=case_id,
                            effective_date=parse(doc).value("date") or "")


def build_audit_index(settings: Settings, case_ids: list[str] | None = None, folder: Path | None = None) -> HybridIndex:
    """Only the documents themselves are indexed. Labels, splits and scenario names never are."""
    cases = settings.paths.synthetic_dir / "cases"
    wanted = case_ids or sorted(p.name for p in cases.iterdir() if p.is_dir())
    ing, chunks = Ingestor(settings), []
    for n, cid in enumerate(wanted, 1):
        for path in sorted((cases / cid).glob("*.*")):
            chunks += document_chunks(path, ing, settings, cid)
        if n % 100 == 0:
            log.info(f"chunked {n}/{len(wanted)} cases ({len(chunks)} chunks)")
    index = HybridIndex.build(chunks, folder or settings.paths.vector_dir)
    log.info(f"indexed {len(chunks)} chunks from {len(wanted)} cases")
    return index
