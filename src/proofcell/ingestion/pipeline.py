"""Ingestion orchestrator (Blueprint Figure 2):

    file -> SHA-256 + registry (dedup/version) -> magic-byte router
         -> digital PDF page: PyMuPDF + pdfplumber
         -> scanned page / image: deskew -> [threshold | SSL-DAE] -> PP-OCRv4 (OpenVINO)
         -> XLSX / CSV / DOCX / SQLite: structured readers
         -> CanonicalDocument JSON (doc_id + version + hash, blocks[], tables[])
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np
import pymupdf

from proofcell.core.config import Settings, get_settings
from proofcell.core.exceptions import IngestionError
from proofcell.core.logger import get_logger
from proofcell.ingestion import pdf_digital, structured
from proofcell.ingestion.registry import DocumentRegistry, doc_id_for
from proofcell.ingestion.router import detect
from proofcell.ingestion.scanned import Enhancement, ocr_page
from proofcell.ingestion.schema import CanonicalDocument

log = get_logger("ingestion")

DOC_TYPES = [
    ("supplement", ("rate revision agreement", "supplement no")),
    ("work_order", ("work order", "approved rate")),
    ("invoice", ("tax invoice", "invoice no", "total payable")),
    ("measurement_book", ("measurement book", "measured quantity")),
]


def classify(text: str) -> str:
    low = text.lower()
    scores = {name: sum(k in low for k in keys) for name, keys in DOC_TYPES}
    best = max(scores, key=lambda k: scores[k])
    return best if scores[best] else "unknown"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


class Ingestor:
    def __init__(self, settings: Settings | None = None, ocr: str | None = None, enhance: Enhancement = "none",
                 denoiser=None, registry: DocumentRegistry | None = None):
        self.settings = settings or get_settings()
        self.ocr_name = ocr or self.settings.ingestion.ocr_engine
        self.enhance = enhance
        self.denoiser = denoiser
        self.registry = registry or DocumentRegistry()
        self._engine = None

    @property
    def engine(self):
        if self._engine is None:
            from proofcell.ingestion.ocr import get_engine

            cfg = self.settings.ingestion
            self._engine = get_engine(self.ocr_name, device=cfg.ocr_device, det_model=cfg.ocr_det_model,
                                      rec_model=cfg.ocr_rec_model)
        return self._engine

    def _logical_key(self, path: Path) -> str:
        try:
            return path.resolve().relative_to(self.settings.root).as_posix()
        except ValueError:
            return path.resolve().as_posix()

    def _ocr(self, gray: np.ndarray, doc_id: str, page_num: int):
        cfg = self.settings.ingestion
        return ocr_page(gray, self.engine, doc_id, page_num, self.enhance, self.denoiser, cfg.max_deskew_deg,
                        cfg.ocr_min_confidence, cfg.invert_dark_bands)

    def ingest(self, path: Path | str) -> CanonicalDocument:
        path = Path(path)
        if not path.is_file():
            raise IngestionError(f"{path} does not exist")
        sha = sha256_file(path)
        family, mime = detect(path)
        doc_id, version, duplicate_of = self.registry.register(self._logical_key(path), sha)
        doc = CanonicalDocument(doc_id=doc_id, version=version, sha256=sha, filename=path.name,
                                source_path=self._logical_key(path), mime=mime, kind="pdf_digital",
                                duplicate_of=duplicate_of, ingested_at=datetime.now(UTC).isoformat(timespec="seconds"))
        if family == "pdf":
            results, kinds = self._pdf(path, doc_id, doc)
            doc.kind = "pdf_digital" if kinds == {"native"} else "pdf_scanned" if kinds == {"ocr"} else "pdf_mixed"
        elif family == "image":
            gray = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
            if gray is None:
                raise IngestionError(f"{path.name}: unreadable image")
            results, doc.kind = [self._ocr(gray, doc_id, 1)], "image"
        else:
            reader = {"xlsx": structured.read_xlsx, "csv": structured.read_csv, "docx": structured.read_docx,
                      "sqlite": structured.read_sqlite}[family]
            results, doc.kind = list(reader(path, doc_id)), family
        for page, blocks, tables in results:
            doc.pages.append(page)
            doc.blocks.extend(blocks)
            doc.tables.extend(tables)
        doc.doc_type = classify(" ".join(b.text for b in doc.blocks[:80]))
        if not doc.blocks:
            doc.warnings.append("No text extracted")
        log.debug(f"ingested {path.name} kind={doc.kind} type={doc.doc_type} blocks={len(doc.blocks)}")
        return doc

    def _pdf(self, path: Path, doc_id: str, doc: CanonicalDocument):
        min_chars = self.settings.ingestion.native_text_min_chars
        counts = pdf_digital.native_char_counts(path)
        native_pages = [i + 1 for i, n in enumerate(counts) if n >= min_chars]
        results = {p: r for p, r in zip(native_pages, pdf_digital.extract_pdf(path, doc_id, native_pages), strict=True)} \
            if native_pages else {}
        kinds = {"native"} if native_pages else set()
        scanned = [i + 1 for i, n in enumerate(counts) if n < min_chars]
        if scanned:
            kinds.add("ocr")
            with pymupdf.open(path) as fdoc:
                for p in scanned:
                    pix = fdoc[p - 1].get_pixmap(dpi=self.settings.ingestion.render_dpi, colorspace=pymupdf.csGRAY)
                    gray = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width)
                    results[p] = self._ocr(gray, doc_id, p)
                    doc.warnings.append(f"page {p}: no text layer, OCR applied")
        return [results[p] for p in sorted(results)], kinds


def save(doc: CanonicalDocument, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{doc.doc_id}.v{doc.version}.json"
    out.write_text(doc.model_dump_json(indent=1), encoding="utf-8")
    return out


def load(path: Path) -> CanonicalDocument:
    return CanonicalDocument.model_validate(json.loads(path.read_text(encoding="utf-8")))


__all__ = ["Ingestor", "classify", "doc_id_for", "load", "save", "sha256_file"]
