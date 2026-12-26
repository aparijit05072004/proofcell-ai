"""Provenance-preserving canonical schema (Blueprint Phase 3 §3).

Every block, table cell and later every citation points back to the untouched original:
paginated sources carry a page number + normalised [x0, y0, x1, y1] box; structured sources
(XLSX, CSV, DOCX, SQL) carry a CellRef (sheet/table + cell address) instead.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator

PIPELINE_VERSION = "ingest-1.1"  # 1.1: dual-reader OCR (alt_text) for numeric verification


class BoundingBox(BaseModel):
    x0: float = Field(ge=0.0, le=1.0)
    y0: float = Field(ge=0.0, le=1.0)
    x1: float = Field(ge=0.0, le=1.0)
    y1: float = Field(ge=0.0, le=1.0)  # normalised to the ORIGINAL page, origin top-left

    @model_validator(mode="after")
    def _ordered(self) -> BoundingBox:
        if self.x0 > self.x1 or self.y0 > self.y1:
            raise ValueError(f"Inverted box {self}")
        return self

    @classmethod
    def from_absolute(cls, x0: float, y0: float, x1: float, y1: float, width: float, height: float) -> BoundingBox:
        def clamp(v: float) -> float:
            return round(min(1.0, max(0.0, v)), 6)

        return cls(x0=clamp(x0 / width), y0=clamp(y0 / height), x1=clamp(x1 / width), y1=clamp(y1 / height))

    def union(self, other: BoundingBox) -> BoundingBox:
        return BoundingBox(x0=min(self.x0, other.x0), y0=min(self.y0, other.y0),
                           x1=max(self.x1, other.x1), y1=max(self.y1, other.y1))

    def as_list(self) -> list[float]:
        return [self.x0, self.y0, self.x1, self.y1]


class CellRef(BaseModel):
    sheet: str  # worksheet name, CSV file, "body" for DOCX, table name for SQL
    cell: str  # A1-style address, R{r}C{c}, P{n} or rowid:column


BlockType = Literal["paragraph", "header", "table", "key_value", "line"]
Source = Literal["native", "ocr"]


class DocumentBlock(BaseModel):
    block_id: str
    doc_id: str
    page_num: int = Field(ge=1)
    block_type: BlockType
    text: str
    table_markdown: str | None = None
    bbox: BoundingBox | None = None
    cell_ref: CellRef | None = None
    key: str | None = None
    value: str | None = None
    ocr_confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    source: Source = "native"
    alt_text: str | None = None  # OCR only: independent second reading by another recogniser

    @model_validator(mode="after")
    def _located(self) -> DocumentBlock:
        if self.bbox is None and self.cell_ref is None:
            raise ValueError(f"Block {self.block_id} has no provenance (bbox or cell_ref)")
        return self


class TableCell(BaseModel):
    row: int
    col: int
    text: str
    bbox: BoundingBox | None = None
    cell_ref: CellRef | None = None
    confidence: float = 1.0
    alt_text: str | None = None  # OCR only: independent second reading by another recogniser
    layout_x0: float | None = None  # horizontal extent in the deskewed frame, normalised
    layout_x1: float | None = None  # (OCR column assignment only; provenance stays in `bbox`)


class Table(BaseModel):
    table_id: str
    doc_id: str
    page_num: int
    bbox: BoundingBox | None = None
    header: list[str] = Field(default_factory=list)
    rows: list[list[str]] = Field(default_factory=list)
    cells: list[TableCell] = Field(default_factory=list)
    markdown: str = ""
    source: Source = "native"

    def cell(self, row: int, col: int) -> TableCell | None:
        return next((c for c in self.cells if c.row == row and c.col == col), None)


class PageInfo(BaseModel):
    page_num: int
    width: float
    height: float
    unit: Literal["pt", "px", "cells"] = "pt"
    source: Literal["native", "ocr", "structured"] = "native"
    deskew_deg: float = 0.0
    enhancement: Literal["none", "threshold", "ssl_dae"] = "none"
    ocr_engine: str | None = None
    mean_confidence: float | None = None


DocKind = Literal["pdf_digital", "pdf_scanned", "pdf_mixed", "image", "xlsx", "csv", "docx", "sqlite"]


class CanonicalDocument(BaseModel):
    doc_id: str
    version: int = 1
    sha256: str
    filename: str
    source_path: str
    mime: str
    kind: DocKind
    doc_type: str = "unknown"
    pages: list[PageInfo] = Field(default_factory=list)
    blocks: list[DocumentBlock] = Field(default_factory=list)
    tables: list[Table] = Field(default_factory=list)
    duplicate_of: str | None = None
    warnings: list[str] = Field(default_factory=list)
    pipeline_version: str = PIPELINE_VERSION
    ingested_at: str = ""

    def text(self) -> str:
        return "\n".join(b.text for b in self.blocks if b.block_type != "table")


def to_markdown(header: list[str], rows: list[list[str]]) -> str:
    def esc(value: str) -> str:
        return str(value).replace("|", "\\|").replace("\n", " ").strip()

    width = max([len(header)] + [len(r) for r in rows]) if (header or rows) else 0
    if width == 0:
        return ""
    head = header + [""] * (width - len(header)) if header else [f"col{i + 1}" for i in range(width)]
    lines = ["| " + " | ".join(esc(h) for h in head) + " |", "|" + "---|" * width]
    for r in rows:
        lines.append("| " + " | ".join(esc(c) for c in r + [""] * (width - len(r))) + " |")
    return "\n".join(lines)
