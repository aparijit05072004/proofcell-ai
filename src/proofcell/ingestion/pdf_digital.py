"""Digital PDF extraction: PyMuPDF text blocks + pdfplumber ruled tables, both with boxes."""

from __future__ import annotations

from pathlib import Path

import pdfplumber
import pymupdf

from proofcell.ingestion.normalize import clean_text
from proofcell.ingestion.schema import BoundingBox, DocumentBlock, PageInfo, Table, TableCell, to_markdown


def native_char_counts(path: Path) -> list[int]:
    with pymupdf.open(path) as doc:
        return [len(page.get_text("text").strip()) for page in doc]


def _inside(cx: float, cy: float, box: tuple[float, float, float, float]) -> bool:
    return box[0] - 1 <= cx <= box[2] + 1 and box[1] - 1 <= cy <= box[3] + 1


def extract_tables(plumber_page, doc_id: str, page_num: int) -> list[Table]:
    w, h = float(plumber_page.width), float(plumber_page.height)
    tables = []
    for t_idx, found in enumerate(plumber_page.find_tables()):
        raw = found.extract()
        cells: list[TableCell] = []
        grid: list[list[str]] = []
        for r_idx, row in enumerate(found.rows):
            texts = []
            for c_idx, cell_box in enumerate(row.cells):
                text = clean_text(raw[r_idx][c_idx] or "") if r_idx < len(raw) and c_idx < len(raw[r_idx]) else ""
                texts.append(text)
                if cell_box is not None:
                    cells.append(TableCell(row=r_idx, col=c_idx, text=text,
                                           bbox=BoundingBox.from_absolute(*cell_box, w, h)))
            grid.append(texts)
        if not grid:
            continue
        is_kv = len(grid[0]) == 2
        header, body = ([], grid) if is_kv else (grid[0], grid[1:])
        tables.append(Table(table_id=f"{doc_id}:p{page_num}:t{t_idx}", doc_id=doc_id, page_num=page_num,
                            bbox=BoundingBox.from_absolute(*found.bbox, w, h), header=header, rows=body,
                            cells=cells, markdown=to_markdown(header, body)))
    return tables


def extract_page(fitz_page, plumber_page, doc_id: str, page_num: int) -> tuple[PageInfo, list[DocumentBlock], list[Table]]:
    w, h = fitz_page.rect.width, fitz_page.rect.height
    tables = extract_tables(plumber_page, doc_id, page_num)
    table_boxes = [(t.bbox.x0 * w, t.bbox.y0 * h, t.bbox.x1 * w, t.bbox.y1 * h) for t in tables if t.bbox]
    blocks: list[DocumentBlock] = []
    for b in fitz_page.get_text("dict")["blocks"]:
        if b.get("type") != 0:
            continue
        x0, y0, x1, y1 = b["bbox"]
        if any(_inside((x0 + x1) / 2, (y0 + y1) / 2, tb) for tb in table_boxes):
            continue
        spans = [s for line in b["lines"] for s in line["spans"] if s["text"].strip()]
        if not spans:
            continue
        text = clean_text(" ".join(" ".join(s["text"] for s in line["spans"]) for line in b["lines"]))
        size = max(s["size"] for s in spans)
        bold = all(s["flags"] & 16 for s in spans)
        kind = "header" if size >= 14 or (bold and len(text) < 90 and len(b["lines"]) == 1) else "paragraph"
        blocks.append(DocumentBlock(block_id=f"{doc_id}:p{page_num}:b{len(blocks)}", doc_id=doc_id, page_num=page_num,
                                    block_type=kind, text=text, bbox=BoundingBox.from_absolute(x0, y0, x1, y1, w, h)))
    for t in tables:
        blocks.append(DocumentBlock(block_id=f"{t.table_id}", doc_id=doc_id, page_num=page_num, block_type="table",
                                    text=t.markdown, table_markdown=t.markdown, bbox=t.bbox))
        if not t.header:  # two-column key/value table
            for r_idx, row in enumerate(t.rows):
                kcell, vcell = t.cell(r_idx, 0), t.cell(r_idx, 1)
                if kcell and vcell and kcell.bbox and vcell.bbox and row[0]:
                    blocks.append(DocumentBlock(
                        block_id=f"{t.table_id}:kv{r_idx}", doc_id=doc_id, page_num=page_num, block_type="key_value",
                        text=f"{row[0]}: {row[1]}", key=row[0], value=row[1], bbox=kcell.bbox.union(vcell.bbox)))
    blocks.sort(key=lambda b: (b.bbox.y0, b.bbox.x0) if b.bbox else (0, 0))
    return PageInfo(page_num=page_num, width=w, height=h, unit="pt", source="native"), blocks, tables


def extract_pdf(path: Path, doc_id: str, pages: list[int] | None = None):
    """Yield (PageInfo, blocks, tables) for the requested 1-based pages (default: all)."""
    with pymupdf.open(path) as fdoc, pdfplumber.open(path) as pdoc:
        wanted = pages or list(range(1, len(fdoc) + 1))
        for page_num in wanted:
            yield extract_page(fdoc[page_num - 1], pdoc.pages[page_num - 1], doc_id, page_num)
