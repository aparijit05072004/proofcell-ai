"""Structure-aware, table-aware parent-child chunking (Blueprint Phase 6 section 2).

Rules
  * A table is an atomic child chunk with its column headers. A table longer than the encoder window
    is divided between rows, never inside one, and every part repeats the header rows.
  * Prose is packed to `max_tokens` with `overlap` tokens, and does not cross a section heading
    unless the pieces are small.
  * Every chunk keeps page, regions (boxes) or cell addresses, so a retrieved passage can be
    highlighted on the untouched original exactly like a rule finding.

Financial reports mostly use borderless tables, which a PDF reader returns as ordinary text rows.
`_page_units` rebuilds them: text on the same baseline becomes one row, and a run of numeric rows
becomes a table.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from statistics import median

from pydantic import BaseModel, Field

from proofcell.ingestion.schema import CanonicalDocument, DocumentBlock, Table

_NUMERIC = re.compile(r"^[($₹]*-?\d[\d,]*(?:\.\d+)?[)%]*$")
_DOT_LEADER = re.compile(r"(?:\s*\.){4,}")
Counter = Callable[[Sequence[str]], list[int]]


class Chunk(BaseModel):
    chunk_id: str
    doc_id: str
    page_num: int
    chunk_type: str  # prose | table | fixed
    text: str
    section: str = ""
    parent_id: str = ""  # the page this child belongs to
    doc_type: str = "unknown"
    case_id: str = ""
    effective_date: str = ""
    filename: str = ""
    regions: list[list[float]] = Field(default_factory=list)  # normalised [x0, y0, x1, y1] boxes
    cells: str = ""  # spreadsheet range, e.g. Measurements!A6:H9
    ocr_confidence: float = 1.0
    n_tokens: int = 0

    @property
    def bbox(self) -> list[float] | None:
        if not self.regions:
            return None
        xs0, ys0, xs1, ys1 = zip(*self.regions, strict=True)
        return [min(xs0), min(ys0), max(xs1), max(ys1)]

    @property
    def index_text(self) -> str:
        """What gets embedded and tokenised: the passage plus the context a reader would see around it."""
        head = " | ".join(x for x in (self.case_id, self.doc_type if self.doc_type != "unknown" else "",
                                      self.section) if x)
        return f"{head}\n{self.text}" if head else self.text


@dataclass
class _Unit:
    kind: str  # row | prose | heading | table
    text: str
    regions: list[list[float]]
    confidence: float = 1.0
    table: Table | None = None
    lines: list[tuple[str, list[list[float]]]] = field(default_factory=list)


def _tidy(text: str) -> str:
    return re.sub(r"\s+", " ", _DOT_LEADER.sub(" ", text)).strip()


def _numeric_tokens(text: str) -> int:
    return sum(bool(_NUMERIC.match(t)) for t in text.split())


def _is_row(text: str) -> bool:
    n, words = _numeric_tokens(text), len(text.split())
    return n >= 1 and words <= 40 and (n >= 2 or words <= 12) and n / words >= 0.12 and not text.endswith(".")


def _merge_baselines(blocks: list[DocumentBlock]) -> list[_Unit]:
    """Join short blocks that share a baseline ('Revenue' + '1,204' + '1,101') into one visual row."""
    out: list[tuple[list[DocumentBlock], float, float]] = []
    for b in sorted(blocks, key=lambda b: ((b.bbox.y0 + b.bbox.y1) / 2, b.bbox.x0)):
        y0, y1 = b.bbox.y0, b.bbox.y1
        if out and (y1 - y0) < 0.03:
            group, g0, g1 = out[-1]
            shared = min(y1, g1) - max(y0, g0)
            clear = all(b.bbox.x0 >= o.bbox.x1 - 0.002 or b.bbox.x1 <= o.bbox.x0 + 0.002 for o in group)
            if (g1 - g0) < 0.03 and shared > 0.6 * min(y1 - y0, g1 - g0) and clear:
                group.append(b)
                out[-1] = (group, min(g0, y0), max(g1, y1))
                continue
        out.append(([b], y0, y1))
    units = []
    for group, _, _ in out:
        group.sort(key=lambda b: b.bbox.x0)
        text = _tidy(" ".join(b.text for b in group))
        if not text:
            continue
        heading = len(group) == 1 and group[0].block_type == "header" and not _is_row(text)
        kind = "row" if _is_row(text) else "heading" if heading else "prose"
        units.append(_Unit(kind, text, [b.bbox.as_list() for b in group], min(b.ocr_confidence for b in group)))
    return units


def _reading_order(units: list[_Unit]) -> list[_Unit]:
    """Left column before right column when prose is set in two columns; otherwise top to bottom."""
    def span(u: _Unit) -> tuple[float, float]:
        return min(r[0] for r in u.regions), max(r[2] for r in u.regions)

    prose = [u for u in units if u.kind == "prose" and len(u.text) > 120]
    left = [u for u in prose if span(u)[1] <= 0.54]
    right = [u for u in prose if span(u)[0] >= 0.46]
    if len(left) < 2 or len(right) < 2 or len(left) + len(right) < 0.7 * len(prose):
        return units
    ordered, band = [], []

    def flush() -> None:
        ordered.extend([u for u in band if span(u)[0] < 0.46] + [u for u in band if span(u)[0] >= 0.46])
        band.clear()

    for u in units:
        x0, x1 = span(u)
        if x0 < 0.46 and x1 > 0.54:
            flush()
            ordered.append(u)
        else:
            band.append(u)
    flush()
    return ordered


def _group_tables(units: list[_Unit]) -> list[_Unit]:
    """Collapse runs of numeric rows (with the labels between them and headers above) into tables."""
    out: list[_Unit] = []
    i = 0
    while i < len(units):
        if units[i].kind != "row":
            out.append(units[i])
            i += 1
            continue
        j, last = i, i
        while j < len(units):
            u = units[j]
            label = u.kind in ("prose", "heading") and len(u.text) <= 70 and not u.text.endswith(".")
            if u.kind == "row":
                last = j
            elif not label or j - last > 2:
                break
            j += 1
        run = units[i:last + 1]
        if sum(u.kind == "row" for u in run) < 2:
            out.extend(units[i:last + 1])
            i = last + 1
            continue
        head: list[_Unit] = []
        while out and len(head) < 4 and out[-1].kind in ("prose", "heading") and len(out[-1].text) <= 90 \
                and not out[-1].text.endswith("."):
            head.insert(0, out.pop())
        rows = head + run
        table = _Unit("table", "", [r for u in rows for r in u.regions], min(u.confidence for u in rows))
        table.lines = [(u.text, u.regions) for u in rows]
        # header rows = everything above the first row that carries a real (non-year) figure
        first = next((k for k, u in enumerate(rows) if any(
            _NUMERIC.match(t) and not re.fullmatch(r"(?:19|20)\d\d", t) for t in u.text.split())), 0)
        table.text = str(min(first, 5))
        if head and head[0].kind == "heading":  # keep the heading as section context as well
            out.append(_Unit("heading", head[0].text, []))
        out.append(table)
        i = last + 1
    return out


def _page_units(doc: CanonicalDocument, page: int) -> list[_Unit]:
    tables = {t.table_id: t for t in doc.tables if t.page_num == page}
    text_blocks, native, loose = [], [], []
    for b in doc.blocks:
        if b.page_num != page or b.block_type == "key_value" or b.bbox is None:
            continue
        if b.block_type == "table":
            t = tables.get(b.block_id)
            width = max([len(t.header)] + [len(r) for r in t.rows]) if t else 0
            if width >= 2:
                native.append(_Unit("table", "", [b.bbox.as_list()], b.ocr_confidence, table=t))
            elif t:  # one ruled column of a wider borderless table
                loose += [DocumentBlock(block_id=f"{t.table_id}:c{c.row}", doc_id=doc.doc_id, page_num=page,
                                        block_type="line", text=c.text, bbox=c.bbox) for c in t.cells if c.text and c.bbox]
        else:
            text_blocks.append(b)
    # The full-width row usually already contains the cell's text; keep only cells that would be lost.
    text_blocks += [c for c in loose if not any(
        c.text in b.text and b.bbox.y0 - 0.02 <= (c.bbox.y0 + c.bbox.y1) / 2 <= b.bbox.y1 + 0.02 for b in text_blocks)]
    units = _group_tables(_reading_order(_merge_baselines(text_blocks)))
    for t in native:  # put ruled tables back at their vertical position
        y = t.regions[0][1]
        at = next((k for k, u in enumerate(units) if u.regions and u.regions[0][1] > y), len(units))
        units.insert(at, t)
    return units


def _table_lines(u: _Unit) -> tuple[list[tuple[str, list]], list[tuple[str, list]]]:
    """(header lines, body lines) of a table unit; each line carries its own regions."""
    if u.table is None:
        n = int(u.text or 0)
        return u.lines[:n], u.lines[n:]
    t = u.table

    def regions(row: int) -> list:
        return [c.bbox.as_list() for c in t.cells if c.row == row and c.bbox]

    def clean(cells: list[str]) -> str:
        return " | ".join(re.sub(r"\s+", " ", str(c)).strip() for c in cells)

    if not t.header:
        return [], [(": ".join(c for c in r if c), regions(i)) for i, r in enumerate(t.rows)]
    return [(clean(t.header), regions(0))], [(clean(r), regions(i + 1)) for i, r in enumerate(t.rows)]


def _pack(lines: list[tuple[str, list]], sizes: list[int], budget: int) -> list[list[tuple[str, list]]]:
    parts, part, used = [], [], 0
    for line, size in zip(lines, sizes, strict=True):
        if part and used + size > budget:
            parts.append(part)
            part, used = [], 0
        part.append(line)
        used += size
    return [*parts, part] if part else parts


def _structured_sheet(doc: CanonicalDocument, count: Counter, max_tokens: int, meta: dict) -> list[Chunk]:
    """XLSX / CSV / SQL / DOCX: provenance is a cell range, not a box."""
    chunks = []
    for t in doc.tables:
        cells = [c for c in t.cells if c.cell_ref]
        sheet = cells[0].cell_ref.sheet if cells else ""
        head, body = _table_lines(_Unit("table", "", [], table=t))
        sizes = count([x[0] for x in body]) if body else []
        for part in _pack(body, sizes, max_tokens - sum(count([h[0] for h in head]) if head else [0])) or [[]]:
            span = f"{sheet}!{cells[0].cell_ref.cell}:{cells[-1].cell_ref.cell}" if cells else ""
            chunks.append(Chunk(chunk_id="", doc_id=doc.doc_id, page_num=t.page_num, chunk_type="table",
                                text="\n".join(x[0] for x in head + part), section=sheet, cells=span, **meta))
    in_tables = {c.cell_ref.cell for t in doc.tables for c in t.cells if c.cell_ref}
    loose = [b for b in doc.blocks if b.cell_ref and b.cell_ref.cell not in in_tables
             and b.block_type not in ("table", "line")]
    if loose:
        text = "\n".join(dict.fromkeys(_tidy(b.text) for b in loose))
        chunks.insert(0, Chunk(chunk_id="", doc_id=doc.doc_id, page_num=1, chunk_type="prose", text=text,
                               section=loose[0].cell_ref.sheet,
                               cells=f"{loose[0].cell_ref.sheet}!{loose[0].cell_ref.cell}:{loose[-1].cell_ref.cell}", **meta))
    return chunks


def structure_chunks(doc: CanonicalDocument, count: Counter, max_tokens: int = 400, overlap: int = 60,
                     min_tokens: int = 80, **meta) -> list[Chunk]:
    meta = {"doc_type": doc.doc_type, "filename": doc.filename, **meta}
    if doc.kind in ("xlsx", "csv", "sqlite", "docx"):
        chunks = _structured_sheet(doc, count, max_tokens, meta)
    else:
        chunks = []
        for page in doc.pages:
            chunks += _page_chunks(doc, page.page_num, count, max_tokens, overlap, min_tokens, meta)
    return _finish(chunks, count, "s")


def _finish(chunks: list[Chunk], count: Counter, tag: str) -> list[Chunk]:
    chunks = [c for c in chunks if c.text.strip()]
    for i, (c, n) in enumerate(zip(chunks, count([c.text for c in chunks]) if chunks else [], strict=True)):
        c.chunk_id, c.parent_id, c.n_tokens = f"{c.doc_id}:{tag}{i}", f"{c.doc_id}:p{c.page_num}", n
    return chunks


def _page_chunks(doc: CanonicalDocument, page: int, count: Counter, max_tokens: int, overlap: int, min_tokens: int,
                 meta: dict) -> list[Chunk]:
    out: list[Chunk] = []
    section = ""
    buffer: list[tuple[str, list, float, int]] = []  # text, regions, confidence, tokens

    def emit(kind: str, text: str, regions: list, conf: float, sec: str) -> None:
        out.append(Chunk(chunk_id="", doc_id=doc.doc_id, page_num=page, chunk_type=kind, text=text, section=sec[:160],
                         regions=regions, ocr_confidence=round(conf, 4), **meta))

    buffer_section = ""

    def flush(keep_overlap: bool = False) -> None:
        nonlocal buffer
        if buffer:
            emit("prose", "\n".join(b[0] for b in buffer), [r for b in buffer for r in b[1]],
                 min(b[2] for b in buffer), buffer_section)
        tail, used = [], 0
        if keep_overlap:
            for b in reversed(buffer):
                if used + b[3] > overlap:
                    break
                tail.insert(0, b)
                used += b[3]
        buffer = tail

    for u in _page_units(doc, page):
        if u.kind == "table":
            head, body = _table_lines(u)
            head_n = sum(count([h[0] for h in head])) if head else 0
            sizes = count([b[0] for b in body]) if body else []
            for part in _pack(body, sizes, max(max_tokens - head_n, max_tokens // 2)) or [[]]:
                rows = head + part
                emit("table", "\n".join(r[0] for r in rows), [x for r in rows for x in r[1]] or u.regions, u.confidence,
                     section)
            continue
        if u.kind == "heading":
            if sum(b[3] for b in buffer) >= min_tokens:
                flush()
            section = u.text
            if not u.regions:  # context marker only; its text already sits in the table chunk
                continue
        if not buffer:
            buffer_section = section
        for piece in _split_long(u.text, count, max_tokens):
            n = count([piece])[0]
            if buffer and sum(b[3] for b in buffer) + n > max_tokens:
                flush(keep_overlap=True)
                buffer_section = section
            buffer.append((piece, u.regions, u.confidence, n))
    flush()
    return out


def _split_long(text: str, count: Counter, max_tokens: int) -> list[str]:
    if count([text])[0] <= max_tokens:
        return [text]
    sentences = re.split(r"(?<=[.;:?!])\s+", text)
    sizes = count(sentences)
    pieces = ["  ".join(s[0] for s in part).replace("  ", " ")
              for part in _pack([(s, []) for s in sentences], sizes, max_tokens)]
    out = []
    for p in pieces:  # a single over-long "sentence" falls back to word windows
        words, n = p.split(), count([p])[0]
        step = max(1, int(len(words) * max_tokens / n)) if n > max_tokens else len(words)
        out += [" ".join(words[i:i + step]) for i in range(0, len(words), step)]
    return out


def fixed_chunks(doc: CanonicalDocument, words: dict[int, list[tuple[str, list[float]]]], count: Counter,
                 max_tokens: int = 400, overlap: int = 60, **meta) -> list[Chunk]:
    """EXP-2 baseline: fixed windows over the raw PDF word stream, blind to tables and headings."""
    out: list[Chunk] = []
    for page, items in words.items():
        sizes = count([w for w, _ in items]) if items else []
        start = 0
        while start < len(items):
            end, used = start, 0
            while end < len(items) and (used + sizes[end] <= max_tokens or end == start):
                used += sizes[end]
                end += 1
            out.append(Chunk(chunk_id="", doc_id=doc.doc_id, page_num=page, chunk_type="fixed",
                             text=" ".join(w for w, _ in items[start:end]), regions=[b for _, b in items[start:end]],
                             doc_type=doc.doc_type, filename=doc.filename, **meta))
            if end >= len(items):
                break
            back = used = 0
            while end - back - 1 > start and used + sizes[end - back - 1] <= overlap:
                used += sizes[end - back - 1]
                back += 1
            start = end - back
    return _finish(out, count, "f")


def median_tokens(chunks: list[Chunk]) -> float:
    return float(median(c.n_tokens for c in chunks)) if chunks else 0.0
