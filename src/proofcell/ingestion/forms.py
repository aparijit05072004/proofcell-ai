"""Domain parser: CanonicalDocument -> audit fields (header, line items, totals) with provenance.

Works identically for native PDF tables, XLSX tables and ragged OCR row-tables, using
synonym + fuzzy key matching so that 'Qty', 'Billed qty' and an OCR'd 'Quantlty' all land
in the same canonical column.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from decimal import Decimal
from functools import reduce

from rapidfuzz import fuzz, process

from proofcell.core.money import to_decimal
from proofcell.ingestion.normalize import clean_text, fix_numeric_token, is_unit, normalize_unit, ocr_money
from proofcell.ingestion.schema import BoundingBox, CanonicalDocument, Table, TableCell

HEADER_KEYS = {
    "work order no": "wo_no", "work order ref": "wo_no", "date": "date", "invoice date": "date",
    "supplier": "supplier_name", "supplier code": "supplier_code", "project": "project", "gst rate": "gst_pct",
    "rate revision ref": "revision_ref", "issued by": "issued_by", "supplement no": "supplement_no",
    "invoice no": "invoice_no", "measurement book ref": "mb_no", "mb no": "mb_no",
}
TOTAL_KEYS = {"sub total": "subtotal", "subtotal": "subtotal", "round off": "roundoff", "total payable": "total",
              "total": "total", "grand total": "total", "net payable": "total"}
# When OCR mangles a label ('Sunnlier code', 'Maaet') the VALUE's own shape still identifies the
# field. Only unambiguous document-ID patterns are used; amounts are never assigned by shape.
VALUE_SHAPES = [
    (re.compile(r"INV-\d{4}-\d{3,5}"), "invoice_no"),
    (re.compile(r"WO-\d{4}-\d{3,5}"), "wo_no"),
    (re.compile(r"MB-\d{4}-\d{3,5}"), "mb_no"),
    (re.compile(r"SUP-\d{3}"), "supplier_code"),
    (re.compile(r"\d{2}-\d{2}-\d{4}"), "date"),
]
COLUMN_KEYS = {
    "s no": "s_no", "sl": "s_no", "sno": "s_no", "item code": "item_code", "code": "item_code",
    "description": "description", "item description": "description", "unit": "unit", "quantity": "qty",
    "qty": "qty", "billed qty": "qty", "measured quantity": "qty", "est quantity": "est_qty", "rate": "rate",
    "unit rate": "rate", "approved rate": "rate", "revised rate": "rate", "original rate": "original_rate",
    "amount": "amount", "line total": "amount", "measurement date": "measured_on", "measured by": "measured_by",
}
_GST = re.compile(r"gst\s*@?\s*(\d{1,2}(?:\.\d+)?)\s*%?")
NUMERIC_COLUMNS = {"qty", "est_qty", "rate", "original_rate", "amount"}
MONEY_COLUMNS = {"rate", "original_rate", "amount"}
_CODE = re.compile(r"[A-Z]{3}")


def norm_key(text: str) -> str:
    t = clean_text(text).lower()
    t = re.sub(r"\((?:inr|%|rs)\)", " ", t)
    t = re.sub(r"[^a-z0-9%@ ]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def match_key(text: str, table: dict[str, str], cutoff: float = 84) -> str | None:
    key = norm_key(text)
    if not key:
        return None
    if key in table:
        return table[key]
    hit = process.extractOne(key, list(table), scorer=fuzz.ratio, score_cutoff=cutoff)
    return table[hit[0]] if hit else None


@dataclass
class Evidence:
    """One extracted value plus exactly where it came from on the untouched original."""

    text: str
    doc_id: str
    page: int
    bbox: list[float] | None = None
    cell: str | None = None
    source: str = "native"
    confidence: float = 1.0
    kind: str = "text"  # 'money' values are printed with exactly 2 decimals; 'quantity' / 'text' are not assumed
    alt_text: str | None = None  # OCR only: the independent second reader's text for the same box

    def ref(self) -> dict:
        loc = {"bbox": self.bbox} if self.bbox else {"cell": self.cell}
        out = {"doc_id": self.doc_id, "page": self.page, **loc, "text": self.text, "source": self.source,
               "confidence": round(self.confidence, 4)}
        if self.source == "ocr" and self.kind != "text":
            try:  # show the reader exactly how the OCR string was interpreted
                out["read_as"] = str(self.number())
            except ValueError:
                out["read_as"] = None
            out["second_reading"] = self.alt_text
            out["verified"] = self.verified
        return out

    def _parse(self, text: str) -> Decimal:
        if self.kind == "money":
            value = ocr_money(text)
            if value is None:
                raise ValueError(f"Expected one number in {text!r}")
            return value
        return to_decimal(fix_numeric_token(text))

    def number(self) -> Decimal:
        return to_decimal(self.text) if self.source != "ocr" else self._parse(self.text)

    @property
    def verified(self) -> bool:
        """Native values are exact. An OCR number is verified only when an independent second
        recogniser read the same box and produced the same value."""
        if self.source != "ocr":
            return True
        if not self.alt_text:
            return False
        try:
            return self._parse(self.text) == self._parse(self.alt_text)
        except ValueError:
            return False


@dataclass
class LineItem:
    fields: dict[str, Evidence] = field(default_factory=dict)

    def get(self, name: str) -> Evidence | None:
        return self.fields.get(name)

    def num(self, name: str) -> Decimal | None:
        ev = self.fields.get(name)
        if ev is None:
            return None
        try:
            return ev.number()
        except ValueError:
            return None

    @property
    def code(self) -> str:
        ev = self.fields.get("item_code")
        return clean_text(ev.text).upper().replace(" ", "") if ev else ""


@dataclass
class AuditDocument:
    doc_type: str
    doc_id: str
    sha256: str
    filename: str
    kind: str
    header: dict[str, Evidence] = field(default_factory=dict)
    lines: list[LineItem] = field(default_factory=list)
    totals: dict[str, Evidence] = field(default_factory=dict)
    tax_pct: Decimal | None = None
    warnings: list[str] = field(default_factory=list)
    lines_complete: bool = True  # OCR only: False when a line item may have been dropped or mis-split

    def value(self, key: str) -> str | None:
        ev = self.header.get(key)
        return clean_text(ev.text) if ev else None


_SAME = object()


def _evidence(doc: CanonicalDocument, page: int, cell: TableCell | None, text: str, source: str,
              alt=_SAME) -> Evidence:
    if cell is None:
        return Evidence(text, doc.doc_id, page, source=source)
    loc = f"{cell.cell_ref.sheet}!{cell.cell_ref.cell}" if cell.cell_ref else None
    if alt is _SAME:  # the whole cell is the value -> the second reading of the cell applies
        alt = cell.alt_text if clean_text(text) == clean_text(cell.text) else None
    return Evidence(text, doc.doc_id, page, cell.bbox.as_list() if cell.bbox else None, loc, source, cell.confidence,
                    alt_text=alt)


def _alt_piece(cell: TableCell, k: int, n: int) -> str | None:
    """Second reading of word k of an n-word OCR box, when the two readers split it the same way."""
    if cell.alt_text is None:
        return None
    alt = clean_text(cell.alt_text).split()
    return alt[k] if len(alt) == n else None


def _put_kv(out: AuditDocument, key_text: str, ev: Evidence, by_shape: bool = False) -> str | None:
    """Store a key/value pair; returns 'header', 'totals' or None (not recognised)."""
    gst = _GST.search(norm_key(key_text).replace(" ", "") if "gst" in key_text.lower() else "")
    if gst and "rate" not in key_text.lower():
        out.totals["tax"] = ev
        out.tax_pct = Decimal(gst.group(1))
        return "totals"
    name = match_key(key_text, HEADER_KEYS)
    if name and name not in out.header:
        out.header[name] = ev
        return "header"
    total = match_key(key_text, TOTAL_KEYS)
    if total and total not in out.totals:
        out.totals[total] = ev
        return "totals"
    if by_shape and not name and not total:
        value = clean_text(ev.text).replace(" ", "")
        for pattern, field_name in VALUE_SHAPES:
            if pattern.fullmatch(value) and field_name not in out.header:
                out.header[field_name] = Evidence(value, ev.doc_id, ev.page, ev.bbox, ev.cell, ev.source,
                                                  ev.confidence * 0.9)
                out.warnings.append(f"'{field_name}' identified by value shape (label read as '{key_text}')")
                return "header"
    return None


def _columns(header_cells: list[str]) -> dict[int, str]:
    mapping = {}
    for i, h in enumerate(header_cells):
        name = match_key(h, COLUMN_KEYS, cutoff=80)
        if name and name not in mapping.values():
            mapping[i] = name
    return mapping


def _is_line_table(mapping: dict[int, str]) -> bool:
    names = set(mapping.values())
    return bool(names & {"item_code", "description"}) and bool(names & {"qty", "rate", "est_qty"})


def _native_table(doc: CanonicalDocument, t: Table, out: AuditDocument) -> None:
    if not t.header and t.rows and len(t.rows[0]) == 2:
        for r, row in enumerate(t.rows):
            _put_kv(out, row[0], _evidence(doc, t.page_num, t.cell(r, 1), row[1], t.source))
        return
    mapping = _columns(t.header)
    if not _is_line_table(mapping):
        return
    offset = 1 if t.cells and min(c.row for c in t.cells) == 0 else 0
    for r, row in enumerate(t.rows):
        if not any(row):
            continue
        item = LineItem({name: _evidence(doc, t.page_num, t.cell(r + offset, i), row[i], t.source)
                         for i, name in mapping.items() if i < len(row) and row[i]})
        if item.code or item.get("description"):
            out.lines.append(item)


def _is_number(text: str) -> bool:
    if ocr_money(text) is not None:
        return True
    try:
        to_decimal(fix_numeric_token(text))
    except ValueError:
        return False
    return True


def _structural_line(doc: CanonicalDocument, t: Table, cells: list[TableCell]) -> LineItem | None:
    """Read an invoice row by shape, not by header: [S.No] CODE description unit QTY RATE AMOUNT.

    OCR of a white-on-colour header row is often garbled, and OCR sometimes merges two
    neighbouring cells ('m2 1,930.64'); this parser needs neither a clean header nor clean cell
    boundaries. Every value keeps the bbox of the OCR box it was read from.
    """
    pieces: list[tuple[str, TableCell, str | None]] = []  # (word, OCR box, second reading of that word)
    for c in cells:
        words = clean_text(c.text).split()
        for k, w in enumerate(words):
            if re.search(r"[A-Za-z0-9]", w):  # drop specks read as '.', '■'
                pieces.append((w, c, _alt_piece(c, k, len(words))))
    code_at = next((i for i, (w, _, _) in enumerate(pieces[:3])
                    if _CODE.fullmatch(re.sub(r"[^A-Za-z]", "", w) or "-") and w.isupper()), None)
    if code_at is None or len(pieces) < code_at + 5:
        return None
    nums: list[tuple[str, TableCell, str | None]] = []
    j = len(pieces)
    while j > code_at + 1 and len(nums) < 3 and _is_number(pieces[j - 1][0]):
        nums.insert(0, pieces[j - 1])
        j -= 1
    if len(nums) != 3:
        return None
    middle = pieces[code_at + 1 : j]
    if not middle:
        return None
    item = LineItem()
    code_w, code_c, _ = pieces[code_at]
    item.fields["item_code"] = _evidence(doc, t.page_num, code_c, re.sub(r"[^A-Za-z]", "", code_w).upper(), "ocr", None)
    if code_at >= 1 and pieces[code_at - 1][0].rstrip(".").isdigit():  # serial number -> completeness check
        w, c, alt = pieces[code_at - 1]
        item.fields["s_no"] = _evidence(doc, t.page_num, c, w.rstrip("."), "ocr", alt)
    if is_unit(middle[-1][0]):
        item.fields["unit"] = _evidence(doc, t.page_num, middle[-1][1], middle[-1][0], "ocr", None)
        middle = middle[:-1]
    if middle:  # the description is informational only; a row whose description was lost still counts
        desc_cells = [c for _, c, _ in middle]
        desc = _evidence(doc, t.page_num, desc_cells[0], " ".join(w for w, _, _ in middle), "ocr", None)
        desc.confidence = min(c.confidence for c in desc_cells)
        item.fields["description"] = desc
    for name, (w, c, alt) in zip(("qty", "rate", "amount"), nums, strict=True):
        item.fields[name] = _evidence(doc, t.page_num, c, w, "ocr", alt)
    return item


def _ocr_table(doc: CanonicalDocument, t: Table, out: AuditDocument) -> None:
    rows: dict[int, list[TableCell]] = {}
    for c in t.cells:
        rows.setdefault(c.row, []).append(c)
    ordered = [sorted(rows[r], key=lambda c: c.col) for r in sorted(rows)]
    header_idx, mapping = None, {}
    for i, cells in enumerate(ordered):
        m = _columns([c.text for c in cells])
        if len(m) >= 3 and set(m.values()) & {"item_code", "description", "amount"}:
            header_idx, mapping = i, m
            break
    anchors = sorted((ordered[header_idx][i].layout_x0 or 0.0, name) for i, name in mapping.items()) if header_idx is not None else []
    status: dict[int, str] = {}  # row index -> 'line' | 'totals' | 'header' | 'numeric' (unparsed, has numbers)
    for i, cells in enumerate(ordered):
        if header_idx is not None and i == header_idx:
            continue
        structural = _structural_line(doc, t, cells) if len(cells) >= 3 else None
        if structural is not None:
            out.lines.append(structural)
            status[i] = "line"
            continue
        in_lines = _is_line_table(mapping) and i > header_idx and len(cells) >= 4
        if in_lines:
            item = LineItem()
            for c in cells:
                centre = ((c.layout_x0 or 0) + (c.layout_x1 or 0)) / 2
                col = next((name for x0, name in reversed(anchors) if centre >= x0 - 0.01), anchors[0][1])
                if col in item.fields:  # OCR split one cell in two: join the text
                    prev = item.fields[col]
                    item.fields[col] = Evidence(f"{prev.text} {c.text}", prev.doc_id, prev.page, prev.bbox, None,
                                                "ocr", min(prev.confidence, c.confidence))
                else:
                    item.fields[col] = _evidence(doc, t.page_num, c, c.text, "ocr")
            if item.code and _CODE.fullmatch(item.code):
                out.lines.append(item)
                status[i] = "line"
                continue
            # not a line after all (e.g. 'GST @ 12%  36,051.31'): fall through to key/value
        got = None
        if len(cells) >= 2:
            k = _id_tail(cells)
            key = " ".join(c.text for c in cells[:-k])
            value_cells = cells[-k:]
            ev = _evidence(doc, t.page_num, value_cells[0], "".join(clean_text(c.text) for c in value_cells), "ocr",
                           value_cells[0].alt_text if k == 1 else None)
            if k > 1:
                ev.bbox = reduce(BoundingBox.union, [c.bbox for c in value_cells if c.bbox]).as_list()
                ev.confidence = min(c.confidence for c in value_cells)
            got = _put_kv(out, key, ev, by_shape=True)
        elif len(cells) == 1:
            got = _split_merged_kv(doc, t, cells[0], out)
        n_numbers = sum(_is_number(w) for c in cells for w in clean_text(c.text).split() if any(ch.isdigit() for ch in w))
        status[i] = got or ("numeric" if n_numbers >= 2 else "other")
    _check_completeness(out, status)


def _check_completeness(out: AuditDocument, status: dict[int, str]) -> None:
    """Were ALL invoice lines read? Needs S.No 1..n without gaps, and no unparsed numeric row
    between the first line and the first totals row (a dropped line hides inside such a row)."""
    line_rows = [i for i, s in status.items() if s == "line"]
    if not out.lines:
        out.lines_complete = False
        return
    first, last = min(line_rows), max(line_rows)
    totals_after = [i for i, s in status.items() if s == "totals" and i > last]
    end = min(totals_after) if totals_after else last + 1
    stray = [i for i, s in status.items() if s == "numeric" and first < i < end]
    serials = []
    for ln in out.lines:
        ev = ln.get("s_no")
        serials.append(int(ev.text) if ev is not None and ev.text.isdigit() else None)
    gaps = serials != list(range(1, len(serials) + 1))
    out.lines_complete = not stray and not gaps
    if not out.lines_complete:
        out.warnings.append(f"line items may be incomplete (S.No read as {serials}; "
                            f"{len(stray)} unparsed numeric row(s) in the line-item region)")


def _id_tail(cells: list[TableCell]) -> int:
    """How many trailing OCR boxes form the value: OCR splits 'WO-2026-0347' into 'WO-' + '2026-0347'."""
    for k in (3, 2):
        if len(cells) > k:
            joined = "".join(clean_text(c.text) for c in cells[-k:]).rstrip(".,:;")
            if any(p.fullmatch(joined) for p, _ in VALUE_SHAPES):
                return k
    return 1


def _split_merged_kv(doc: CanonicalDocument, t: Table, cell: TableCell, out: AuditDocument) -> str | None:
    """OCR sometimes merges 'Invoice no.  INV-2026-0001' into one box: peel a known key off the front."""
    text = clean_text(cell.text)
    for known in sorted({**HEADER_KEYS, **TOTAL_KEYS}, key=len, reverse=True):
        words = known.split()
        parts = text.split()
        if len(parts) > len(words) and fuzz.ratio(norm_key(" ".join(parts[: len(words)])), known) >= 88:
            alt_parts = clean_text(cell.alt_text).split() if cell.alt_text else []
            alt = " ".join(alt_parts[len(words):]) if len(alt_parts) == len(parts) else None
            return _put_kv(out, known, _evidence(doc, t.page_num, cell, " ".join(parts[len(words):]), "ocr", alt))
    # label lost entirely (only the value was detected): identify it by its shape
    return _put_kv(out, "", _evidence(doc, t.page_num, cell, text, "ocr"), by_shape=True)


def parse(doc: CanonicalDocument) -> AuditDocument:
    out = AuditDocument(doc.doc_type, doc.doc_id, doc.sha256, doc.filename, doc.kind)
    for t in doc.tables:
        (_ocr_table if t.source == "ocr" else _native_table)(doc, t, out)
    for b in doc.blocks:  # spreadsheet key/value rows
        if b.block_type == "key_value" and b.cell_ref is not None and b.key and b.value:
            ev = Evidence(b.value, doc.doc_id, b.page_num, None, f"{b.cell_ref.sheet}!{b.cell_ref.cell}", b.source)
            _put_kv(out, b.key, ev)
    for item in out.lines:
        if item.get("unit"):
            u = item.fields["unit"]
            item.fields["unit"] = Evidence(normalize_unit(u.text), u.doc_id, u.page, u.bbox, u.cell, u.source, u.confidence)
        for name, ev in item.fields.items():
            ev.kind = "money" if name in MONEY_COLUMNS else "quantity" if name in NUMERIC_COLUMNS else "text"
    for ev in out.totals.values():
        ev.kind = "money"
    for ev in out.header.values():
        if ev.source == "ocr":
            ev.text = clean_text(ev.text).rstrip(".,:;")
    if out.tax_pct is None and "gst_pct" in out.header:
        try:
            out.tax_pct = out.header["gst_pct"].number()
        except ValueError:
            out.warnings.append("Unreadable GST rate")
    return out
