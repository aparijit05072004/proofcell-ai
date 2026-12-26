"""Structured sources (XLSX, CSV, DOCX, SQLite). Provenance is a CellRef, not a page box."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

from openpyxl import load_workbook
from openpyxl.utils import get_column_letter

from proofcell.ingestion.normalize import clean_text
from proofcell.ingestion.schema import CellRef, DocumentBlock, PageInfo, Table, TableCell, to_markdown


def _cell_text(value) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return format(Decimal(repr(value)).normalize(), "f")
    if hasattr(value, "strftime"):
        return value.strftime("%d-%m-%Y")
    return clean_text(str(value))


def _regions(grid: dict[int, dict[int, str]]) -> list[list[int]]:
    """Contiguous runs of non-empty rows (blank rows separate regions)."""
    regions, current = [], []
    for r in range(1, (max(grid) if grid else 0) + 1):
        if grid.get(r):
            current.append(r)
        elif current:
            regions.append(current)
            current = []
    if current:
        regions.append(current)
    return regions


def read_xlsx(path: Path, doc_id: str):
    book = load_workbook(path, read_only=True, data_only=True)
    try:
        for s_idx, sheet in enumerate(book.worksheets, start=1):
            grid: dict[int, dict[int, str]] = {}
            for row in sheet.iter_rows():
                for cell in row:
                    text = _cell_text(cell.value)
                    if text:
                        grid.setdefault(cell.row, {})[cell.column] = text
            blocks, tables = [], []
            for region in _regions(grid):
                widths = [len(grid[r]) for r in region]
                header_row = region[0]
                is_table = len(region) >= 2 and len(grid[header_row]) >= 3 and max(widths) >= 3
                if is_table:
                    cols = sorted({c for r in region for c in grid[r]})
                    header = [grid[header_row].get(c, "") for c in cols]
                    body = [[grid[r].get(c, "") for c in cols] for r in region[1:]]
                    cells = [TableCell(row=i, col=j, text=grid[r].get(c, ""),
                                       cell_ref=CellRef(sheet=sheet.title, cell=f"{get_column_letter(c)}{r}"))
                             for i, r in enumerate(region) for j, c in enumerate(cols)]
                    t = Table(table_id=f"{doc_id}:{sheet.title}:r{header_row}", doc_id=doc_id, page_num=s_idx,
                              header=header, rows=body, cells=cells, markdown=to_markdown(header, body))
                    tables.append(t)
                    blocks.append(DocumentBlock(block_id=t.table_id, doc_id=doc_id, page_num=s_idx, block_type="table",
                                                text=t.markdown, table_markdown=t.markdown,
                                                cell_ref=CellRef(sheet=sheet.title, cell=f"A{header_row}")))
                    continue
                for r in region:
                    items = sorted(grid[r].items())
                    if len(items) == 1:
                        c, text = items[0]
                        blocks.append(DocumentBlock(block_id=f"{doc_id}:{sheet.title}:{get_column_letter(c)}{r}",
                                                    doc_id=doc_id, page_num=s_idx, block_type="header", text=text,
                                                    cell_ref=CellRef(sheet=sheet.title, cell=f"{get_column_letter(c)}{r}")))
                    for (_kc, key), (vc, value) in zip(items[0::2], items[1::2], strict=False):
                        ref = f"{get_column_letter(vc)}{r}"
                        blocks.append(DocumentBlock(block_id=f"{doc_id}:{sheet.title}:{ref}", doc_id=doc_id,
                                                    page_num=s_idx, block_type="key_value", text=f"{key}: {value}",
                                                    key=key, value=value, cell_ref=CellRef(sheet=sheet.title, cell=ref)))
            page = PageInfo(page_num=s_idx, width=float(sheet.max_column or 0), height=float(sheet.max_row or 0),
                            unit="cells", source="structured")
            yield page, blocks, tables
    finally:
        book.close()


def read_csv(path: Path, doc_id: str):
    import pandas as pd

    df = pd.read_csv(path, dtype=str, keep_default_na=False, sep=None, engine="python")
    header = [clean_text(c) for c in df.columns]
    body = [[clean_text(v) for v in row] for row in df.itertuples(index=False)]
    cells = [TableCell(row=i + 1, col=j, text=v, cell_ref=CellRef(sheet=path.name, cell=f"R{i + 2}C{j + 1}"))
             for i, row in enumerate(body) for j, v in enumerate(row)]
    t = Table(table_id=f"{doc_id}:csv", doc_id=doc_id, page_num=1, header=header, rows=body, cells=cells,
              markdown=to_markdown(header, body))
    block = DocumentBlock(block_id=t.table_id, doc_id=doc_id, page_num=1, block_type="table", text=t.markdown,
                          table_markdown=t.markdown, cell_ref=CellRef(sheet=path.name, cell="R1C1"))
    yield PageInfo(page_num=1, width=len(header), height=len(body) + 1, unit="cells", source="structured"), [block], [t]


def read_docx(path: Path, doc_id: str):
    import docx

    document = docx.Document(str(path))
    blocks, tables = [], []
    for i, para in enumerate(document.paragraphs):
        text = clean_text(para.text)
        if text:
            kind = "header" if para.style is not None and para.style.name.lower().startswith(("heading", "title")) else "paragraph"
            blocks.append(DocumentBlock(block_id=f"{doc_id}:P{i}", doc_id=doc_id, page_num=1, block_type=kind,
                                        text=text, cell_ref=CellRef(sheet="body", cell=f"P{i}")))
    for t_idx, table in enumerate(document.tables):
        grid = [[clean_text(c.text) for c in row.cells] for row in table.rows]
        if not grid:
            continue
        header, body = grid[0], grid[1:]
        cells = [TableCell(row=r, col=c, text=v, cell_ref=CellRef(sheet="body", cell=f"T{t_idx}R{r}C{c}"))
                 for r, row in enumerate(grid) for c, v in enumerate(row)]
        t = Table(table_id=f"{doc_id}:T{t_idx}", doc_id=doc_id, page_num=1, header=header, rows=body, cells=cells,
                  markdown=to_markdown(header, body))
        tables.append(t)
        blocks.append(DocumentBlock(block_id=t.table_id, doc_id=doc_id, page_num=1, block_type="table", text=t.markdown,
                                    table_markdown=t.markdown, cell_ref=CellRef(sheet="body", cell=f"T{t_idx}")))
    yield PageInfo(page_num=1, width=0, height=float(len(blocks)), unit="cells", source="structured"), blocks, tables


def read_sqlite(path: Path, doc_id: str, max_rows: int = 10_000):
    from sqlalchemy import create_engine, inspect, text

    engine = create_engine(f"sqlite:///{path.as_posix()}")
    try:
        with engine.connect() as conn:
            for p_idx, name in enumerate(inspect(conn).get_table_names(), start=1):
                result = conn.execute(text(f'SELECT rowid AS __rowid__, * FROM "{name}" LIMIT :n'), {"n": max_rows})
                cols = [c for c in result.keys() if c != "__rowid__"]  # noqa: SIM118 - iterating a Result yields rows
                rows = result.fetchall()
                body = [[_cell_text(r[i + 1]) for i in range(len(cols))] for r in rows]
                cells = [TableCell(row=i + 1, col=j, text=v, cell_ref=CellRef(sheet=name, cell=f"{rows[i][0]}:{cols[j]}"))
                         for i, row in enumerate(body) for j, v in enumerate(row)]
                t = Table(table_id=f"{doc_id}:{name}", doc_id=doc_id, page_num=p_idx, header=cols, rows=body,
                          cells=cells, markdown=to_markdown(cols, body))
                block = DocumentBlock(block_id=t.table_id, doc_id=doc_id, page_num=p_idx, block_type="table",
                                      text=t.markdown, table_markdown=t.markdown, cell_ref=CellRef(sheet=name, cell="*"))
                yield PageInfo(page_num=p_idx, width=len(cols), height=len(body), unit="cells", source="structured"), [block], [t]
    finally:
        engine.dispose()
