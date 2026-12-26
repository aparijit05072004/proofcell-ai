"""Scanned page path: deskew -> optional enhancement -> OCR -> boxes back in ORIGINAL coordinates.

Rows are grouped in the deskewed frame (where text lines are horizontal) and stored as a
ragged OCR "layout table"; every cell keeps its box on the untouched original image.
"""

from __future__ import annotations

from typing import Literal

import numpy as np

from proofcell.ingestion.normalize import clean_text
from proofcell.ingestion.ocr import OCREngine, OCRLine
from proofcell.ingestion.preprocess import (
    deskew,
    invert,
    map_points,
    normalize_polarity,
    remove_rules,
    threshold_baseline,
    to_gray,
)
from proofcell.ingestion.schema import BoundingBox, DocumentBlock, PageInfo, Table, TableCell, to_markdown

Enhancement = Literal["none", "threshold", "ssl_dae"]


def group_rows(lines: list[OCRLine], tolerance: float = 0.5) -> list[list[OCRLine]]:
    """Cluster lines whose vertical centres overlap (in the frame the lines were detected in)."""
    rows: list[list[OCRLine]] = []
    for line in sorted(lines, key=lambda ln: (ln.box[1] + ln.box[3]) / 2):
        cy = (line.box[1] + line.box[3]) / 2
        height = line.box[3] - line.box[1]
        if rows:
            last = rows[-1]
            ref_cy = np.mean([(ln.box[1] + ln.box[3]) / 2 for ln in last])
            ref_h = np.mean([ln.box[3] - ln.box[1] for ln in last])
            if abs(cy - ref_cy) <= tolerance * max(height, ref_h):
                last.append(line)
                continue
        rows.append([line])
    return [sorted(r, key=lambda ln: ln.box[0]) for r in rows]


def ocr_page(gray: np.ndarray, engine: OCREngine, doc_id: str, page_num: int, enhance: Enhancement = "none",
             denoiser=None, max_deskew: float = 10.0, min_confidence: float = 0.5, invert_bands: bool = False):
    """Return (PageInfo, blocks, tables). Coordinates are normalised to the original image."""
    gray = to_gray(gray)
    h, w = gray.shape
    straight, forward, angle = deskew(gray, max_deskew)
    if invert_bands:  # off by default: it lowered validation accuracy (configs/base.yaml)
        straight = normalize_polarity(straight)
    straight = remove_rules(straight)
    if enhance == "threshold":
        work = threshold_baseline(straight)
    elif enhance == "ssl_dae":
        if denoiser is None:
            raise ValueError("enhance='ssl_dae' needs a denoiser (proofcell.ssl.inference.Denoiser)")
        work = denoiser.denoise(straight)
    else:
        work = straight
    lines = [ln for ln in engine.recognize(work) if ln.confidence >= min_confidence]
    back = invert(forward)
    sw = work.shape[1]

    def original_box(line: OCRLine) -> BoundingBox:
        pts = map_points(line.polygon, back)
        return BoundingBox.from_absolute(pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max(), w, h)

    blocks: list[DocumentBlock] = []
    cells: list[TableCell] = []
    grid: list[list[str]] = []
    for r_idx, row in enumerate(group_rows(lines)):
        texts = []
        for c_idx, line in enumerate(row):
            text = clean_text(line.text)
            alt = clean_text(line.alt_text) if line.alt_text is not None else None
            box = original_box(line)
            texts.append(text)
            cells.append(TableCell(row=r_idx, col=c_idx, text=text, bbox=box, confidence=round(line.confidence, 4),
                                   alt_text=alt, layout_x0=round(line.box[0] / sw, 5),
                                   layout_x1=round(line.box[2] / sw, 5)))
            blocks.append(DocumentBlock(block_id=f"{doc_id}:p{page_num}:l{len(blocks)}", doc_id=doc_id,
                                        page_num=page_num, block_type="line", text=text, bbox=box,
                                        ocr_confidence=round(min(1.0, max(0.0, line.confidence)), 4), source="ocr",
                                        alt_text=alt))
        grid.append(texts)
    table = Table(table_id=f"{doc_id}:p{page_num}:ocr-rows", doc_id=doc_id, page_num=page_num, rows=grid,
                  cells=cells, markdown=to_markdown([], grid), source="ocr")
    page = PageInfo(page_num=page_num, width=float(w), height=float(h), unit="px", source="ocr", deskew_deg=angle,
                    enhancement=enhance, ocr_engine=engine.name,
                    mean_confidence=round(float(np.mean([ln.confidence for ln in lines])), 4) if lines else None)
    return page, blocks, [table] if grid else []
