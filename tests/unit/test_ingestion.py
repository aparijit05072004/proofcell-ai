"""Phase 3: schema, router, registry, normalisation, preprocessing, OCR post-processing."""

from decimal import Decimal

import cv2
import numpy as np
import pytest
from pydantic import ValidationError

from proofcell.ingestion.normalize import fix_numeric_token, is_unit, normalize_unit, ocr_money, parse_date
from proofcell.ingestion.preprocess import deskew, estimate_skew, invert, map_points, normalize_polarity
from proofcell.ingestion.registry import DocumentRegistry
from proofcell.ingestion.router import detect
from proofcell.ingestion.schema import BoundingBox, CanonicalDocument, CellRef, DocumentBlock


def test_bbox_validation_and_union():
    a = BoundingBox(x0=0.1, y0=0.1, x1=0.2, y1=0.2)
    b = BoundingBox.from_absolute(50, 50, 150, 100, 500, 500)
    assert a.union(b).as_list() == [0.1, 0.1, 0.3, 0.2]
    with pytest.raises(ValidationError):
        BoundingBox(x0=0.5, y0=0.1, x1=0.2, y1=0.2)


def test_block_requires_provenance():
    with pytest.raises(ValidationError):
        DocumentBlock(block_id="b", doc_id="d", page_num=1, block_type="line", text="x")
    ok = DocumentBlock(block_id="b", doc_id="d", page_num=1, block_type="key_value", text="x",
                       cell_ref=CellRef(sheet="Measurements", cell="B2"))
    doc = CanonicalDocument(doc_id="d", sha256="0" * 64, filename="f", source_path="f", mime="x", kind="xlsx",
                            blocks=[ok])
    assert CanonicalDocument.model_validate_json(doc.model_dump_json()) == doc


def test_router_magic_bytes(tmp_path):
    pdf = tmp_path / "a.bin"
    pdf.write_bytes(b"%PDF-1.7\n...")
    png = tmp_path / "b.bin"
    cv2.imwrite(str(tmp_path / "b.png"), np.zeros((4, 4), np.uint8))
    png.write_bytes((tmp_path / "b.png").read_bytes())
    assert detect(pdf)[0] == "pdf"
    assert detect(png)[0] == "image"


def test_registry_versions_and_duplicates():
    reg = DocumentRegistry()
    d1, v1, dup1 = reg.register("cases/PC-1/invoice.pdf", "aaa")
    assert (v1, dup1) == (1, None)
    assert reg.register("cases/PC-1/invoice.pdf", "aaa") == (d1, 1, None)  # idempotent
    d2, v2, _ = reg.register("cases/PC-1/invoice.pdf", "bbb")
    assert (d2, v2) == (d1, 2)  # same logical document, new bytes -> new version
    _, _, dup = reg.register("cases/PC-9/invoice.pdf", "aaa")
    assert dup == d1  # same bytes under another name -> duplicate


@pytest.mark.parametrize("raw,expected", [
    ("12,00.000.00", Decimal("1200000.00")),  # mixed separators
    ("40.0502290", Decimal("4005022.90")),  # decimal point lost
    ("4.00.59398", Decimal("400593.98")),
    ("76:00", Decimal("76.00")),  # colon read for the point
    ("-0.48", Decimal("-0.48")),
    ("0.01.", Decimal("0.01")),  # trailing speck
    ("1,23,560.96", Decimal("123560.96")),
])
def test_ocr_money_is_digit_preserving(raw, expected):
    assert ocr_money(raw) == expected


@pytest.mark.parametrize("raw", ["SUP-011", "m2", "Fe500", "", "."])
def test_ocr_money_rejects_non_numbers(raw):
    assert ocr_money(raw) is None


def test_normalisers():
    assert fix_numeric_token("1O0") == "100"
    assert fix_numeric_token("SUP") == "SUP"  # not digit-like: untouched
    assert normalize_unit("Cum") == "m3" and is_unit("sq.m") and not is_unit("Excavation")
    assert parse_date("26-05-2026") == "2026-05-26"


def _text_page(angle: float) -> np.ndarray:
    img = np.full((900, 700), 255, np.uint8)
    for i in range(14):
        cv2.putText(img, "INVOICE 1,250.00 x 800.00 = 10,00,000", (40, 80 + 55 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 0, 2)
    m = cv2.getRotationMatrix2D((350, 450), angle, 1.0)
    return cv2.warpAffine(img, m, (700, 900), borderValue=255)


def test_deskew_recovers_angle_and_maps_back():
    page = _text_page(3.0)
    est = estimate_skew(page, 10)
    assert abs(abs(est) - 3.0) < 0.3
    straight, forward, _ = deskew(page, 10)
    pts = np.array([[100.0, 100.0], [600.0, 800.0]])
    back = map_points(map_points(pts, forward), invert(forward))
    assert np.allclose(back, pts, atol=1e-6)
    assert straight.shape[0] >= page.shape[0] - 2


def test_polarity_inverts_only_dark_bands():
    img = np.full((200, 400), 255, np.uint8)
    img[20:60, 20:380] = 70  # dark header band (accent colour)
    cv2.putText(img, "AMOUNT", (40, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 255, 2)
    img[100:140, 20:380] = 238  # light label shading must stay
    out = normalize_polarity(img)
    assert out[30, 30] > 150  # band became light
    assert out[120, 30] == 238


def test_ocr_ctc_decode():
    from proofcell.ingestion.ocr import ctc_decode

    charset = ["blank", "1", "2", " "]
    probs = np.zeros((1, 5, 4), np.float32)
    for t, k in enumerate([1, 1, 0, 2, 2]):
        probs[0, t, k] = 1.0
    assert ctc_decode(probs, charset)[0][0] == "12"
