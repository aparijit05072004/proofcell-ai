"""Readers, OCR post-processing, the scan path, corpus building and the text-model wrapper, without downloads."""

import json
import sqlite3
import zipfile
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pytest

from proofcell.core.config import get_settings
from proofcell.core.exceptions import IngestionError, ModelNotFoundError, UnsupportedFormatError
from proofcell.ingestion import ocr
from proofcell.ingestion.pipeline import Ingestor, load, save
from proofcell.ingestion.router import detect
from tests.unit.test_rag import HashEmbedder


# ------------------------------------------------------------------------------ structured files
def test_csv_cells_keep_their_address(tmp_path, ingestor):
    p = tmp_path / "ledger.csv"
    p.write_text("item;rate\nEXC;800.00\nRCC;5,400.00\n", encoding="utf-8")
    doc = ingestor.ingest(p)
    t = doc.tables[0]
    assert t.header == ["item", "rate"] and t.rows[1] == ["RCC", "5,400.00"]
    assert next(c for c in t.cells if c.text == "5,400.00").cell_ref.cell == "R3C2"


def test_docx_paragraphs_and_tables(tmp_path, ingestor):
    import docx

    d = docx.Document()
    d.add_heading("Work Order WO-1", 1)
    d.add_paragraph("Rates are fixed for 2026.")
    t = d.add_table(rows=2, cols=2)
    for (r, c), v in {(0, 0): "Item", (0, 1): "Rate", (1, 0): "EXC", (1, 1): "800"}.items():
        t.cell(r, c).text = v
    d.save(tmp_path / "wo.docx")
    doc = ingestor.ingest(tmp_path / "wo.docx")
    assert [b.block_type for b in doc.blocks] == ["header", "paragraph", "table"]
    assert doc.tables[0].rows == [["EXC", "800"]] and doc.tables[0].cells[-1].cell_ref.cell == "T0R1C1"


def test_sqlite_rows_are_addressed_by_rowid(tmp_path, ingestor):
    db = sqlite3.connect(tmp_path / "erp.db")
    db.execute("CREATE TABLE bills (no TEXT, amount REAL)")
    db.executemany("INSERT INTO bills VALUES (?, ?)", [("A-1", 10.5), ("A-2", 1200000.0)])
    db.commit()
    db.close()
    doc = ingestor.ingest(tmp_path / "erp.db")
    cell = next(c for c in doc.tables[0].cells if c.text == "1200000")  # no 1.2e+06, no trailing .0
    assert (cell.cell_ref.sheet, cell.cell_ref.cell) == ("bills", "2:amount")


def test_type_comes_from_content_not_from_the_name(tmp_path):
    def file(name, data):
        (tmp_path / name).write_bytes(data)
        return tmp_path / name

    assert detect(file("a.pdf", b"\x89PNG\r\n\x1a\n" + b"0" * 9))[0] == "image"
    assert detect(file("a.bin", b"II*\x00" + b"0" * 12))[1] == "image/tiff"
    assert detect(file("b.bin", b"\xff\xd8\xff" + b"0" * 12))[1] == "image/jpeg"
    with zipfile.ZipFile(tmp_path / "z.xlsx", "w") as z:
        z.writestr("hello.txt", "x")
    for bad in (tmp_path / "z.xlsx", file("c.xlsx", b"PK\x03\x04broken"), file("d.csv", b"\xff\xfe\x00\x01"), file("e.exe", b"MZ")):
        with pytest.raises(UnsupportedFormatError):
            detect(bad)


def test_missing_and_unreadable_files(tmp_path, ingestor):
    with pytest.raises(IngestionError):
        ingestor.ingest(tmp_path / "nothing.pdf")
    (tmp_path / "x.png").write_bytes(b"\x89PNG\r\n\x1a\nnot an image")
    with pytest.raises(IngestionError):
        ingestor.ingest(tmp_path / "x.png")


# ------------------------------------------------------------------------------------- OCR engine
def fake_ppocr(verifier_text="1"):
    """The real engine code around stand-ins for the networks: dark pixels are text, every crop reads '12'."""
    def det(x):
        dark = (x[0].mean(axis=0) < 0).astype(np.float32)
        return [cv2.GaussianBlur(cv2.dilate(dark, np.ones((9, 25))), (5, 5), 0)[None, None]]

    def rec(symbols):
        def run(batch):
            out = np.zeros((len(batch), 6, 4), np.float32)
            out[:, :, 0] = 0.9
            for t, s in enumerate(symbols):
                out[:, 2 * t, 0], out[:, 2 * t, int(s)] = 0.0, 0.95
            return [out]
        return run

    e = ocr.PPOCREngine.__new__(ocr.PPOCREngine)
    e.det, e.rec, e.verifier = det, rec("12"), rec(verifier_text)
    e.charset = e.verifier_charset = ["blank", "1", "2", "3"]
    e.max_side, e.rec_h = 640, 48
    return e


def text_image():
    img = np.full((400, 600), 255, np.uint8)
    for x, y in ((40, 100), (350, 100), (40, 250)):
        cv2.putText(img, "1200", (x, y), cv2.FONT_HERSHEY_SIMPLEX, 1.5, 0, 4)
    return img


def test_engine_finds_lines_in_reading_order_and_reads_figures_twice():
    lines = fake_ppocr("13").recognize(text_image())
    assert len(lines) == 3
    assert lines[0].box[0] < lines[1].box[0] and lines[2].box[1] > lines[0].box[3]  # left, right, then below
    assert all((ln.text, ln.alt_text) == ("12", "13") for ln in lines)  # the disagreement stays visible
    assert fake_ppocr().recognize(np.full((200, 200), 255, np.uint8)) == []


def test_boxes_grow_back_to_cover_the_text():
    prob = np.zeros((100, 200), np.float32)
    prob[45:55, 50:150] = 0.9
    prob[10:12, 10:12] = 0.9  # a speck
    prob[80:90, 50:150] = 0.35  # visible, but not convincing
    boxes = ocr.db_postprocess(prob, (200, 400))
    assert len(boxes) == 1
    (x0, y0), (x1, y1) = boxes[0].min(axis=0), boxes[0].max(axis=0)
    assert x0 < 100 and x1 > 298 and y0 < 90 and y1 > 108


def test_vertical_text_is_turned():
    img = np.zeros((200, 200, 3), np.uint8)
    assert ocr.crop_rotated(img, np.array([[10, 10], [30, 10], [30, 150], [10, 150]], np.float32)).shape[1] == 140


def test_missing_ocr_models_say_what_to_run(tmp_path):
    with pytest.raises(ModelNotFoundError, match="download-ocr"):
        ocr.get_engine("ppocr", tmp_path)


@pytest.mark.parametrize("kind", ["png", "pdf"])
def test_scanned_page_boxes_are_on_the_original(tmp_path, kind):
    import pymupdf

    png = tmp_path / "scan.png"
    cv2.imwrite(str(png), text_image())
    path = png
    if kind == "pdf":
        path = tmp_path / "scan.pdf"
        with pymupdf.open() as d:
            d.new_page(width=600, height=400).insert_image(pymupdf.Rect(0, 0, 600, 400), filename=str(png))
            d.save(path)
    ing = Ingestor(get_settings())
    ing._engine = fake_ppocr()
    doc = ing.ingest(path)
    assert doc.kind == ("image" if kind == "png" else "pdf_scanned")
    first = doc.blocks[0]
    assert first.source == "ocr" and first.alt_text == "1" and first.ocr_confidence > 0.9
    (w, h), _ = cv2.getTextSize("1200", cv2.FONT_HERSHEY_SIMPLEX, 1.5, 4)
    x0, y0, x1, y1 = 40 / 600, (100 - h) / 400, (40 + w) / 600, 100 / 400  # where the text was drawn
    b = first.bbox
    assert b.x0 <= x0 and b.x1 >= x1 and b.y0 <= y0 and b.y1 >= y1
    assert abs((b.x0 + b.x1) - (x0 + x1)) < 0.04 and abs((b.y0 + b.y1) - (y0 + y1)) < 0.04
    assert load(save(doc, tmp_path / "out")) == doc


# ----------------------------------------------------------------------------- Phase 3 validation
def test_validation_rows_and_field_comparison(tiny_suite, ingestor, monkeypatch):
    from proofcell.ingestion import validate
    from proofcell.ingestion.forms import parse

    case = tiny_suite / "cases" / "PC-0001"
    monkeypatch.setattr(validate, "provenance_sample", lambda _s: [("pdf", case / "invoice.pdf"), ("xlsx", case / "measurement.xlsx")])
    rows = validate.run_provenance(get_settings())
    assert rows["pass"].all() and rows["dedup_detected"].all()
    a, b = (parse(ingestor.ingest(tiny_suite / "cases" / c / "invoice.pdf")) for c in ("PC-0001", "PC-0002"))
    assert all(r["ok"] for r in validate.compare_invoice(a, a))
    assert not any(r["ok"] for r in validate.compare_invoice(a, None))
    assert not next(r["ok"] for r in validate.compare_invoice(a, b) if r["field"] == "invoice_no")


# --------------------------------------------------------------------------------- corpora, index
def test_tatdqa_corpus_and_gold_locations(tiny_suite, tmp_path, monkeypatch):
    from proofcell.rag import corpus

    s = get_settings().model_copy(deep=True)
    s.paths.raw_dir, s.paths.data_dir = tmp_path / "raw", tmp_path / "data"
    folder = s.paths.raw_dir / "tatdqa"
    folder.mkdir(parents=True)
    pdf = (tiny_suite / "cases" / "PC-0001" / "invoice.pdf").read_bytes()
    layout = {"pages": [{"bbox": [0, 0, 600, 800], "blocks": [{"uuid": "b1", "bbox": [60, 80, 300, 160], "text": "Total 5"}]}]}
    with zipfile.ZipFile(folder / "tatdqa_docs_dev.zip", "w") as z:
        z.writestr("dev/r1.pdf", pdf)
        z.writestr("dev/r1.json", json.dumps(layout))
        z.writestr("dev/.ipynb_checkpoints/r1-checkpoint.pdf", pdf)
        z.writestr("dev/broken.pdf", b"not a pdf")
    q = {"uid": "q1", "question": "Total?", "answer": ["5"], "answer_type": "span", "scale": "", "block_mapping": [{"b1": [0, 1]}, {"gone": [0, 1]}]}
    (folder / "tatdqa_dataset_dev.json").write_text(json.dumps([{"doc": {"uid": "r1", "source": "acme_2019.pdf"}, "questions": [q]}]), encoding="utf-8")
    monkeypatch.setattr(corpus, "ProcessPoolExecutor", ThreadPoolExecutor)
    out = corpus.build_tatdqa("dev", s)
    assert set(corpus.load_canonical(out)) == {"r1"}  # the copy is skipped, the broken file does not stop the build
    got = corpus.tatdqa_questions("dev", s)[0]
    assert got["gold"] == [{"page": 1, "bbox": [0.1, 0.1, 0.5, 0.2], "text": "Total 5"}]


def test_audit_index_can_be_reopened(tiny_suite, tmp_path, monkeypatch):
    from proofcell.rag import retriever
    from proofcell.rag.index_audit import build_audit_index

    monkeypatch.setattr(retriever, "_default_embedder", HashEmbedder)
    s = get_settings().model_copy(deep=True)
    s.paths.synthetic_dir = tiny_suite
    index = build_audit_index(s, ["PC-0001", "PC-0002"], tmp_path / "vec")
    n = len(index.chunks)
    index.close()
    again = retriever.HybridIndex.open(tmp_path / "vec")
    assert len(again.chunks) == n
    hits = again.search("measured quantity", 5, "rrf", {"case_id": "PC-0002"}).hits
    assert hits and {h.chunk.case_id for h in hits} == {"PC-0002"}
    assert not any("quantity_mismatch" in c.text or "scenario" in c.text for c in again.chunks)  # labels stay out
    again.close()


# --------------------------------------------------------------------------------- text-model wrapper
@pytest.mark.parametrize("static", [None, 4])
def test_text_model_keeps_input_order_and_pads(tmp_path, static):
    onnx = pytest.importorskip("onnx")
    from tokenizers import Tokenizer, models, pre_tokenizers

    from proofcell.rag.onnx_text import OnnxTextModel, Reranker

    h, T = onnx.helper, onnx.TensorProto
    graph = h.make_graph(  # logit = sum of the token ids, so padding (id 0) cannot change it
        [h.make_node("Cast", ["input_ids"], ["f"], to=T.FLOAT), h.make_node("ReduceSum", ["f", "axes"], ["logits"], keepdims=1)], "g",
        [h.make_tensor_value_info("input_ids", T.INT64, ["b", "s"])], [h.make_tensor_value_info("logits", T.FLOAT, ["b", 1])],
        [h.make_tensor("axes", T.INT64, [1], [1])])
    onnx.save(h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=9), str(tmp_path / "model.onnx"))
    (tmp_path / "config.json").write_text('{"pad_token_id": 0}', encoding="utf-8")
    tok = Tokenizer(models.WordLevel({"[PAD]": 0, "one": 1, "two": 2, "ten": 10}, unk_token="[PAD]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.save(str(tmp_path / "tokenizer.json"))
    m = OnnxTextModel(tmp_path, max_length=8, static_batch=static)
    assert m.run(["ten two two", "one", "two one", "ten", "one one one one"], batch_size=2).reshape(-1).tolist() == [14, 1, 3, 10, 4]
    if static is None:
        p = Reranker(tmp_path).score("one", ["two", "ten"])
        assert p[1] > p[0] > 0.5 and Reranker(tmp_path).score("one", []).size == 0


def test_missing_text_models_say_what_to_run(tmp_path):
    from proofcell.rag.onnx_text import OnnxTextModel

    with pytest.raises(ModelNotFoundError, match="download-text"):
        OnnxTextModel(tmp_path)
