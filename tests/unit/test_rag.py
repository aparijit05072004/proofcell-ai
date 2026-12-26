import numpy as np
import pytest

from proofcell.eval.retrieval import relevance, score_ranking
from proofcell.ingestion.schema import (
    BoundingBox,
    CanonicalDocument,
    CellRef,
    DocumentBlock,
    PageInfo,
    Table,
    TableCell,
)
from proofcell.rag.bm25 import BM25, tokenize
from proofcell.rag.chunker import Chunk, fixed_chunks, structure_chunks
from proofcell.rag.retriever import HybridIndex, rrf_fuse


def count(texts):
    return [len(t.split()) for t in texts]


def make_doc(rows, kind="pdf_digital", tables=()):
    """rows: (block_type, text, x0, y0, x1, y1)"""
    blocks = [DocumentBlock(block_id=f"b{i}", doc_id="D", page_num=1, block_type=t, text=text,
                            bbox=BoundingBox(x0=x0, y0=y0, x1=x1, y1=y1)) for i, (t, text, x0, y0, x1, y1) in enumerate(rows)]
    return CanonicalDocument(doc_id="D", sha256="0", filename="f.pdf", source_path="f.pdf", mime="application/pdf",
                             kind=kind, pages=[PageInfo(page_num=1, width=100, height=100)], blocks=blocks, tables=list(tables))


class HashEmbedder:
    """Deterministic bag-of-words vectors: enough to test plumbing without a model download."""

    def _vec(self, text):
        v = np.zeros(64, np.float32)
        for t in tokenize(text):
            v[sum(ord(c) * (i + 1) for i, c in enumerate(t)) % 64] += 1
        return v / (np.linalg.norm(v) or 1)

    def passages(self, texts):
        return np.stack([self._vec(t) for t in texts])

    def query(self, text):
        return self._vec(text)


class KeywordReranker:
    def score(self, query, passages):
        return np.array([1.0 if "revised" in p else 0.1 for p in passages])


def test_amounts_and_ids_tokenize_canonically():
    assert tokenize("12,00,000.00") == tokenize("1,200,000") == ["1200000"]
    assert tokenize("800.50") == ["800.5"]
    assert "inv-2026-0412" in tokenize("Invoice INV-2026-0412")


def test_bm25_prefers_the_exact_invoice_number():
    texts = ["Tax invoice INV-2026-0412 total 100", "Tax invoice INV-2026-0413 total 100", "Work order"]
    scores = BM25(texts).scores("show invoice INV-2026-0412")
    assert scores.argmax() == 0
    assert scores[0] > scores[1] > scores[2] == 0


def test_bm25_handles_empty_and_unknown():
    assert BM25([]).scores("x").shape == (0,)
    assert BM25(["alpha"]).scores("beta").tolist() == [0.0]


def test_rrf_matches_the_formula():
    fused = dict(rrf_fuse([[7, 8], [8, 9]], k=60))
    assert fused[8] == pytest.approx(1 / 62 + 1 / 61)
    assert fused[7] == pytest.approx(1 / 61)
    assert next(iter(fused)) == 8


def test_borderless_rows_become_one_table_with_header():
    doc = make_doc([
        ("header", "Revenue by region", 0.1, 0.10, 0.4, 0.12),
        ("paragraph", "$ million 2019 2018", 0.1, 0.14, 0.9, 0.16),
        ("paragraph", "Americas", 0.1, 0.18, 0.3, 0.20), ("paragraph", "196.9 184.6", 0.7, 0.18, 0.9, 0.20),
        ("paragraph", "Asia Pacific 7.4 4.4", 0.1, 0.22, 0.9, 0.24),
        ("paragraph", "The table above shows revenue by the location of the customer in each year.", 0.1, 0.30, 0.9, 0.34)])
    chunks = structure_chunks(doc, count)
    table = next(c for c in chunks if c.chunk_type == "table")
    assert "Americas 196.9 184.6" in table.text  # cells on one baseline are joined
    assert "2019 2018" in table.text
    assert not any("184.6" in c.text for c in chunks if c.chunk_type == "prose")
    assert all(c.regions and c.doc_id == "D" for c in chunks)


def test_long_table_splits_between_rows_and_repeats_header():
    header, rows = ["Item code", "Rate"], [[f"IT{i}", str(100 + i)] for i in range(60)]
    box = BoundingBox(x0=0.1, y0=0.1, x1=0.9, y1=0.9)
    cells = [TableCell(row=r, col=c, text=v, bbox=box) for r, row in enumerate([header, *rows]) for c, v in enumerate(row)]
    table = Table(table_id="T", doc_id="D", page_num=1, bbox=box, header=header, rows=rows, cells=cells)
    doc = make_doc([])
    doc.tables = [table]
    doc.blocks = [DocumentBlock(block_id="T", doc_id="D", page_num=1, block_type="table", text="t", bbox=box)]
    chunks = structure_chunks(doc, count, max_tokens=50)
    assert len(chunks) > 1
    assert all(c.text.startswith("Item code | Rate") for c in chunks)
    body = [line for c in chunks for line in c.text.splitlines()[1:]]
    assert body == [f"IT{i} | {100 + i}" for i in range(60)]  # every row whole, once, in order


def test_spreadsheet_chunks_cite_a_cell_range():
    cells = [TableCell(row=r, col=c, text=v, cell_ref=CellRef(sheet="M", cell=f"{'AB'[c]}{r + 1}"))
             for r, row in enumerate([["Item", "Qty"], ["EXC", "1250"]]) for c, v in enumerate(row)]
    doc = make_doc([], kind="xlsx")
    doc.tables = [Table(table_id="T", doc_id="D", page_num=1, header=["Item", "Qty"], rows=[["EXC", "1250"]], cells=cells)]
    (chunk,) = structure_chunks(doc, count)
    assert chunk.cells == "M!A1:B2"
    assert "EXC | 1250" in chunk.text


def test_fixed_windows_overlap_and_cover_everything():
    words = {1: [(f"w{i}", [0, 0, 1, 1]) for i in range(100)]}
    chunks = fixed_chunks(make_doc([]), words, count, max_tokens=40, overlap=10)
    texts = [c.text.split() for c in chunks]
    assert texts[0][-10:] == texts[1][:10]
    assert {w for t in texts for w in t} == {f"w{i}" for i in range(100)}


@pytest.fixture
def index():
    rows = [("PC-1", "work_order", "approved rate excavation 800"), ("PC-1", "supplement", "revised rate excavation 960"),
            ("PC-2", "work_order", "approved rate plaster 310"), ("PC-2", "invoice", "invoice INV-2026-0412 plaster")]
    chunks = [Chunk(chunk_id=f"c{i}", doc_id=f"d{i}", page_num=1, chunk_type="table", text=t, case_id=c, doc_type=d)
              for i, (c, d, t) in enumerate(rows)]
    return HybridIndex.build(chunks, None, HashEmbedder(), KeywordReranker())


@pytest.mark.parametrize("mode", ["dense", "bm25", "rrf", "rerank"])
def test_filters_are_never_violated(index, mode):
    r = index.search("rate excavation plaster", 5, mode, {"case_id": "PC-1"})
    assert r.hits
    assert {h.chunk.case_id for h in r.hits} == {"PC-1"}


def test_search_trace_and_modes(index):
    r = index.search("INV-2026-0412", 3, "rrf")
    assert r.hits[0].chunk.chunk_id == "c3"
    assert r.hits[0].bm25_rank == 1
    assert r.trace()["hits"][0]["rrf_score"] > 0
    assert index.search("rate excavation", 2, "rerank").hits[0].chunk.doc_type == "supplement"
    with pytest.raises(ValueError, match="Unknown filter"):
        index.search("x", filters={"scenario": "clean"})
    with pytest.raises(ValueError, match="Unknown mode"):
        index.search("x", mode="magic")


def test_relevance_is_positional_and_metrics_are_exact():
    chunks = [Chunk(chunk_id="a", doc_id="D", page_num=1, chunk_type="table", text="", regions=[[0, 0, 1, 0.5]]),
              Chunk(chunk_id="b", doc_id="D", page_num=1, chunk_type="table", text="", regions=[[0, 0.5, 1, 1]])]
    words = {"u": {1: [("x", [0.1, 0.1, 0.2, 0.2]), ("y", [0.1, 0.8, 0.2, 0.9])]}}
    q = [{"doc": "u", "gold": [{"page": 1, "bbox": [0, 0.7, 1, 1]}]}]
    assert relevance(chunks, {"D": "u"}, q, words) == [[{1}]]
    s = score_ranking([0, 1], [{1}])
    assert s == {"recall@5": 1.0, "mrr": 0.5, "ndcg@5": pytest.approx(1 / np.log2(3)), "precision@5": 0.5}
