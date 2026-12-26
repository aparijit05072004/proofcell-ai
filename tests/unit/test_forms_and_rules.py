"""Phase 3/5: OCR row parsing, dual-reader verification, completeness, and the integrity gate."""

from decimal import Decimal

from proofcell.anomaly.rules import RuleAuditor
from proofcell.ingestion.forms import AuditDocument, Evidence, LineItem, parse
from proofcell.ingestion.schema import BoundingBox, CanonicalDocument, Table, TableCell

BOX = BoundingBox(x0=0.1, y0=0.1, x1=0.2, y1=0.12)


def _ocr_doc(rows: list[list[tuple[str, str | None]]]) -> CanonicalDocument:
    cells = [TableCell(row=r, col=c, text=t, alt_text=alt, bbox=BOX, confidence=0.95, layout_x0=c / 10,
                       layout_x1=c / 10 + 0.05) for r, row in enumerate(rows) for c, (t, alt) in enumerate(row)]
    table = Table(table_id="t", doc_id="d", page_num=1, cells=cells, source="ocr")
    return CanonicalDocument(doc_id="d", sha256="0" * 64, filename="scan.jpg", source_path="scan.jpg",
                             mime="image/jpeg", kind="image", doc_type="invoice", tables=[table])


INVOICE_ROWS = [
    [("Invoice no.", None), ("INV-2026-0001", None)],
    [("Supplier code", None), ("SUP-001", None)],
    [("S", None), ("Cod3", None), ("garbled header", None), ("=Umit", None)],  # unreadable white-on-colour header
    [("1", "1"), ("EXC", None), ("Excavation", None), ("m3", None), ("1,250.00", "1,250.00"), ("800:00", "800.00"),
     ("10,00.000.00", "10,00,000.00")],
    [("Sub-total", None), ("10,00,000.00", "10,00,000.00")],
    [("GST", None), ("@", None), ("12%", "12%"), ("1,20,000.00", "1,20,000.00")],
    [("Total payable (INR)", None), ("11,20,000.00", "11,20,000.00")],
]


def test_structural_parser_reads_rows_without_a_clean_header():
    doc = parse(_ocr_doc(INVOICE_ROWS))
    assert doc.header["invoice_no"].text == "INV-2026-0001"
    assert len(doc.lines) == 1 and doc.lines[0].code == "EXC"
    assert doc.lines[0].num("rate") == Decimal("800.00")
    assert doc.lines[0].num("amount") == Decimal("1000000.00")
    assert doc.totals["tax"].number() == Decimal("120000.00") and doc.tax_pct == Decimal("12")
    assert doc.lines_complete


def test_value_shape_recovers_a_lost_label():
    rows = [[("Sunnlier coda", None), ("SUP-044", None)], [("Maaet", None), ("MB-2026-0001", None)]]
    doc = parse(_ocr_doc(rows))
    assert doc.header["supplier_code"].text == "SUP-044"
    assert doc.header["mb_no"].text == "MB-2026-0001"


def test_split_id_boxes_are_joined():
    doc = parse(_ocr_doc([[("Work order ref.", None), ("WO-", None), ("2026-0347", None)]]))
    assert doc.header["wo_no"].text == "WO-2026-0347"


def test_completeness_detects_a_missing_serial_number():
    rows = [r for r in INVOICE_ROWS]
    rows.insert(4, [("3", "3"), ("PCC", None), ("Concrete", None), ("m3", None), ("10.00", "10.00"),
                    ("5,000.00", "5,000.00"), ("50,000.00", "50,000.00")])  # S.No 1, 3 -> line 2 dropped
    doc = parse(_ocr_doc(rows))
    assert len(doc.lines) == 2 and not doc.lines_complete


def test_verified_requires_agreement_of_both_readers():
    agree = Evidence("1,250.00", "d", 1, source="ocr", kind="money", alt_text="1.250.00")
    differ = Evidence("1,250.00", "d", 1, source="ocr", kind="money", alt_text="1,280.00")
    single = Evidence("1,250.00", "d", 1, source="ocr", kind="money")
    native = Evidence("1,250.00", "d", 1)
    assert agree.verified and not differ.verified and not single.verified and native.verified


def _native(doc_type: str, header: dict, lines: list[dict], totals: dict | None = None, tax=None) -> AuditDocument:
    d = AuditDocument(doc_type, doc_type, doc_type, doc_type, "pdf_digital")
    d.header = {k: Evidence(v, doc_type, 1) for k, v in header.items()}
    d.lines = [LineItem({k: Evidence(v, doc_type, 1) for k, v in ln.items()}) for ln in lines]
    d.totals = {k: Evidence(v, doc_type, 1, kind="money") for k, v in (totals or {}).items()}
    d.tax_pct = tax
    return d


def _case(invoice_lines, inv_totals, source="native", alt=True):
    ids = {"wo_no": "WO-1", "supplier_code": "SUP-1"}
    wo = _native("work_order", {**ids, "revision_ref": "None"}, [{"item_code": "EXC", "rate": "800.00"}], tax=Decimal(0))
    mb = _native("measurement_book", ids, [{"item_code": "EXC", "qty": "1250.00"}])
    inv = _native("invoice", {**ids, "invoice_no": "INV-1"}, [], tax=Decimal(0))
    for ln in invoice_lines:
        inv.lines.append(LineItem({k: Evidence(v, "inv", 1, [0.1, 0.1, 0.2, 0.2], None, source, 0.9,
                                               "money" if k in ("rate", "amount") else "quantity" if k == "qty" else "text",
                                               (v if alt else None) if source == "ocr" else None)
                                   for k, v in ln.items()}))
    inv.totals = {k: Evidence(v, "inv", 1, [0.1, 0.3, 0.2, 0.32], None, source, 0.9, "money",
                              (v if alt else None) if source == "ocr" else None) for k, v in inv_totals.items()}
    return {"work_order": wo, "measurement_book": mb, "invoice": inv}


def test_rules_confirm_a_real_discrepancy_on_digital_evidence():
    docs = _case([{"item_code": "EXC", "qty": "1500.00", "rate": "800.00", "amount": "1200000.00"}],
                 {"subtotal": "1200000.00", "total": "1200000.00"})
    f = RuleAuditor().audit("C1", docs)
    assert f.status == "REVIEW" and f.category == "CONFIRMED_CALCULATION_DISCREPANCY"
    assert set(f.codes) == {"quantity_mismatch", "amount_differs_from_supported"} and f.difference_inr == "200000.00"
    assert f.calculations  # every computation is traced


def test_gate_withholds_discrepancies_built_on_unconfirmed_ocr():
    docs = _case([{"item_code": "EXC", "qty": "1500.00", "rate": "800.00", "amount": "1200000.00"}],
                 {"subtotal": "1200000.00", "total": "1200000.00"}, source="ocr", alt=False)
    f = RuleAuditor().audit("C2", docs)
    assert f.status == "ABSTAIN" and f.category == "UNVERIFIED_OCR_READING"
    assert f.unverified and any("second reader" in m for m in f.missing)
    assert f.claimed_inr is None  # a misread total is never displayed as 'claimed'


def test_gate_keeps_verified_ocr_discrepancies():
    docs = _case([{"item_code": "EXC", "qty": "1500.00", "rate": "800.00", "amount": "1200000.00"}],
                 {"subtotal": "1200000.00", "total": "1200000.00"}, source="ocr", alt=True)
    f = RuleAuditor().audit("C3", docs)
    assert f.status == "REVIEW" and "quantity_mismatch" in f.codes


def test_remembered_invoice_turns_a_reused_number_into_a_duplicate():
    docs = _case([{"item_code": "EXC", "qty": "1250.00", "rate": "800.00", "amount": "1000000.00"}],
                 {"subtotal": "1000000.00", "total": "1000000.00"})
    assert "duplicate_invoice_id" not in RuleAuditor().audit("C9", docs).codes  # empty memory: nothing to compare
    a = RuleAuditor()
    a.remember("C1", "sup-1", " inv-1 ", None)  # same identity, written differently, seen in an earlier case
    f = a.audit("C9", docs)
    assert f.status == "REVIEW" and "duplicate_invoice_id" in f.codes and f.earlier_case == "C1"
    b = RuleAuditor()
    b.remember("C9", "SUP-1", "INV-1", None)  # replaying the case itself must not flag it
    assert "duplicate_invoice_id" not in b.audit("C9", docs).codes


def test_gate_treats_inconsistent_ocr_row_as_misparse():
    # qty x rate != amount on the scan itself -> the row parse is suspect, nothing on it is asserted
    docs = _case([{"item_code": "EXC", "qty": "64.00", "rate": "1.52", "amount": "1000000.00"}],
                 {"subtotal": "1000000.00", "total": "1000000.00"}, source="ocr", alt=True)
    f = RuleAuditor().audit("C4", docs)
    assert f.status == "ABSTAIN"
    assert {r["code"] for r in f.unverified} == {"quantity_mismatch", "rate_mismatch", "line_arithmetic"}
