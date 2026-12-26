"""End-to-end: tiny synthetic suite -> ingestion -> rules (digital), and OCR on a degraded scan."""

from decimal import Decimal
from random import Random

import cv2
import pytest

from proofcell.anomaly.extract import load_case
from proofcell.anomaly.rules import RuleAuditor

pytestmark = pytest.mark.integration


def test_digital_three_way_match_on_anchor_cases(tiny_suite, ingestor):
    auditor = RuleAuditor(Decimal("1"), Decimal("0.01"))
    results = {}
    for cid in ("PC-0001", "PC-0002", "PC-0003"):
        ev = load_case(tiny_suite / "cases" / cid, ingestor)
        results[cid] = auditor.audit(cid, ev.docs, ev.errors)
    a = results["PC-0001"]
    assert a.status == "REVIEW" and a.category == "CONFIRMED_CALCULATION_DISCREPANCY"
    assert "quantity_mismatch" in a.codes and a.difference_inr == "200000.00"
    for r in a.reasons:  # every reason cites located evidence
        assert all(("bbox" in e) or e.get("cell") for e in r["evidence"])
    assert results["PC-0002"].status == "MATCH"  # rate revision correctly applied via the supplement
    assert "duplicate_invoice_id" in results["PC-0003"].codes


def test_single_case_audit_replays_earlier_invoices(tiny_suite, ingestor, tmp_path):
    import json

    from proofcell.anomaly.dataset import replay_invoice_history

    ledger = tmp_path / "invoice_ledger.json"

    def audit_pc0003(replay: bool):
        auditor = RuleAuditor(Decimal("1"), Decimal("0.01"))
        n = replay_invoice_history(auditor, ingestor, tiny_suite, "PC-0003", ledger) if replay else 0
        ev = load_case(tiny_suite / "cases" / "PC-0003", ingestor)
        return n, auditor.audit("PC-0003", ev.docs, ev.errors)

    n, f = audit_pc0003(replay=True)
    assert n == 2 and "duplicate_invoice_id" in f.codes and f.earlier_case == "PC-0001"
    assert "duplicate_invoice_id" not in audit_pc0003(replay=False)[1].codes  # what an empty memory misses
    assert len(json.loads(ledger.read_text(encoding="utf-8"))["invoices"]) == 2

    class MustNotParse:  # a second replay is served from the ledger (keyed by file SHA-256)
        def ingest(self, path):
            raise AssertionError(f"ledger miss for {path}")

    assert replay_invoice_history(RuleAuditor(), MustNotParse(), tiny_suite, "PC-0003", ledger) == 2


def test_xlsx_cells_keep_cell_references(tiny_suite, ingestor):
    doc = ingestor.ingest(tiny_suite / "cases" / "PC-0001" / "measurement.xlsx")
    assert doc.kind == "xlsx" and doc.blocks
    assert all(b.cell_ref is not None for b in doc.blocks)


def test_ocr_reads_a_degraded_invoice(tiny_suite, ingestor, ocr_available):
    if not ocr_available:
        pytest.skip("OCR models not downloaded (proofcell models download-ocr)")
    from proofcell.data.scans import degrade, render_gray
    from proofcell.ingestion.forms import parse

    gray = render_gray(tiny_suite / "cases" / "PC-0001" / "invoice.pdf", 200)
    scan, _, _ = degrade(gray, Random(3))
    path = tiny_suite.parent / "PC-0001-scan.jpg"
    cv2.imwrite(str(path), scan, [cv2.IMWRITE_JPEG_QUALITY, 75])
    doc = parse(ingestor.ingest(path))
    assert doc.header["invoice_no"].text.replace(" ", "") == "INV-2026-0001"
    assert doc.lines and doc.lines[0].code == "EXC"
    assert doc.totals["total"].number() == Decimal("1500000.00") or doc.totals["total"].alt_text is not None
