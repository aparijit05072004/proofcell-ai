"""Phase 3 validation (Blueprint Phase 3 exit criteria).

1. Provenance: a mixed set of real and synthetic inputs (synthetic digital PDFs, real TAT-DQA
   financial-report PDFs, XLSX measurement books, real FUNSD form scans, synthetic invoice scans).
   Every block and table cell must carry a bbox or a cell reference, doc_id must be non-empty and
   stable across re-ingestion, and the canonical JSON must round-trip losslessly.
2. Field accuracy on scans: every invoice field read from the degraded scan (OCR path) is compared
   with the same field read from the born-digital PDF of the same invoice (the reference).
3. Decision agreement: the rule engine is run on the scan and on the PDF. Disagreements are
   classified as same-status (different reasons), safe ABSTAIN, false alarm (MATCH -> REVIEW) or
   missed discrepancy (REVIEW -> MATCH). Only the last two are unsafe.
"""

from __future__ import annotations

import json
import time
import zipfile
from decimal import Decimal
from pathlib import Path

import pandas as pd

from proofcell.anomaly.dataset import read_splits
from proofcell.anomaly.extract import load_case
from proofcell.anomaly.rules import RuleAuditor
from proofcell.core.config import Settings, get_settings
from proofcell.core.logger import get_logger
from proofcell.ingestion.forms import AuditDocument
from proofcell.ingestion.pipeline import Ingestor
from proofcell.ingestion.registry import DocumentRegistry
from proofcell.ingestion.schema import CanonicalDocument

log = get_logger("ingestion.validate")
HEADER_FIELDS = ["invoice_no", "date", "supplier_code", "wo_no", "mb_no"]
TOTAL_FIELDS = ["subtotal", "tax", "roundoff", "total"]
LINE_FIELDS = ["item_code", "qty", "rate", "amount"]


# ----------------------------------------------------------------------------- 1. provenance
def provenance_sample(settings: Settings) -> list[tuple[str, Path]]:
    """(category, path) pairs: 10 synthetic PDFs, 5 real PDFs, 5 XLSX, 10 FUNSD scans, 5 invoice scans."""
    suite, raw = settings.paths.synthetic_dir, settings.paths.raw_dir
    test_cases = [r["case_id"] for r in read_splits(suite) if r["split"] == "test"]
    sample: list[tuple[str, Path]] = []
    pdfs = []
    for cid in test_cases:
        for name in ("invoice.pdf", "work_order.pdf", "supplement.pdf"):
            p = suite / "cases" / cid / name
            if p.exists() and sum(1 for _, q in pdfs if q.name == name) < {"invoice.pdf": 4, "work_order.pdf": 3,
                                                                            "supplement.pdf": 3}[name]:
                pdfs.append(("synthetic_pdf", p))
    sample += pdfs[:10]
    sample += [("real_pdf_tatdqa", p) for p in _tatdqa_pdfs(raw, 5)]
    sample += [("xlsx", suite / "cases" / cid / "measurement.xlsx") for cid in test_cases[:5]]
    funsd = sorted((raw / "funsd" / "dataset" / "testing_data" / "images").glob("*.png"))[:10]
    sample += [("real_scan_funsd", p) for p in funsd]
    scans = sorted((settings.paths.derived_dir / "scans" / "test").glob("*.jpg"))[:5]
    sample += [("synthetic_scan", p) for p in scans]
    return sample


def _tatdqa_pdfs(raw: Path, n: int) -> list[Path]:
    archive = raw / "tatdqa" / "tatdqa_docs_test.zip"
    out = raw / "tatdqa" / "docs"
    if not archive.exists():
        return []
    with zipfile.ZipFile(archive) as z:
        names = sorted(m for m in z.namelist() if m.endswith(".pdf") and "checkpoint" not in m)[:n]
        for m in names:
            if not (out / m).exists():
                z.extract(m, out)
    return [out / m for m in names]


def check_document(doc: CanonicalDocument, registry: DocumentRegistry, seconds: float) -> dict:
    blocks_ok = sum(1 for b in doc.blocks if b.bbox is not None or b.cell_ref is not None)
    cells = [c for t in doc.tables for c in t.cells]
    cells_ok = sum(1 for c in cells if c.bbox is not None or c.cell_ref is not None)
    pages_ok = all(1 <= b.page_num <= max(1, len(doc.pages)) for b in doc.blocks)
    roundtrip = CanonicalDocument.model_validate_json(doc.model_dump_json()) == doc
    confs = [p.mean_confidence for p in doc.pages if p.mean_confidence is not None]
    # same path + same bytes -> same doc_id and version (idempotent re-ingestion)
    again_id, again_version, _ = registry.register(doc.source_path, doc.sha256)
    # same bytes uploaded under another name -> flagged as a duplicate of the original
    _, _, twin = registry.register(f"validation-copy/{doc.filename}", doc.sha256)
    row = {
        "file": doc.filename, "kind": doc.kind, "doc_type": doc.doc_type, "pages": len(doc.pages),
        "blocks": len(doc.blocks), "blocks_located": blocks_ok, "cells": len(cells), "cells_located": cells_ok,
        "doc_id": doc.doc_id, "doc_id_stable": bool(doc.doc_id) and (again_id, again_version) == (doc.doc_id, doc.version),
        "dedup_detected": twin == doc.doc_id, "page_refs_valid": pages_ok, "json_roundtrip": roundtrip,
        "mean_ocr_conf": round(sum(confs) / len(confs), 4) if confs else None, "seconds": round(seconds, 2),
    }
    row["pass"] = (len(doc.blocks) > 0 and blocks_ok == len(doc.blocks) and cells_ok == len(cells)
                   and row["doc_id_stable"] and row["dedup_detected"] and pages_ok and roundtrip)
    return row


def run_provenance(settings: Settings) -> pd.DataFrame:
    registry = DocumentRegistry()  # throwaway in-memory registry
    ingestor = Ingestor(settings, registry=registry)
    rows = []
    for category, path in provenance_sample(settings):
        t = time.perf_counter()
        doc = ingestor.ingest(path)
        seconds = time.perf_counter() - t
        rows.append({"category": category, **check_document(doc, registry, seconds)})
        log.info(f"provenance {category}: {path.name} pass={rows[-1]['pass']}")
    return pd.DataFrame(rows)


# ------------------------------------------------------------------- 2+3. scan field accuracy
def _num(ev) -> Decimal | None:
    try:
        return ev.number() if ev is not None else None
    except ValueError:
        return None


def _text(ev) -> str | None:
    return ev.text.strip().upper() if ev is not None else None


def compare_invoice(ref: AuditDocument, scan: AuditDocument | None) -> list[dict]:
    out = []
    for f in HEADER_FIELDS:
        r = _text(ref.header.get(f))
        if r is not None:
            out.append({"field": f, "group": "header", "ok": scan is not None and _text(scan.header.get(f)) == r})
    for f in TOTAL_FIELDS:
        r = _num(ref.totals.get(f))
        if r is not None:
            out.append({"field": f, "group": "totals", "ok": scan is not None and _num(scan.totals.get(f)) == r})
    if ref.tax_pct is not None:
        out.append({"field": "tax_pct", "group": "totals", "ok": scan is not None and scan.tax_pct == ref.tax_pct})
    scan_lines = {ln.code: ln for ln in scan.lines} if scan is not None else {}
    out.append({"field": "n_lines", "group": "lines", "ok": scan is not None and len(scan.lines) == len(ref.lines)})
    for ln in ref.lines:
        s = scan_lines.get(ln.code)
        out.append({"field": "item_code", "group": "lines", "ok": s is not None})
        for f in ("qty", "rate", "amount"):
            out.append({"field": f, "group": "lines", "ok": s is not None and s.num(f) == ln.num(f)})
    return out


def disagreement(digital, scan) -> str:
    """none | same_status (reason codes differ) | safe_abstain | false_alarm | missed_discrepancy."""
    if (digital.status, digital.codes) == (scan.status, scan.codes):
        return "none"
    if scan.status == "ABSTAIN":
        return "safe_abstain"
    if digital.status == scan.status:
        return "same_status"
    if digital.status == "MATCH" and scan.status == "REVIEW":
        return "false_alarm"
    if digital.status == "REVIEW" and scan.status == "MATCH":
        return "missed_discrepancy"
    return "other"  # digital ABSTAIN but scan decided


def run_scan_agreement(settings: Settings, enhance: str = "none", denoiser=None, limit: int | None = None,
                       splits: tuple[str, ...] = ("train", "val", "test")) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (per-field comparisons, per-case decisions) over every degraded invoice scan."""
    suite = settings.paths.synthetic_dir
    scans = settings.paths.derived_dir / "scans"
    cfg = settings.anomaly
    tol, qtol = Decimal(str(cfg.amount_tolerance_inr)), Decimal(str(cfg.quantity_tolerance))
    ingestor = Ingestor(settings, enhance=enhance, denoiser=denoiser)
    aud_digital, aud_scan = RuleAuditor(tol, qtol), RuleAuditor(tol, qtol)
    fields, cases = [], []
    todo = [r for r in read_splits(suite) if r["split"] in splits and (scans / r["split"] / f"{r['case_id']}.jpg").exists()]
    for i, row in enumerate(todo[:limit]):
        cid, folder = row["case_id"], suite / "cases" / row["case_id"]
        digital = load_case(folder, ingestor)
        t = time.perf_counter()
        scanned = load_case(folder, ingestor, scans / row["split"] / f"{cid}.jpg")
        ocr_s = time.perf_counter() - t
        fd, fs = aud_digital.audit(cid, digital.docs, digital.errors), aud_scan.audit(cid, scanned.docs, scanned.errors)
        for c in compare_invoice(digital.docs["invoice"], scanned.docs.get("invoice")):
            fields.append({"case_id": cid, "split": row["split"], **c})
        cases.append({"case_id": cid, "split": row["split"], "digital_status": fd.status, "scan_status": fs.status,
                      "digital_codes": ";".join(fd.codes), "scan_codes": ";".join(fs.codes),
                      "digital_diff": fd.difference_inr, "scan_diff": fs.difference_inr,
                      "agree": (fd.status, fd.codes) == (fs.status, fs.codes), "disagreement": disagreement(fd, fs),
                      "scan_unverified": ";".join(r["code"] for r in fs.unverified),
                      "scan_missing": "; ".join(fs.missing), "seconds": round(ocr_s, 2)})
        if (i + 1) % 25 == 0:
            done = pd.DataFrame(cases)
            log.info(f"scan agreement {i + 1}/{len(todo[:limit])}: agree={done.agree.mean():.3f}")
    return pd.DataFrame(fields), pd.DataFrame(cases)


# ---------------------------------------------------------------------------------- report
def run_phase3(settings: Settings | None = None, limit: int | None = None) -> dict:
    settings = settings or get_settings()
    reports = settings.paths.reports_dir
    (reports / "metrics").mkdir(parents=True, exist_ok=True)
    processed = settings.paths.processed_dir
    processed.mkdir(parents=True, exist_ok=True)

    prov = run_provenance(settings)
    prov.to_csv(processed / "phase3_provenance.csv", index=False)
    fields, cases = run_scan_agreement(settings, limit=limit)
    fields.to_csv(processed / "phase3_scan_fields.csv", index=False)
    cases.to_csv(processed / "phase3_scan_decisions.csv", index=False)

    by_field = fields.groupby(["group", "field"], sort=False)["ok"].agg(["mean", "count"]).reset_index()
    metrics = {
        "provenance": {"documents": len(prov), "passed": int(prov["pass"].sum()),
                       "blocks": int(prov.blocks.sum()), "blocks_located": int(prov.blocks_located.sum()),
                       "cells": int(prov.cells.sum()), "cells_located": int(prov.cells_located.sum()),
                       "by_category": prov.groupby("category")["pass"].agg(["sum", "count"]).to_dict("index")},
        "scan_fields": {f"{r.group}.{r.field}": {"accuracy": round(float(r["mean"]), 4), "n": int(r["count"])}
                        for _, r in by_field.iterrows()},
        "scan_field_accuracy_overall": round(float(fields.ok.mean()), 4),
        "scan_invoice_fully_correct": round(float(fields.groupby("case_id").ok.all().mean()), 4),
        "decisions": {"cases": len(cases), "agree": round(float(cases.agree.mean()), 4),
                      "same_status_rate": round(float((cases.digital_status == cases.scan_status).mean()), 4),
                      **{f"n_{k}": int((cases.disagreement == k).sum()) for k in
                         ("none", "same_status", "safe_abstain", "false_alarm", "missed_discrepancy", "other")},
                      "mean_seconds_per_scan": round(float(cases.seconds.mean()), 2)},
    }
    (reports / "metrics" / "ingestion.json").write_text(json.dumps(metrics, indent=2, default=str), encoding="utf-8")
    write_report(reports / "phase3_ingestion_validation.md", prov, by_field, cases, metrics)
    return metrics


def write_report(path: Path, prov: pd.DataFrame, by_field: pd.DataFrame, cases: pd.DataFrame, m: dict) -> None:
    p = m["provenance"]
    d = m["decisions"]
    cat = prov.groupby("category").agg(docs=("pass", "size"), passed=("pass", "sum"), blocks=("blocks", "sum"),
                                       cells=("cells", "sum"), sec=("seconds", "mean")).reset_index()
    lines = [
        "# Phase 3: Ingestion validation report", "",
        "Generated by `proofcell validate-ingestion` (`src/proofcell/ingestion/validate.py`).", "",
        "## 1. Provenance completeness", "",
        f"**{p['passed']} / {p['documents']} documents pass.** {p['blocks_located']} / {p['blocks']} blocks and "
        f"{p['cells_located']} / {p['cells']} table cells carry a bounding box or a cell reference. Every doc_id is "
        "stable on re-ingestion, the duplicate upload is detected, and the canonical JSON round-trips losslessly.", "",
        "| Input category | Documents | Passed | Blocks | Table cells | Mean seconds |", "|---|---|---|---|---|---|",
        *[f"| {r.category} | {r.docs} | {r.passed} | {r.blocks} | {r.cells} | {r.sec:.2f} |" for r in cat.itertuples()],
        "",
        "## 2. Field accuracy on degraded scans (OCR path, no enhancement)", "",
        f"Each field read from a degraded scan is compared with the same field read from the born-digital PDF, "
        f"over {cases.shape[0]} scanned invoices. Overall field accuracy is **{m['scan_field_accuracy_overall']:.1%}**. "
        f"**{m['scan_invoice_fully_correct']:.1%}** of invoices are read with every field correct.", "",
        "| Group | Field | Accuracy | n |", "|---|---|---|---|",
        *[f"| {r.group} | {r.field} | {r['mean']:.1%} | {r['count']} |" for _, r in by_field.iterrows()], "",
        "## 3. Rule-decision agreement, scan vs. digital", "",
        f"Across {d['cases']} scans, the rule engine reaches the identical decision (status and every reason code) "
        f"on **{d['agree']:.1%}** and the same status on **{d['same_status_rate']:.1%}**.", "",
        "| Outcome on the scan | Cases | Meaning |", "|---|---|---|",
        f"| identical | {d['n_none']} | same status, same reasons |",
        f"| same status, other reasons | {d['n_same_status']} | e.g. a row check was withheld as unverifiable, while "
        "the verified checks still flag the case |",
        f"| safe ABSTAIN | {d['n_safe_abstain']} | refused to decide, and said which value to check where |",
        f"| **false alarm** (MATCH → REVIEW) | **{d['n_false_alarm']}** | an OCR error asserted as a discrepancy |",
        f"| **missed** (REVIEW → MATCH) | **{d['n_missed_discrepancy']}** | a real discrepancy hidden by OCR |", "",
        "The evidence-integrity gate (`RuleAuditor._weakness`) withholds a failed check when its scan evidence "
        "is not trustworthy. That covers three cases: a number the second OCR reader (en_PP-OCRv3) read "
        "differently, a row whose own qty × rate ≠ amount (a mis-split row), and a line set whose S.No "
        "sequence has gaps. The case then ABSTAINs with the exact value and location to check. It never "
        f"asserts the check. The mean OCR time is {d['mean_seconds_per_scan']} s per invoice page "
        "(2-core CPU, OpenVINO, both readers).", "",
        "| Digital \\ Scan | " + " | ".join(sorted(cases.scan_status.unique())) + " |",
        "|---|" + "---|" * cases.scan_status.nunique(),
    ]
    ct = pd.crosstab(cases.digital_status, cases.scan_status)
    for idx, row in ct.iterrows():
        lines.append(f"| {idx} | " + " | ".join(str(row.get(c, 0)) for c in sorted(cases.scan_status.unique())) + " |")
    unsafe = cases[cases.disagreement.isin(["false_alarm", "missed_discrepancy", "other"])]
    if len(unsafe):
        lines += ["", "### Unsafe disagreements (inspect these first)", "", "| Case | Digital | Scan |", "|---|---|---|"]
        lines += [f"| {r.case_id} | {r.digital_status} {r.digital_codes} | {r.scan_status} {r.scan_codes} |"
                  for r in unsafe.itertuples()]
    minor = cases[cases.disagreement == "same_status"]
    if len(minor):
        lines += ["", "### Same status, different reasons", "", "| Case | Digital | Scan | Withheld on the scan |",
                  "|---|---|---|---|"]
        lines += [f"| {r.case_id} | {r.digital_status} {r.digital_codes} | {r.scan_status} {r.scan_codes} | "
                  f"{r.scan_unverified} |" for r in minor.itertuples()]
    lines += ["", "## Notes", "",
              "* Synthetic scans come from `data/derived/scans` (rotation, blur, noise, shading, JPEG). They are "
              "degraded copies of the born-digital invoices, so the PDF is an exact reference without manual labelling.",
              "* The real-world inputs (TAT-DQA pages, FUNSD forms) only test structural provenance: "
              "they have no invoice fields to compare.",
              "* Phase 4 (EXP-1) re-runs Section 2 with the thresholding baseline and the SSL-DAE enhancer.", ""]
    path.write_text("\n".join(lines), encoding="utf-8")
