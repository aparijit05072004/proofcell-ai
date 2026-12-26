"""Run every case through ingestion -> rules -> features. Labels are joined only afterwards."""

from __future__ import annotations

import csv
import json
from decimal import Decimal
from pathlib import Path

import pandas as pd

from proofcell.anomaly.extract import load_case
from proofcell.anomaly.features import ErpStats, case_features
from proofcell.anomaly.rules import RuleAuditor
from proofcell.core.config import Settings
from proofcell.core.logger import get_logger
from proofcell.ingestion.forms import parse
from proofcell.ingestion.pipeline import Ingestor, sha256_file
from proofcell.ingestion.schema import PIPELINE_VERSION

log = get_logger("anomaly.dataset")
LEDGER_FILE = "invoice_ledger.json"


def read_splits(suite: Path) -> list[dict]:
    with (suite / "splits.csv").open(encoding="utf-8") as f:
        return sorted(csv.DictReader(f), key=lambda r: r["case_id"])


def replay_invoice_history(auditor: RuleAuditor, ingestor: Ingestor, suite: Path, before: str,
                           ledger_path: Path | None = None) -> int:
    """Give `auditor` the duplicate memory it would have when auditing `before` in the full run.

    The full run (`build_case_table`) audits every case in case-ID order with one auditor, so a reused
    invoice number is caught on its second use. A single-case audit starts with an empty memory and would
    pass that duplicate as a MATCH. This replays the invoices of all earlier cases into the auditor.

    Each invoice's (supplier, invoice number) is cached in `ledger_path`, keyed by the file's SHA-256 and
    the ingestion pipeline version, so only new or changed invoices are parsed (~60 ms each). Returns the
    number of earlier invoices replayed.
    """
    ledger: dict[str, dict] = {}
    if ledger_path is not None and ledger_path.exists():
        data = json.loads(ledger_path.read_text(encoding="utf-8"))
        if data.get("pipeline_version") == PIPELINE_VERSION:
            ledger = data.get("invoices", {})
    changed, replayed = False, 0
    for row in read_splits(suite):  # sorted by case_id: the order of the full run
        case_id = row["case_id"]
        if case_id >= before:
            break
        pdf = suite / "cases" / case_id / "invoice.pdf"
        if not pdf.exists():
            continue
        digest = sha256_file(pdf)
        entry = ledger.get(digest)
        if entry is None:
            inv = parse(ingestor.ingest(pdf))
            entry = {"supplier_code": inv.value("supplier_code"), "invoice_no": inv.value("invoice_no")}
            ledger[digest], changed = entry, True
        auditor.remember(case_id, entry["supplier_code"], entry["invoice_no"], digest)
        replayed += 1
    if changed and ledger_path is not None:
        ledger_path.parent.mkdir(parents=True, exist_ok=True)
        ledger_path.write_text(json.dumps({"pipeline_version": PIPELINE_VERSION, "invoices": ledger}, indent=1),
                               encoding="utf-8")
    return replayed


def read_labels(suite: Path) -> pd.DataFrame:
    return pd.read_json(suite / "labels.jsonl", lines=True, dtype={"case_id": str})


def build_case_table(settings: Settings, mode: str = "digital", enhance: str = "none", denoiser=None,
                     findings_dir: Path | None = None, case_ids: set[str] | None = None) -> pd.DataFrame:
    """mode='digital' uses the native PDFs; mode='scan' swaps in the degraded invoice scan (OCR path)."""
    suite = settings.paths.synthetic_dir
    scans = settings.paths.derived_dir / "scans"
    erp = ErpStats.from_csv(suite / "erp_history.csv")
    cfg = settings.anomaly
    ingestor = Ingestor(settings, enhance=enhance, denoiser=denoiser)
    auditor = RuleAuditor(Decimal(str(cfg.amount_tolerance_inr)), Decimal(str(cfg.quantity_tolerance)))
    rows = []
    for i, row in enumerate(read_splits(suite)):
        cid = row["case_id"]
        override = None
        if mode == "scan":
            override = scans / row["split"] / f"{cid}.jpg"
            if not override.exists():
                continue
        if case_ids is not None and cid not in case_ids:
            continue
        ev = load_case(suite / "cases" / cid, ingestor, override)
        finding = auditor.audit(cid, ev.docs, ev.errors)
        feats = case_features(ev, finding, erp, cfg.approval_limits_inr, tuple(cfg.near_threshold_band))
        rows.append({"case_id": cid, "vendor": row["vendor"], "split": row["split"], "rule_status": finding.status,
                     "rule_category": finding.category, "rule_codes": ";".join(finding.codes),
                     "rule_flag": int(finding.status != "MATCH"), "supported_inr": finding.supported_inr,
                     "claimed_inr": finding.claimed_inr, "difference_inr_pred": finding.difference_inr, **feats})
        if findings_dir is not None:
            findings_dir.mkdir(parents=True, exist_ok=True)
            (findings_dir / f"{cid}.json").write_text(json.dumps(finding.to_dict(), indent=1), encoding="utf-8")
        if (i + 1) % 100 == 0:
            log.info(f"{mode}: processed {i + 1} cases")
    return pd.DataFrame(rows)


def with_labels(table: pd.DataFrame, suite: Path) -> pd.DataFrame:
    labels = read_labels(suite)[["case_id", "scenario", "flag", "category", "detectable_by", "expected_inr",
                                 "difference_inr"]]
    out = table.merge(labels, on="case_id", how="left", validate="one_to_one")
    out["y"] = out["flag"].astype(int)
    return out
