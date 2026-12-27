"""Data and images for the public project site (`site/`, served by GitHub Pages).

The site has no server. It shows recorded output of this engine and re-runs the rules, the trained model, keyword search
and the hash chain in the browser (`site/engine.js`). `parity()` writes the inputs and results of all 500 cases, against
which `site/engine.test.mjs` proves that the browser version decides exactly like Python.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from proofcell.agents.tools import AuditTools, CaseAudit
from proofcell.anomaly.features import FEATURES
from proofcell.core.config import Settings
from proofcell.core.logger import get_logger
from proofcell.ingestion.forms import AuditDocument

log = get_logger("site")
# One or two cases per situation, scans that end in an abstention included
CASES = ["PC-0001", "PC-0045", "PC-0047", "PC-0024", "PC-0053", "PC-0129", "PC-0064", "PC-0004", "PC-0115", "PC-0002", "PC-0023",
         "PC-0006", "PC-0011", "PC-0017", "PC-0050", "PC-0036", "PC-0167", "PC-0194"]
SCAN_LAB = ["PC-0167", "PC-0194", "PC-0001"]
ROLES = {"work_order": "work_order.pdf", "measurement_book": "measurement.xlsx", "invoice": "invoice.pdf", "supplement": "supplement.pdf"}
WIDTH = 1000


def _num(x) -> str | None:
    return None if x is None else str(x)


def compact(docs: dict[str, AuditDocument]) -> dict:
    """The extracted values that the rules read, as exact decimal text."""
    out = {}
    for role, d in docs.items():
        lines = [{"code": ln.code} | {k: _num(ln.num(k)) for k in ("qty", "rate", "amount") if ln.get(k) is not None}
                 | {k: ln.get(k).text for k in ("description", "unit") if ln.get(k) is not None} for ln in d.lines]
        out[role] = {"header": {k: d.value(k) for k in d.header}, "lines": lines, "tax_pct": _num(d.tax_pct),
                     "totals": {k: str(e.number()) for k, e in d.totals.items()}}
    return out


def baselines(tools: AuditTools, docs: dict) -> dict:
    """ERP history that the model features compare with: market rate, usual invoice size, usual quantities."""
    vendor, erp = docs["invoice"]["header"]["supplier_code"].upper(), tools.erp
    codes = sorted({ln["code"] for d in docs.values() for ln in d["lines"]})
    return {"market": {c: erp.item_median_rate.get(c) for c in codes}, "vendor": erp.vendor_log_total.get(vendor),
            "qty": {c: erp.vendor_item_log_qty.get((vendor, c)) or erp.item_log_qty.get(c) for c in codes}}


def model(s: Settings) -> dict:
    """The trained XGBoost detector as plain arrays: [feature, threshold, left, right, missing goes left, cover, leaf value]."""
    folder = s.paths.models_dir / "anomaly"
    learner = json.loads((folder / "xgboost.json").read_text(encoding="utf-8"))["learner"]
    used = int(learner["attributes"]["best_iteration"]) + 1
    trees = [[[f, t, a, b, m, round(c, 5)] if a >= 0 else [-1, t, 0, 0, 0, round(c, 5)] for f, t, a, b, m, c in zip(
        x["split_indices"], x["split_conditions"], x["left_children"], x["right_children"], x["default_left"], x["sum_hessian"], strict=True)]
        for x in learner["gradient_booster"]["model"]["trees"][:used]]
    meta = json.loads((folder / "detector.json").read_text(encoding="utf-8"))
    return {"features": FEATURES, "threshold": meta["thresholds"]["xgboost"], "trees": trees,
            "limits": s.anomaly.approval_limits_inr, "band": list(s.anomaly.near_threshold_band)}


def _webp(pixels: np.ndarray, path: Path, width: int = WIDTH, quality: int = 72) -> list[int]:
    from PIL import Image

    im = Image.fromarray(pixels)
    im = im.resize((width, round(im.height * width / im.width)), Image.Resampling.LANCZOS)
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path, "WEBP", quality=quality, method=6)
    return [im.width, im.height]


def _page(pdf: Path) -> np.ndarray:
    import pymupdf

    with pymupdf.open(pdf) as doc:
        p = doc[0].get_pixmap(dpi=150, alpha=False)
        return np.frombuffer(p.samples, np.uint8).reshape(p.height, p.width, p.n).copy()


def _sheet(path: Path) -> list[list[str]]:
    import openpyxl

    ws = openpyxl.load_workbook(path, data_only=True).worksheets[0]
    return [["" if c.value is None else str(c.value) for c in row] for row in ws.iter_rows()]


def _result(a: CaseAudit) -> dict:
    roles = {d.doc_id: r for r, d in a.evidence.docs.items()}

    def slim(r: dict) -> dict:
        return r | {"evidence": [{"doc": roles.get(e["doc_id"], "invoice")} | {k: e[k] for k in ("page", "bbox", "cell", "text", "second_reading",
                    "verified") if e.get(k) is not None} for e in r["evidence"]]}

    f = a.finding
    return {"status": f.status, "category": f.category, "classification": a.classification, "claimed": f.claimed_inr, "supported": f.supported_inr,
            "difference": f.difference_inr, "reasons": [slim(r) for r in f.reasons], "unverified": [slim(r) for r in f.unverified],
            "missing": f.missing, "calculations": f.calculations, "earlier_case": f.earlier_case, "earlier_invoices": a.earlier_invoices,
            "anomaly": a.anomaly}


def build(s: Settings, out: Path) -> dict:
    from PIL import Image

    tools, img, data = AuditTools(s), out / "img", out / "data"
    data.mkdir(parents=True, exist_ok=True)
    labels = {r["case_id"]: r for r in map(json.loads, (s.paths.synthetic_dir / "labels.jsonl").read_text(encoding="utf-8").splitlines())}
    cases = []
    for cid in CASES:
        folder, a = tools.case_folder(cid), tools.audit_case(cid)
        docs, pages = compact(a.evidence.docs), {}
        for role, name in ROLES.items():
            if (folder / name).exists() and name.endswith(".pdf"):
                pages[role] = _webp(_page(folder / name), img / f"{cid}-{role}.webp")
        entry = {"id": cid, "scenario": labels[cid]["scenario"], "split": labels[cid]["split"], "docs": docs, "pages": pages,
                 "sheet": _sheet(folder / ROLES["measurement_book"]), "erp": baselines(tools, docs), "digital": _result(a)}
        if scan := tools.scan_path(cid):
            pages["scan"] = _webp(np.asarray(Image.open(scan).convert("RGB")), img / f"{cid}-scan.webp", quality=60)
            entry["scan"] = _result(tools.audit_case(cid, use_scan=True))
        cases.append(entry)
        log.info(f"{cid}: {entry['digital']['classification']}, scan {entry.get('scan', {}).get('classification', '-')}")
    _write(data / "cases.json", cases)
    _write(data / "model.json", model(s))
    _write(data / "wall.json", wall(s))
    _write(data / "answers.json", answers(s))
    _write(data / "passages.json", passages(s))
    _write(data / "results.json", results(s))
    scan_lab(s, tools, img)
    return {"cases": len(cases), "bytes": sum(p.stat().st_size for p in out.rglob("*") if p.is_file())}


def wall(s: Settings) -> list[list]:
    df = pd.read_csv(s.paths.processed_dir / "anomaly_scores.csv")
    return [[r.case_id, r.split, r.scenario, int(r.y), int(r.rule_flag), round(float(r.xgb_prob), 3), round(float(r.claimed_inr))] for r in df.itertuples()]


def answers(s: Settings) -> list[dict]:
    """Every graded EXP-4 question with the replay path. The questions come from TAT-DQA (CC BY 4.0) and the synthetic suite."""
    path = [json.loads(x) for x in (s.paths.data_dir / "interim" / "replay" / "test.jsonl").read_text(encoding="utf-8").splitlines()]
    extra = {r["qid"]: r["replay"] for r in path}
    rows = [json.loads(x) for x in (s.paths.reports_dir / "metrics" / "exp4_rows.jsonl").read_text(encoding="utf-8").splitlines()]
    return [{k: r[k] for k in ("kind", "answerable", "question", "gold")} | {a: [r[a]["answer"], int(r[a]["asserted"]), int(r[a]["correct"])]
             for a in ("single", "math", "replay")} | {"confidence": round(extra[r["qid"]]["confidence"], 3), "causes": extra[r["qid"]]["causes"]}
            for r in rows]


def passages(s: Settings) -> list[dict]:
    chunks = [json.loads(x) for x in (s.paths.vector_dir / "chunks.jsonl").read_text(encoding="utf-8").splitlines()]
    keep = [c for c in chunks if c["case_id"] in CASES]
    return [{"case": c["case_id"], "doc": c["doc_type"], "section": c["section"], "text": c["text"], "cells": c["cells"],
             "boxes": [[round(v, 4) for v in b] for b in c["regions"]]} for c in keep]


def results(s: Settings) -> dict:
    """The numbers shown on the site, copied from the committed experiment reports."""
    def read(name: str) -> dict:
        return json.loads((s.paths.reports_dir / "metrics" / f"{name}.json").read_text(encoding="utf-8"))

    e1, e2, e3, e4, ing, cal = (read(n) for n in ("exp1_ocr", "exp2_retrieval", "anomaly", "exp4_replay", "ingestion", "replay_calibration"))
    test = e3["splits"]["test"]
    return {
        "exp1": {"synthetic": {k: {m: v[m] for m in ("cer", "numeric_recall", "abstain_rate")} for k, v in e1["synthetic_test"].items()},
                 "versus_threshold": e1["comparisons"]["ssl_dae_vs_threshold"]},
        "exp2": {"corpus": e2["corpus"]["summary"], "gain": {k: e2["corpus"]["proposed_minus_baseline"][k] for k in ("recall@5", "mrr")},
                 "questions": e2["questions"], "reports": e2["reports"]},
        "exp3": {"n": test["n"], "methods": test["methods"], "recall": test["recall_by_scenario"],
                 "gain": e3["significance"]["f1_gain_hybrid_minus_rules"]},
        "exp4": {k: e4[k] for k in ("questions", "answerable", "unanswerable", "overall", "replay_vs_single", "math_vs_single", "h3_supported")},
        "calibration": {k: cal[k] for k in ("weights", "bias", "temperature", "high", "low", "highest_confidence", "cv_auroc")},
        "scans": ing["decisions"] | {"field_accuracy": ing["scan_field_accuracy_overall"]}}


def scan_lab(s: Settings, tools: AuditTools, img: Path) -> None:
    """The same straightened scan without enhancement, thresholded, and restored by the SSL-DAE."""
    from PIL import Image

    from proofcell.ingestion.preprocess import deskew, threshold_baseline, to_gray
    from proofcell.ssl.inference import Denoiser

    denoiser = Denoiser(device=s.ingestion.ocr_device)
    for cid in SCAN_LAB:
        straight, _, _ = deskew(to_gray(np.asarray(Image.open(tools.scan_path(cid)).convert("RGB"))), s.ingestion.max_deskew_deg)
        h, w = straight.shape
        cut = (slice(int(h * 0.06), int(h * 0.50)), slice(int(w * 0.07), int(w * 0.95)))
        for name, page in (("raw", straight), ("threshold", threshold_baseline(straight)), ("ssl", denoiser.denoise(straight))):
            _webp(np.asarray(page)[cut], img / f"lab-{cid}-{name}.webp", 1300, 70)


def parity(s: Settings, path: Path) -> int:
    """Inputs, rule results, features and model scores of every case, for the test of the browser engine."""
    from proofcell.anomaly.extract import load_case
    from proofcell.anomaly.rules import RuleAuditor
    from proofcell.anomaly.shap_explainer import shap_values

    tools, out = AuditTools(s), []
    scores = pd.read_csv(s.paths.processed_dir / "anomaly_scores.csv").set_index("case_id")
    phi, _ = shap_values(tools.detector.xgb, scores[FEATURES])
    auditor = RuleAuditor()
    for n, cid in enumerate(scores.index):
        ev = load_case(tools.case_folder(cid), tools.ingestor)
        f, docs = auditor.audit(cid, ev.docs, ev.errors), compact(ev.docs)
        row = scores.loc[cid]
        out.append({"id": cid, "docs": docs, "erp": baselines(tools, docs), "earlier": f.earlier_case, "status": f.status, "category": f.category,
                    "codes": f.codes, "claimed": f.claimed_inr, "supported": f.supported_inr, "difference": f.difference_inr,
                    "features": [None if pd.isna(row[k]) else float(row[k]) for k in FEATURES], "xgb": float(row["xgb_prob"]),
                    "shap": [round(float(v), 5) for v in phi[n]]})
    _write(path, out)
    return len(out)


def _write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")
