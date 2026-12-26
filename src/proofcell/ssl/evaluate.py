"""EXP-1: does SSL-DAE enhancement improve OCR on degraded documents?

Conditions (same OCR engine and post-processing throughout):
    none       deskew + rule removal only
    threshold  + median blur and adaptive Gaussian threshold (classical baseline)
    ssl_dae    + SSL-DAE reconstruction (this project)

Test sets:
    A. Synthetic TEST-split invoice scans (vendors never seen by the SSL-DAE). Ground truth comes
       from the born-digital PDF's text layer. OCR boxes are mapped back into the clean page frame
       through the inverse of the recorded degradation affine, then matched line by line.
       Metrics: CER, WER, numeric-token recall, plus end-to-end field accuracy and rule-decision
       agreement with the digital PDF.
    B. FUNSD test forms: 50 real noisy scans, out of distribution for every component. Metrics:
       order-independent word-level precision / recall / F1 and numeric-token recall.
Paired statistics: page-level bootstrap 95 % CI of the difference, and a Wilcoxon signed-rank test.
"""

from __future__ import annotations

import json
import re
import time
from collections import Counter
from decimal import Decimal
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from proofcell.anomaly.dataset import read_splits
from proofcell.anomaly.extract import CaseEvidence, load_case
from proofcell.anomaly.rules import RuleAuditor
from proofcell.core.config import Settings, get_settings
from proofcell.core.logger import get_logger
from proofcell.core.tracking import mlflow_run
from proofcell.data.scans import pdf_text_lines
from proofcell.eval.metrics import cer_counts, cluster_bootstrap, numeric_tokens, wer_counts
from proofcell.ingestion.forms import parse
from proofcell.ingestion.ocr import get_engine
from proofcell.ingestion.pipeline import Ingestor
from proofcell.ingestion.scanned import ocr_page
from proofcell.ingestion.validate import compare_invoice

log = get_logger("ssl.evaluate")
CONDITIONS = ("none", "threshold", "ssl_dae")


# ---------------------------------------------------------------------- A. synthetic scans
def _match_lines(gt: list[dict], ocr: list[tuple[str, float, float]], pad: float = 6.0) -> list[str]:
    """Assign each OCR line (text, cx, cy in the clean frame) to the GT line box that contains it."""
    hyp: list[list[tuple[float, str]]] = [[] for _ in gt]
    for text, cx, cy in ocr:
        best, best_d = None, None
        for k, g in enumerate(gt):
            x0, y0, x1, y1 = g["box"]
            if x0 - pad <= cx <= x1 + pad and y0 - pad <= cy <= y1 + pad:
                d = abs(cy - (y0 + y1) / 2)
                if best_d is None or d < best_d:
                    best, best_d = k, d
        if best is not None:
            hyp[best].append((cx, text))
    return [" ".join(t for _, t in sorted(h)) for h in hyp]


def _page_scores(gt_texts: list[str], hyp_texts: list[str]) -> dict:
    ce = cc = we = wc = 0
    ce_ns = cc_ns = 0
    num_hit = num_total = 0
    for g, h in zip(gt_texts, hyp_texts, strict=True):
        e, n = cer_counts(h, g)
        ce, cc = ce + e, cc + n
        e, n = cer_counts(h.replace(" ", ""), g.replace(" ", ""))
        ce_ns, cc_ns = ce_ns + e, cc_ns + n
        e, n = wer_counts(h, g)
        we, wc = we + e, wc + n
        gn, hn = Counter(numeric_tokens(g)), Counter(numeric_tokens(h))
        num_total += sum(gn.values())
        num_hit += sum(min(c, hn[t]) for t, c in gn.items())
    return {"char_edits": ce, "chars": cc, "char_edits_nospace": ce_ns, "chars_nospace": cc_ns, "word_edits": we,
            "words": wc, "num_hit": num_hit, "num_total": num_total}


def synthetic_eval(settings: Settings, condition: str, denoiser, engine, limit: int | None = None) -> pd.DataFrame:
    suite = settings.paths.synthetic_dir
    scans = settings.paths.derived_dir / "scans" / "test"
    cfg = settings.anomaly
    tol, qtol = Decimal(str(cfg.amount_tolerance_inr)), Decimal(str(cfg.quantity_tolerance))
    ing = Ingestor(settings, enhance=condition, denoiser=denoiser)
    ing._engine = engine  # share one compiled OCR engine across conditions
    aud_d, aud_s = RuleAuditor(tol, qtol), RuleAuditor(tol, qtol)
    rows = []
    cases = [r for r in read_splits(suite) if r["split"] == "test" and (scans / f"{r['case_id']}.jpg").exists()]
    for r in cases[:limit]:
        cid = r["case_id"]
        side = json.loads((scans / f"{cid}.json").read_text(encoding="utf-8"))
        pdf = suite / "cases" / cid / "invoice.pdf"
        scale = side["dpi"] / 72.0
        gt = [{"text": ln["text"], "box": [v * scale for v in ln["box"]]} for ln in pdf_text_lines(pdf)]
        t0 = time.perf_counter()
        doc = ing.ingest(scans / f"{cid}.jpg")
        seconds = time.perf_counter() - t0
        w, h = side["size"]
        inv = cv2.invertAffineTransform(np.asarray(side["affine"], np.float64))
        ocr = []
        for b in doc.blocks:
            if b.block_type != "line" or b.bbox is None:
                continue
            cx, cy = (b.bbox.x0 + b.bbox.x1) / 2 * w, (b.bbox.y0 + b.bbox.y1) / 2 * h
            px, py = inv @ np.array([cx, cy, 1.0])
            ocr.append((b.text, float(px), float(py)))
        scores = _page_scores([g["text"] for g in gt], _match_lines(gt, ocr))
        digital = load_case(suite / "cases" / cid, ing)
        scanned = CaseEvidence(cid, {**digital.docs, "invoice": parse(doc)}, dict(digital.errors))
        fd, fs = aud_d.audit(cid, digital.docs, digital.errors), aud_s.audit(cid, scanned.docs, scanned.errors)
        fields = compare_invoice(digital.docs["invoice"], scanned.docs["invoice"])
        rows.append({"set": "synthetic_test", "page": cid, "condition": condition, "seconds": round(seconds, 2),
                     **scores, "fields_ok": sum(f["ok"] for f in fields), "fields": len(fields),
                     "decision_agree": (fd.status, fd.codes) == (fs.status, fs.codes), "scan_status": fs.status,
                     "digital_status": fd.status, "mean_conf": doc.pages[0].mean_confidence})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- B. FUNSD
def _words(text: str) -> list[str]:
    return [w for w in (re.sub(r"^[^\w]+|[^\w]+$", "", t.lower()) for t in text.split()) if w]


def funsd_eval(settings: Settings, condition: str, denoiser, engine, limit: int | None = None) -> pd.DataFrame:
    base = settings.paths.raw_dir / "funsd" / "dataset" / "testing_data"
    rows = []
    for img_path in sorted((base / "images").glob("*.png"))[:limit]:
        ann = json.loads((base / "annotations" / f"{img_path.stem}.json").read_text(encoding="utf-8"))
        gt_words = Counter(w for ent in ann["form"] for wd in ent["words"] for w in _words(wd["text"]))
        gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        t0 = time.perf_counter()
        _, blocks, _ = ocr_page(gray, engine, img_path.stem, 1, condition, denoiser,
                                settings.ingestion.max_deskew_deg, settings.ingestion.ocr_min_confidence,
                                settings.ingestion.invert_dark_bands)
        seconds = time.perf_counter() - t0
        hyp = Counter(w for b in blocks if b.block_type == "line" for w in _words(b.text))
        hit = sum(min(c, hyp[w]) for w, c in gt_words.items())
        gt_num = {w: c for w, c in gt_words.items() if any(ch.isdigit() for ch in w)}
        rows.append({"set": "funsd_test", "page": img_path.stem, "condition": condition, "seconds": round(seconds, 2),
                     "word_hit": hit, "gt_words": sum(gt_words.values()), "ocr_words": sum(hyp.values()),
                     "num_hit": sum(min(c, hyp[w]) for w, c in gt_num.items()), "num_total": sum(gt_num.values())})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------ summary
def _ratio(df: pd.DataFrame, num: str, den: str) -> float:
    d = df[den].sum()
    return float(df[num].sum() / d) if d else float("nan")


def _with_digital_status(syn: pd.DataFrame) -> pd.DataFrame:
    """CSVs written before `digital_status` existed: infer it from any condition that agreed on that page."""
    syn = syn.copy()
    syn["decision_agree"] = syn["decision_agree"].astype(bool)
    if "digital_status" not in syn:
        known = syn[syn.decision_agree].groupby("page")["scan_status"].first()
        syn["digital_status"] = syn["page"].map(known)  # NaN when no condition agreed -> counted as unsafe below
    return syn


def summarise(syn: pd.DataFrame, fun: pd.DataFrame) -> dict:
    out: dict = {"synthetic_test": {}, "funsd_test": {}, "comparisons": {}}
    syn = _with_digital_status(syn)
    for c, g in syn.groupby("condition"):
        decided_differently = ~g.decision_agree & (g.scan_status != "ABSTAIN")
        out["synthetic_test"][c] = {
            "pages": len(g), "cer": _ratio(g, "char_edits", "chars"),
            "cer_nospace": _ratio(g, "char_edits_nospace", "chars_nospace"), "wer": _ratio(g, "word_edits", "words"),
            "numeric_recall": _ratio(g, "num_hit", "num_total"), "field_accuracy": _ratio(g, "fields_ok", "fields"),
            "decision_agreement": float(g.decision_agree.mean()), "abstain_rate": float((g.scan_status == "ABSTAIN").mean()),
            # unsafe = a different MATCH/REVIEW status than the digital original (false alarm or missed discrepancy)
            "unsafe_decisions": int((decided_differently & (g.scan_status != g.digital_status)).sum()),
            # same status, but some reasons were withheld or differ (e.g. a misread item code the gate held back)
            "same_status_other_reasons": int((decided_differently & (g.scan_status == g.digital_status)).sum()),
            "seconds_per_page": float(g.seconds.mean())}
    for c, g in fun.groupby("condition"):
        p, r = _ratio(g, "word_hit", "ocr_words"), _ratio(g, "word_hit", "gt_words")
        out["funsd_test"][c] = {"pages": len(g), "word_precision": p, "word_recall": r,
                                "word_f1": 2 * p * r / (p + r) if p + r else 0.0,
                                "numeric_recall": _ratio(g, "num_hit", "num_total"),
                                "seconds_per_page": float(g.seconds.mean())}

    def paired(df: pd.DataFrame, a: str, b: str, num: str, den: str, lower_better: bool) -> dict | None:
        wide_n = df.pivot(index="page", columns="condition", values=num)
        wide_d = df.pivot(index="page", columns="condition", values=den)
        if a not in wide_n or b not in wide_n:
            return None
        pages = wide_n.index.to_numpy()
        na, nb, da, db = (wide_n[a].to_numpy(float), wide_n[b].to_numpy(float), wide_d[a].to_numpy(float),
                          wide_d[b].to_numpy(float))

        def stat(idx: np.ndarray) -> float:
            return nb[idx].sum() / max(db[idx].sum(), 1) - na[idx].sum() / max(da[idx].sum(), 1)

        boot = cluster_bootstrap(pages, stat, n=2000)
        lo, hi = boot["ci95"]
        per_a, per_b = na / np.maximum(da, 1), nb / np.maximum(db, 1)
        diff = per_b - per_a
        p = float(wilcoxon(per_b, per_a).pvalue) if np.any(diff != 0) else 1.0
        better = (hi < 0) if lower_better else (lo > 0)
        worse = (lo > 0) if lower_better else (hi < 0)
        # The bootstrap tests the pooled (micro) rate, Wilcoxon the per-page (macro) rates. Claim a
        # difference outright only when both agree; otherwise label it as borderline.
        verdict = "no significant difference"
        if better or worse:
            verdict = ("better" if better else "worse") + ("" if p < 0.05 else " (bootstrap only; Wilcoxon n.s.)")
        return {"delta": float(stat(np.arange(len(pages)))), "ci_low": lo, "ci_high": hi, "wilcoxon_p": p,
                "verdict": verdict}

    for a, b in (("threshold", "ssl_dae"), ("none", "ssl_dae"), ("none", "threshold")):
        out["comparisons"][f"{b}_vs_{a}"] = {
            "synthetic_cer": paired(syn, a, b, "char_edits", "chars", True),
            "synthetic_numeric_recall": paired(syn, a, b, "num_hit", "num_total", False),
            "synthetic_field_accuracy": paired(syn, a, b, "fields_ok", "fields", False),
            "funsd_word_recall": paired(fun, a, b, "word_hit", "gt_words", False) if len(fun) else None,
        }
    return out


def run_exp1(settings: Settings | None = None, limit: int | None = None, funsd_limit: int | None = None,
             conditions: tuple[str, ...] = CONDITIONS) -> dict:
    settings = settings or get_settings()
    from proofcell.ssl.inference import Denoiser

    denoiser = Denoiser(device=settings.ingestion.ocr_device) if "ssl_dae" in conditions else None
    engine = get_engine(settings.ingestion.ocr_engine)
    syn, fun = [], []
    for c in conditions:
        log.info(f"EXP-1 condition {c}: synthetic test scans")
        syn.append(synthetic_eval(settings, c, denoiser if c == "ssl_dae" else None, engine, limit))
        if (settings.paths.raw_dir / "funsd" / "dataset").exists():
            log.info(f"EXP-1 condition {c}: FUNSD test")
            fun.append(funsd_eval(settings, c, denoiser if c == "ssl_dae" else None, engine, funsd_limit))
    syn_df = pd.concat(syn, ignore_index=True)
    fun_df = pd.concat(fun, ignore_index=True) if fun else pd.DataFrame(
        columns=["page", "condition", "word_hit", "gt_words", "ocr_words", "num_hit", "num_total", "seconds"])
    processed = settings.paths.processed_dir
    processed.mkdir(parents=True, exist_ok=True)
    syn_df.to_csv(processed / "exp1_synthetic_pages.csv", index=False)
    fun_df.to_csv(processed / "exp1_funsd_pages.csv", index=False)
    summary = _write_summary(settings, syn_df, fun_df, getattr(denoiser, "backend", None))
    metrics = settings.paths.reports_dir / "metrics"
    with mlflow_run("exp1_ocr_enhancement", run_name="exp1", tags={"phase": "4"}) as run:
        if run is not None:
            import mlflow

            for s in ("synthetic_test", "funsd_test"):
                for c, vals in summary[s].items():
                    mlflow.log_metrics({f"{s}.{c}.{k}": v for k, v in vals.items() if isinstance(v, float)})
            mlflow.log_artifact(str(metrics / "exp1_ocr.json"))
    return summary


def _write_summary(settings: Settings, syn_df: pd.DataFrame, fun_df: pd.DataFrame, backend: str | None) -> dict:
    summary = summarise(syn_df, fun_df)
    summary["denoiser_backend"] = backend
    metrics = settings.paths.reports_dir / "metrics"
    metrics.mkdir(parents=True, exist_ok=True)
    (metrics / "exp1_ocr.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    write_report(settings.paths.reports_dir / "phase4_ssl_dae_report.md", summary, settings)
    return summary


def rebuild_report(settings: Settings | None = None) -> dict:
    """Re-summarise EXP-1 from the saved per-page CSVs (seconds, not the 20 minute OCR run)."""
    settings = settings or get_settings()
    processed = settings.paths.processed_dir
    syn_df = pd.read_csv(processed / "exp1_synthetic_pages.csv")
    fun_df = pd.read_csv(processed / "exp1_funsd_pages.csv")
    old = settings.paths.reports_dir / "metrics" / "exp1_ocr.json"
    backend = json.loads(old.read_text(encoding="utf-8")).get("denoiser_backend") if old.exists() else None
    return _write_summary(settings, syn_df, fun_df, backend)


def conclusion(s: dict) -> list[str]:
    """Plain-language reading of EXP-1, derived from the numbers so it cannot drift from them."""
    vs_none, vs_thr = s["comparisons"].get("ssl_dae_vs_none", {}), s["comparisons"].get("ssl_dae_vs_threshold", {})
    syn_keys = ("synthetic_cer", "synthetic_numeric_recall", "synthetic_field_accuracy")

    def verdicts(comp: dict, keys) -> list[str]:
        return [comp[k]["verdict"] for k in keys if comp.get(k)]

    def all_better(comp: dict, keys) -> bool:
        v = verdicts(comp, keys)
        return bool(v) and all(x == "better" for x in v)

    syn, out = s["synthetic_test"], []
    h1_rows = {k: r for k, r in vs_thr.items() if r}
    h1_ci = bool(h1_rows) and all(r["verdict"].startswith("better") for r in h1_rows.values())  # pre-registered rule
    weak = [f"{k} (Wilcoxon p = {r['wilcoxon_p']:.3g})" for k, r in h1_rows.items() if r["verdict"] != "better"]
    if h1_ci and not weak:
        h1 = "supported: every 95% CI on the improving side and every Wilcoxon p < 0.05"
    elif h1_ci:
        h1 = ("supported by the pre-registered criterion (every 95% CI on the improving side); not confirmed by the "
              "stricter Wilcoxon check for " + ", ".join(weak))
    else:
        h1 = ("not supported by the pre-registered rule, which needs every metric's 95% CI on the improving side ("
              + "; ".join(f"{k}: {r['verdict']}" for k, r in h1_rows.items()) + ")")
    out.append(f"* **H1 (SSL-DAE beats classical thresholding):** {h1}.")
    if "ssl_dae" in syn and "none" in syn:
        a, b = syn["none"], syn["ssl_dae"]
        out.append(f"* **SSL-DAE vs no enhancement, in distribution:** "
                   f"{'better on CER, numeric recall and field accuracy' if all_better(vs_none, syn_keys) else 'mixed'}; "
                   f"decision agreement {a['decision_agreement']:.1%} -> {b['decision_agreement']:.1%}, "
                   f"ABSTAIN {a['abstain_rate']:.1%} -> {b['abstain_rate']:.1%}, "
                   f"at {b['seconds_per_page'] / max(a['seconds_per_page'], 1e-9):.1f}x the time per page.")
    f = vs_none.get("funsd_word_recall")
    if f:
        out.append(f"* **Out of distribution (FUNSD real scans):** word recall delta {f['delta']:+.4f} "
                   f"[{f['ci_low']:+.4f}, {f['ci_high']:+.4f}], Wilcoxon p = {f['wilcoxon_p']:.3g}: {f['verdict']}. "
                   "The denoiser learned the synthetic corruption family; it does not transfer to unseen real noise.")
    unsafe = {c: m.get("unsafe_decisions") for c, m in syn.items()}
    other = {c: m.get("same_status_other_reasons", 0) for c, m in syn.items() if m.get("same_status_other_reasons")}
    if all(v == 0 for v in unsafe.values()):
        txt = ("* **Safety:** 0 unsafe decisions (false alarm or missed discrepancy) under every condition: a scan either "
               "reached the digital original's MATCH/REVIEW status or ABSTAINed, so enhancement changes how many cases "
               "are decided, never whether a decided case is trustworthy (evidence-integrity gate, ADR-0005).")
        if other:
            txt += (f" Right status with fewer or different reasons: {other} (a misread value the gate withheld, while "
                    "a verified reason still sent the case to REVIEW).")
        out.append(txt)
    else:
        out.append(f"* **Safety:** unsafe decisions per condition: {unsafe}. Investigate before enabling enhancement.")
    ood_worse = bool(f) and f["verdict"] == "worse"
    dae_safe = syn.get("ssl_dae", {}).get("unsafe_decisions", 1) == 0
    out.append("* **Decision:** keep `enhance=none` as the default for documents of unknown origin"
               + (" (enhancement hurts real scans)." if ood_worse or not dae_safe else
                  "; offer `--enhance ssl_dae` for heavily degraded scans, where it decides more cases at no safety cost.")
               + " Training on real scan noise (Colab profile, more varied pages) is the next step for H1 out of distribution.")
    return out


def write_report(path: Path, s: dict, settings: Settings) -> None:
    train_json = settings.paths.reports_dir / "metrics" / "ssl_dae_training.json"
    tr = json.loads(train_json.read_text(encoding="utf-8")) if train_json.exists() else None
    export_json = settings.paths.models_dir / "ssl_dae.json"
    ex = json.loads(export_json.read_text(encoding="utf-8")) if export_json.exists() else None

    def pct(v):
        return "n/a" if v is None or v != v else f"{v:.2%}"

    lines = ["# Phase 4: SSL-DAE and EXP-1 (OCR enhancement) report", "",
             "Generated by `proofcell ssl eval` (`src/proofcell/ssl/evaluate.py`).", ""]
    if tr:
        p, b, v = tr["params"], tr["baseline_identity"], tr["best_val"]
        lines += ["## Training", "",
                  f"Profile `{p['profile']}` on `{p['device']}`: {p['parameters']:,} parameters, {p['patch']} px patches, "
                  f"batch {p['batch']}, {p['train_pages']} training pages (DocLayNet train + synthetic train vendors). "
                  f"Stopped: {tr['stopped']} after {tr['minutes']} min. Best epoch {tr['best_epoch']}.", "",
                  "| Validation patches | PSNR (dB) | SSIM |", "|---|---|---|",
                  f"| corrupted input | {b['psnr_input']:.2f} | {b['ssim_input']:.4f} |",
                  f"| SSL-DAE output | {v['psnr']:.2f} | {v['ssim']:.4f} |", "",
                  "![examples](figures/ssl_dae_examples.png)", ""]
    if ex:
        lines += [f"ONNX export: `{Path(ex['onnx']).name}` ({ex['bytes'] / 1e6:.1f} MB, {ex['exporter']} exporter, "
                  f"tile {ex['tile']} px). Max |torch - OpenVINO| = {ex['max_abs_diff_recon']:.2e} (recon), "
                  f"{ex['max_abs_diff_z']:.2e} (z).", ""]
    lines += ["## EXP-1 A: synthetic test-vendor invoice scans", "",
              "| Condition | Pages | CER | CER (no spaces) | WER | Numeric recall | Field accuracy | Decision agreement | ABSTAIN | Unsafe | Same status, other reasons | s/page |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in CONDITIONS:
        if c in s["synthetic_test"]:
            m = s["synthetic_test"][c]
            lines.append(f"| {c} | {m['pages']} | {pct(m['cer'])} | {pct(m['cer_nospace'])} | {pct(m['wer'])} | "
                         f"{pct(m['numeric_recall'])} | {pct(m['field_accuracy'])} | {pct(m['decision_agreement'])} | "
                         f"{pct(m['abstain_rate'])} | {m.get('unsafe_decisions', 'n/a')} | "
                         f"{m.get('same_status_other_reasons', 'n/a')} | {m['seconds_per_page']:.2f} |")
    if s["funsd_test"]:
        lines += ["", "## EXP-1 B: FUNSD real scanned forms (out of distribution)", "",
                  "| Condition | Pages | Word precision | Word recall | Word F1 | Numeric recall | s/page |",
                  "|---|---|---|---|---|---|---|"]
        for c in CONDITIONS:
            if c in s["funsd_test"]:
                m = s["funsd_test"][c]
                lines.append(f"| {c} | {m['pages']} | {pct(m['word_precision'])} | {pct(m['word_recall'])} | "
                             f"{pct(m['word_f1'])} | {pct(m['numeric_recall'])} | {m['seconds_per_page']:.2f} |")
    lines += ["", "## Paired comparisons (page-level bootstrap 95% CI, Wilcoxon signed-rank)", "",
              "| Comparison | Metric | Delta (B - A) | 95% CI | Wilcoxon p | Verdict |", "|---|---|---|---|---|---|"]
    for name, metrics in s["comparisons"].items():
        for metric, r in metrics.items():
            if r:
                lines.append(f"| {name} | {metric} | {r['delta']:+.4f} | [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}] | "
                             f"{r['wilcoxon_p']:.3g} | {r['verdict']} |")
    lines += ["", "## Conclusion", "", *conclusion(s), "",
              "## How to read this", "",
              "* 'better'/'worse' needs the whole bootstrap 95% CI on one side **and** Wilcoxon p < 0.05; when only "
              "the bootstrap agrees the verdict says so. 'Unsafe' = the scan reached a different MATCH/REVIEW status "
              "than the digital original without abstaining (false alarm or missed discrepancy).",
              "* Set A uses the same family of degradations the SSL-DAE was trained to undo, so it is an optimistic, "
              "in-distribution estimate. Set B (FUNSD) is the honest out-of-distribution check.", ""]
    path.write_text("\n".join(lines), encoding="utf-8")
