"""Phase 2 exploratory data analysis and data-quality checks -> reports/phase2_eda.md.

Covers the synthetic audit suite (scenario balance, leakage, amounts, ERP baselines, scans) and
the public corpora (FUNSD, FinQA, TAT-DQA, DocLayNet sample). Every check that can fail is
recorded under `checks` with pass/fail, so the report doubles as a data contract.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from proofcell.core.config import Settings, get_settings
from proofcell.core.logger import get_logger

log = get_logger("data.eda")


def synthetic_eda(suite: Path, scans: Path, figs: Path) -> tuple[dict, dict]:
    labels = pd.read_json(suite / "labels.jsonl", lines=True, dtype={"case_id": str, "claimed_inr": float})
    labels["flag"] = labels.flag.astype(int)
    splits = pd.read_csv(suite / "splits.csv", dtype=str)
    erp = pd.read_csv(suite / "erp_history.csv").rename(columns={"vendor_code": "vendor", "rate_inr": "rate"})
    out: dict = {"cases": len(labels), "vendors": int(labels.vendor.nunique()), "erp_rows": len(erp)}
    out["scenario_by_split"] = pd.crosstab(labels.scenario, labels.split).to_dict("index")
    out["category_counts"] = labels.category.value_counts().to_dict()
    out["flag_rate_by_split"] = labels.groupby("split").flag.mean().round(4).to_dict()
    out["detectable_by"] = labels[labels.flag == 1].detectable_by.value_counts().to_dict()
    out["claimed_inr"] = labels.claimed_inr.describe().round(2).to_dict()
    out["lines_per_invoice"] = labels.n_lines.value_counts().sort_index().to_dict()
    out["supplement_cases"] = int(labels.has_supplement.sum())
    rate_cv = erp.groupby("item_code").rate.agg(lambda s: float(s.std() / s.mean())).round(4)
    out["erp_rate_cv_by_item"] = rate_cv.to_dict()
    out["erp_rows_per_vendor"] = erp.groupby("vendor").size().describe().round(1).to_dict()
    sc = pd.read_csv(scans / "scans_manifest.csv") if (scans / "scans_manifest.csv").exists() else pd.DataFrame()
    if len(sc):
        out["scans"] = {"count": len(sc), "by_split": sc.split.value_counts().to_dict()}
        params = sc.drop(columns=["case_id", "split", "file"]).abs()  # |angle|: direction is random
        out["scans"]["degradation"] = params.describe().loc[["min", "mean", "max"]].round(3).to_dict()

    v_by_split = labels.groupby("split").vendor.apply(set)
    overlap = {f"{a}&{b}": len(v_by_split[a] & v_by_split[b]) for a, b in (("train", "val"), ("train", "test"),
                                                                             ("val", "test"))}
    missing = [cid for cid in labels.case_id if not all((suite / "cases" / cid / n).exists()
                                                        for n in ("work_order.pdf", "measurement.xlsx", "invoice.pdf"))]
    checks = {
        "no_vendor_overlap_between_splits": (sum(overlap.values()) == 0, overlap),
        "splits_csv_matches_labels": (bool((splits.set_index("case_id").split
                                            == labels.set_index("case_id").split).all()), None),
        "unique_case_ids": (labels.case_id.is_unique, None),
        "every_case_has_core_documents": (not missing, missing[:5]),
        "every_scenario_in_every_split": (bool((pd.crosstab(labels.scenario, labels.split) > 0).all().all()), None),
        "anomaly_share_between_30_and_70pct": (0.3 <= labels.flag.mean() <= 0.7, round(float(labels.flag.mean()), 3)),
        "erp_history_covers_every_vendor": (set(labels.vendor) <= set(erp.vendor),
                                            sorted(set(labels.vendor) - set(erp.vendor))[:5]),
        "erp_invoice_ids_disjoint_from_audit_invoices": (not set(erp.erp_invoice_id) & set(labels.case_id), None),
    }

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    ct = pd.crosstab(labels.scenario, labels.split)[["train", "val", "test"]]
    ct.plot.barh(stacked=True, ax=axes[0], color=["#2F4A8C", "#0B6E63", "#C08A2E"])
    axes[0].set_title("Scenarios per split (vendor-grouped)")
    axes[0].set_xlabel("cases")
    for flag, colour, name in ((0, "#2F4A8C", "consistent"), (1, "#B0413E", "anomalous")):
        axes[1].hist(np.log10(labels[labels.flag == flag].claimed_inr), bins=30, alpha=0.65, color=colour, label=name)
    axes[1].set_title("Claimed amount (log10 INR)")
    axes[1].legend()
    erp.boxplot(column="rate", by="item_code", ax=axes[2], grid=False)
    axes[2].set_yscale("log")
    axes[2].set_title("ERP history: rate dispersion per item")
    fig.suptitle("")
    fig.tight_layout()
    fig.savefig(figs / "eda_synthetic.png", dpi=110)
    plt.close(fig)
    return out, checks


def funsd_eda(root: Path) -> dict | None:
    base = root / "funsd" / "dataset"
    if not base.exists():
        return None
    out = {}
    for split, folder in (("train", "training_data"), ("test", "testing_data")):
        labels, words, entities = Counter(), 0, 0
        for p in (base / folder / "annotations").glob("*.json"):
            form = json.loads(p.read_text(encoding="utf-8"))["form"]
            entities += len(form)
            words += sum(len(e["words"]) for e in form)
            labels.update(e["label"] for e in form)
        out[split] = {"forms": len(list((base / folder / "images").glob("*.png"))), "entities": entities,
                      "words": words, "labels": dict(labels)}
    return out


def finqa_eda(root: Path) -> dict | None:
    base = root / "finqa"
    if not (base / "dev.json").exists():
        return None
    out = {}
    for split in ("train", "dev", "test"):
        data = json.loads((base / f"{split}.json").read_text(encoding="utf-8"))
        ops = Counter(op for d in data for op in re.findall(r"(\w+)\(", d["qa"].get("program", "")))
        steps = [len(re.findall(r"\w+\(", d["qa"].get("program", ""))) for d in data]
        out[split] = {"questions": len(data), "operations": dict(ops.most_common()),
                      "mean_program_steps": round(float(np.mean(steps)), 2),
                      "mean_table_rows": round(float(np.mean([len(d["table"]) for d in data])), 1)}
    return out


def tatdqa_eda(root: Path) -> dict | None:
    base = root / "tatdqa"
    if not (base / "tatdqa_dataset_dev.json").exists():
        return None
    out = {}
    for split in ("train", "dev", "test_gold"):
        p = base / f"tatdqa_dataset_{split}.json"
        if not p.exists():
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        qs = [q for d in data for q in d["questions"]]
        out[split] = {"documents": len(data), "questions": len(qs),
                      "answer_types": dict(Counter(q["answer_type"] for q in qs)),
                      "scales": dict(Counter(q.get("scale") or "none" for q in qs)),
                      "arithmetic_share": round(sum(q["answer_type"] == "arithmetic" for q in qs) / max(len(qs), 1), 3)}
    return out


def doclaynet_eda(root: Path) -> dict | None:
    meta = root / "doclaynet" / "pages.jsonl"
    if not meta.exists():
        return None
    df = pd.DataFrame([json.loads(line) for line in meta.read_text(encoding="utf-8").splitlines()])
    groups = df.groupby("original_filename").split.nunique()
    return {"pages": len(df), "by_split": df.split.value_counts().to_dict(),
            "by_category": pd.crosstab(df.doc_category, df.split).to_dict("index"),
            "source_documents": int(df.original_filename.nunique()),
            "documents_in_both_splits": int((groups > 1).sum()),
            "mean_text_cells": round(float(df.n_text_cells.mean()), 1)}


def run_eda(settings: Settings | None = None) -> dict:
    s = settings or get_settings()
    figs = s.paths.reports_dir / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    syn, checks = synthetic_eda(s.paths.synthetic_dir, s.paths.derived_dir / "scans", figs)
    raw = s.paths.raw_dir
    result = {"synthetic": syn, "funsd": funsd_eda(raw), "finqa": finqa_eda(raw), "tatdqa": tatdqa_eda(raw),
              "doclaynet": doclaynet_eda(raw)}
    manifest = raw / "sources.json"
    result["sources"] = json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists() else {}
    result["checks"] = {k: {"pass": bool(v[0]), "detail": v[1]} for k, v in checks.items()}
    (s.paths.reports_dir / "metrics").mkdir(parents=True, exist_ok=True)
    (s.paths.reports_dir / "metrics" / "eda.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    write_report(s.paths.reports_dir / "phase2_eda.md", result)
    log.info(f"EDA: {sum(c['pass'] for c in result['checks'].values())}/{len(result['checks'])} checks pass")
    return {"checks": result["checks"], "report": str(s.paths.reports_dir / "phase2_eda.md")}


def _table(d: dict, cols: list[str] | None = None) -> list[str]:
    df = pd.DataFrame(d).T
    if cols:
        df = df[[c for c in cols if c in df.columns]]
    head = "| | " + " | ".join(map(str, df.columns)) + " |"
    return [head, "|---" * (len(df.columns) + 1) + "|", *[f"| {i} | " + " | ".join(str(v) for v in r) + " |"
                                                           for i, r in df.iterrows()]]


def write_report(path: Path, r: dict) -> None:
    syn = r["synthetic"]
    lines = ["# Phase 2: Dataset EDA and data-quality report", "",
             "Generated by `proofcell data eda` (`src/proofcell/data/eda.py`). Numbers below are recomputed on every run.",
             "", "## Data-quality checks", "", "| Check | Result | Detail |", "|---|---|---|"]
    for k, c in r["checks"].items():
        lines.append(f"| {k} | {'PASS' if c['pass'] else '**FAIL**'} | {c['detail'] if c['detail'] else ''} |")
    lines += ["", "## Synthetic audit suite (fictional; generated by `data/synthetic_generator.py`)", "",
              f"{syn['cases']} cases from {syn['vendors']} vendors, with {syn['erp_rows']} ERP-history rows used as "
              f"behavioural baselines. Anomaly share by split: {syn['flag_rate_by_split']}. Flagged cases a rule "
              f"can detect vs. only ML can detect: {syn['detectable_by']}.", "",
              "![synthetic EDA](figures/eda_synthetic.png)", "", "### Scenario x split", "",
              *_table(syn["scenario_by_split"], ["train", "val", "test"]), "",
              f"Lines per invoice: {syn['lines_per_invoice']}. Supplement (rate revision) cases: {syn['supplement_cases']}.",
              "", f"ERP rate coefficient of variation per item: {syn['erp_rate_cv_by_item']}", ""]
    if "scans" in syn:
        lines += [f"Degraded scans: {syn['scans']['count']} ({syn['scans']['by_split']}).", "",
                  *_table(syn["scans"]["degradation"]), ""]
    if r["funsd"]:
        lines += ["## FUNSD (noisy scanned forms; OCR robustness and EXP-1 set B)", "", *_table(
            {k: {kk: vv for kk, vv in v.items() if kk != "labels"} for k, v in r["funsd"].items()}), "",
            f"Entity labels (train): {r['funsd']['train']['labels']}", ""]
    if r["finqa"]:
        lines += ["## FinQA (numerical reasoning over financial reports; Phase 7 math-sandbox tests)", "",
                  *_table({k: {kk: vv for kk, vv in v.items() if kk != "operations"} for k, v in r["finqa"].items()}),
                  "", f"Program operations (train): {r['finqa']['train']['operations']}", ""]
    if r["tatdqa"]:
        lines += ["## TAT-DQA (document QA over table + text; Phase 6/7 retrieval and arithmetic)", "",
                  *_table({k: {kk: vv for kk, vv in v.items() if kk in ("documents", "questions", "arithmetic_share")}
                           for k, v in r["tatdqa"].items()}), "",
                  f"Answer types (dev): {r['tatdqa'].get('dev', {}).get('answer_types')}", ""]
    if r["doclaynet"]:
        d = r["doclaynet"]
        lines += ["## DocLayNet v1.2 sample (unlabelled pages for SSL-DAE pre-training)", "",
                  f"{d['pages']} pages from {d['source_documents']} source documents, split {d['by_split']}. "
                  f"{d['documents_in_both_splits']} source documents appear in both splits (DocLayNet's own "
                  f"split, which is document-disjoint). Mean text cells per page: {d['mean_text_cells']}.", "",
                  *_table(d["by_category"]), ""]
    if r["sources"]:
        lines += ["## Provenance of downloaded files (`data/raw/sources.json`)", "", "| File | Licence | Bytes | SHA-256 |",
                  "|---|---|---|---|"]
        for name, v in r["sources"].items():
            lines.append(f"| {name} | {v['licence']} | {v['bytes'] or ''} | `{(v['sha256'] or '')[:16]}...` |")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")
