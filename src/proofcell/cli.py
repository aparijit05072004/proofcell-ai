"""`proofcell` command line: one entry point for every step.

    proofcell info                           environment, hardware and configuration check
    proofcell data generate|scans|download|eda
    proofcell models download-ocr|download-text
    proofcell ingest FILE [--enhance ...]    one document -> canonical JSON
    proofcell validate-ingestion             Phase 3 validation report
    proofcell ssl train|export|eval          Phase 4 SSL-DAE and EXP-1
    proofcell audit CASE_ID [--scan]         three-way match one case, with evidence
    proofcell anomaly train|explain          Phase 5 Isolation Forest / XGBoost / SHAP
    proofcell rag index|search|eval          Phase 6 hybrid retrieval and EXP-2
    proofcell ask "question" [--case ID]     Phases 7-9 agent graph with RAG Replay
    proofcell replay calibrate|eval          Phase 9 calibration and EXP-4
    proofcell mcp                            read-only MCP server (stdio)
    proofcell user add EMAIL --role ROLE     Phase 10 accounts
    proofcell serve / proofcell ui           API on :8000, dashboard on :8501
    proofcell reproduce [--replay]           every measured step, in order

Heavy libraries (torch, OpenVINO, MLflow) are imported inside the commands that need them.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path


def _settings():
    from proofcell.core.config import get_settings
    from proofcell.core.logger import setup_logging

    s = get_settings()
    setup_logging(s.paths.logs_dir)
    return s


def _print(obj) -> None:
    print(json.dumps(obj, indent=2, default=str, ensure_ascii=False))


# ----------------------------------------------------------------------------------- info
def cmd_info(_args) -> int:
    import os
    import platform
    import shutil
    from importlib import metadata

    s = _settings()
    pkgs = {}
    for name in ("numpy", "pandas", "scikit-learn", "xgboost", "shap", "torch", "onnx", "openvino", "opencv-python-headless",
                 "pymupdf", "pdfplumber", "pydantic", "mlflow", "dvc"):
        try:
            pkgs[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pkgs[name] = None
    info = {"python": sys.version.split()[0], "platform": platform.platform(), "cpu_count": os.cpu_count(),
            "root": str(s.root), "packages": pkgs,
            "disk_free_gb": round(shutil.disk_usage(s.root).free / 1e9, 1)}
    try:
        import psutil

        info["ram_gb"] = round(psutil.virtual_memory().total / 1e9, 1)
    except ImportError:
        pass
    try:
        import openvino as ov

        info["openvino_devices"] = ov.Core().available_devices
    except ImportError:
        pass
    try:
        import torch

        info["torch_threads"], info["cuda"] = torch.get_num_threads(), torch.cuda.is_available()
    except ImportError:
        pass
    ocr = s.paths.models_dir / "ocr"
    info["ocr_models_present"] = sorted(p.name for p in ocr.glob("*.onnx")) if ocr.exists() else []
    info["ssl_model_present"] = (s.paths.models_dir / s.ssl.onnx_file).exists()
    info["active_ssl_profile"] = s.ssl.profile
    _print(info)
    return 0


# ----------------------------------------------------------------------------------- data
def cmd_data(args) -> int:
    s = _settings()
    cfg = s.synthetic
    if args.action == "generate":
        from proofcell.data.synthetic_generator import generate

        _print(generate(s.paths.synthetic_dir, s.seed, cfg.n_vendors, cfg.cases_per_vendor, tuple(cfg.split_ratios),
                        cfg.erp_history_min, cfg.erp_history_max, overwrite=args.overwrite))
    elif args.action == "scans":
        from proofcell.data.scans import make_scans

        if args.overwrite:
            import shutil

            shutil.rmtree(s.paths.derived_dir / "scans", ignore_errors=True)
        n = make_scans(s.paths.synthetic_dir, s.paths.derived_dir / "scans", cfg.scan_fraction, s.seed,
                       s.ingestion.render_dpi)
        print(f"{n} degraded scans in {s.paths.derived_dir / 'scans'}")
    elif args.action == "download":
        from proofcell.data import public

        raw = s.paths.raw_dir
        jobs = {"funsd": lambda: public.fetch_funsd(raw), "finqa": lambda: public.fetch_finqa(raw),
                "tatdqa": lambda: public.fetch_tatdqa(raw, include_train_docs=args.tatdqa_train_docs),
                "doclaynet": lambda: public.fetch_doclaynet(raw, pages=args.pages, seed=s.seed)}
        for name in args.only or list(jobs):
            t = time.time()
            jobs[name]()
            print(f"{name}: done in {time.time() - t:.0f}s")
    elif args.action == "eda":
        from proofcell.data.eda import run_eda

        _print(run_eda(s))
    return 0


def cmd_models(args) -> int:
    s = _settings()
    if args.action == "download-ocr":
        from proofcell.data.public import fetch_ocr_models

        fetch_ocr_models(s.paths.models_dir)
        print(f"OCR models in {s.paths.models_dir / 'ocr'}")
    elif args.action == "download-text":
        from proofcell.data.public import fetch_text_models

        fetch_text_models(s.paths.models_dir)
        print(f"Embedder, reranker and NLI model in {s.paths.models_dir / 'rag'}")
    return 0


# --------------------------------------------------------------------------------- ingest
def _denoiser_if(enhance: str, s):
    if enhance != "ssl_dae":
        return None
    from proofcell.ssl.inference import Denoiser

    return Denoiser(device=s.ingestion.ocr_device)


def cmd_ingest(args) -> int:
    s = _settings()
    from proofcell.ingestion.forms import parse
    from proofcell.ingestion.pipeline import Ingestor, save

    ing = Ingestor(s, enhance=args.enhance, denoiser=_denoiser_if(args.enhance, s))
    doc = ing.ingest(Path(args.file))
    out = save(doc, Path(args.out) if args.out else s.paths.processed_dir / "canonical")
    parsed = parse(doc)
    _print({"doc_id": doc.doc_id, "version": doc.version, "kind": doc.kind, "doc_type": doc.doc_type,
            "pages": len(doc.pages), "blocks": len(doc.blocks), "tables": len(doc.tables), "saved": str(out),
            "header": {k: v.text for k, v in parsed.header.items()},
            "totals": {k: v.text for k, v in parsed.totals.items()}, "line_items": len(parsed.lines),
            "warnings": doc.warnings + parsed.warnings})
    return 0


def cmd_validate_ingestion(args) -> int:
    s = _settings()
    from proofcell.ingestion.validate import run_phase3

    m = run_phase3(s, limit=args.limit)
    _print({k: m[k] for k in ("provenance", "decisions", "scan_field_accuracy_overall", "scan_invoice_fully_correct")})
    print(f"report: {s.paths.reports_dir / 'phase3_ingestion_validation.md'}")
    return 0


# ------------------------------------------------------------------------------------ ssl
def cmd_ssl(args) -> int:
    s = _settings()
    if args.action == "train":
        from proofcell.ssl.train import train

        r = train(s, profile=args.profile, max_minutes=args.minutes)
        _print({k: r[k] for k in ("best_epoch", "best_val", "baseline_identity", "stopped", "minutes")})
    elif args.action == "export":
        from proofcell.ssl.export import export_onnx

        _print(export_onnx(s))
    elif args.action == "eval":
        from proofcell.ssl.evaluate import rebuild_report, run_exp1

        r = rebuild_report(s) if args.report_only else run_exp1(s, limit=args.limit, funsd_limit=args.funsd_limit)
        _print({"synthetic_test": r["synthetic_test"], "funsd_test": r["funsd_test"]})
        print(f"report: {s.paths.reports_dir / 'phase4_ssl_dae_report.md'}")
    return 0


# ---------------------------------------------------------------------------------- audit
def cmd_audit(args) -> int:
    s = _settings()
    from decimal import Decimal

    from proofcell.anomaly.extract import load_case
    from proofcell.anomaly.rules import RuleAuditor
    from proofcell.ingestion.pipeline import Ingestor

    folder = s.paths.synthetic_dir / "cases" / args.case_id
    if not folder.exists():
        print(f"No case folder {folder}", file=sys.stderr)
        return 2
    scan = None
    if args.scan:
        hits = list((s.paths.derived_dir / "scans").glob(f"*/{args.case_id}.jpg"))
        if not hits:
            print(f"{args.case_id} has no degraded scan (only ~40% of invoices do)", file=sys.stderr)
            return 2
        scan = hits[0]
    ing = Ingestor(s, enhance=args.enhance, denoiser=_denoiser_if(args.enhance, s))
    cfg = s.anomaly
    auditor = RuleAuditor(Decimal(str(cfg.amount_tolerance_inr)), Decimal(str(cfg.quantity_tolerance)))
    replayed = 0
    if not args.isolated:  # same duplicate memory as the full, case-ordered run
        from proofcell.anomaly.dataset import LEDGER_FILE, replay_invoice_history

        replayed = replay_invoice_history(auditor, ing, s.paths.synthetic_dir, args.case_id,
                                          s.paths.processed_dir / LEDGER_FILE)
    ev = load_case(folder, ing, scan)
    f = auditor.audit(args.case_id, ev.docs, ev.errors)
    if args.json:
        _print(f.to_dict())
        return 0
    print(f"{args.case_id}: {f.status}  [{f.category}]  invoice source: {'scan (OCR)' if scan else 'digital PDF'}")
    print(f"  duplicate check: against {replayed} earlier invoices" if not args.isolated
          else "  duplicate check: off (--isolated)")
    if f.claimed_inr is not None:
        print(f"  claimed INR {f.claimed_inr} | supported INR {f.supported_inr} | difference INR {f.difference_inr}")
    for r in f.reasons:
        print(f"  - {r['code']}: {r['detail']}")
        for e in r["evidence"]:
            loc = f"bbox {e['bbox']}" if "bbox" in e else f"cell {e.get('cell')}"
            print(f"      evidence: '{e['text']}' (doc {e['doc_id'][:8]}, page {e['page']}, {loc}, {e['source']})")
    for r in f.unverified:
        print(f"  ~ withheld {r['code']}: {r['why_unverified']}")
    for m in f.missing:
        print(f"  ? needs: {m}")
    return 0


# -------------------------------------------------------------------------------- anomaly
def cmd_anomaly(args) -> int:
    s = _settings()
    if args.action == "train":
        from proofcell.anomaly.evaluate import run_phase5

        r = run_phase5(s, rebuild=args.rebuild)
        t = r["splits"]["test"]["methods"]
        _print({m: {k: round(v, 3) for k, v in vals.items() if k in ("precision", "recall", "f1", "pr_auc", "fpr")}
                for m, vals in t.items()})
        print(f"report: {s.paths.reports_dir / 'phase5_anomaly_report.md'}")
    elif args.action == "explain":
        import pandas as pd

        from proofcell.anomaly.ml_detector import AnomalyDetector
        from proofcell.anomaly.shap_explainer import explain_row

        scores = s.paths.processed_dir / "anomaly_scores.csv"
        if not scores.exists():
            print("Run `proofcell anomaly train` first", file=sys.stderr)
            return 2
        df = pd.read_csv(scores, dtype={"case_id": str, "vendor": str})
        row = df[df["case_id"] == args.case_id]
        if row.empty:
            print(f"Unknown case {args.case_id}", file=sys.stderr)
            return 2
        det = AnomalyDetector.load(s.paths.models_dir / "anomaly")
        exp = explain_row(det.xgb, row)
        print(f"{args.case_id}: P(anomaly) = {float(row['xgb_prob'].iloc[0]):.3f}  rules: {row['rule_status'].iloc[0]}  "
              f"(label for evaluation only: {row['scenario'].iloc[0]})")
        for c in exp["contributions"]:
            value = "missing" if c["value"] is None else f"{c['value']:.4g}"
            print(f"  {c['feature']:<26} = {value:<12} SHAP {c['shap']:+.3f}  ({c['share_of_abs']:.0%})")
    return 0


# ------------------------------------------------------------------------------------ rag
def cmd_rag(args) -> int:
    s = _settings()
    if args.action == "index":
        from proofcell.rag.index_audit import build_audit_index

        index = build_audit_index(s)
        print(f"{len(index.chunks)} chunks in {s.paths.vector_dir}")
        index.close()
    elif args.action == "search":
        from proofcell.rag.retriever import HybridIndex

        if not args.query:
            print("usage: proofcell rag search \"question\" [--case PC-0001]", file=sys.stderr)
            return 2
        index = HybridIndex.open(s.paths.vector_dir)
        found = index.search(args.query, args.k, args.mode or s.rag.mode, {"case_id": args.case, "doc_type": args.doc_type})
        for n, h in enumerate(found.hits, 1):
            c = h.chunk
            print(f"\n[{n}] {c.case_id} {c.doc_type} {c.filename} p{c.page_num} {c.cells or c.bbox}  score={h.score:.4f} "
                  f"(dense #{h.dense_rank}, bm25 #{h.bm25_rank})")
            print("    " + c.text[:300].replace("\n", "\n    "))
        index.close()
    elif args.action == "check":
        from proofcell.eval.regression import run_check

        r = run_check(s, args.update)
        _print(r)
        return 0 if r["passed"] else 1
    elif args.action == "eval":
        from proofcell.eval.retrieval import run_exp2

        r = run_exp2(s, limit=args.limit)
        _print(r["corpus"]["summary"])
        print(f"report: {s.paths.reports_dir / 'phase6_retrieval_report.md'}")
    return 0


# ---------------------------------------------------------------------- agents (Phases 7-9)
def cmd_ask(args) -> int:
    s = _settings()
    from proofcell.agents.graph import AuditGraph
    from proofcell.core.exceptions import ProofCellError
    from proofcell.rag.retriever import HybridIndex

    try:
        index = HybridIndex.open(s.paths.vector_dir)
    except ProofCellError as exc:
        print(f"note: {exc}. Continuing without retrieval.", file=sys.stderr)
        index = None
    r = AuditGraph(index, settings=s).run(args.question, args.case, use_scan=args.scan)
    if index is not None:
        index.close()
    if args.json:
        _print(r)
        return 0
    print(f"{r['status']}  [{r['classification']}]  confidence {r['confidence']:.2f}  replays {r['replay_count']}\n\n{r['answer']}")
    for m in r["missing"] or []:
        print(f"  needs: {m}")
    if r["withheld_draft"]:
        print(f"\nWithheld draft, below the confidence needed ({r['verdict']['release_at']:.2f}); check it yourself: {r['withheld_draft']}")
    for c in r["citations"]:
        print(f"  [{c['ref']}] {c['case_id']} {c['doc_type']} page {c['page']} {c.get('cells') or c.get('bbox')}: "
              + " ".join(c["text"].split())[:100])
    print("\npath: " + " -> ".join(t["node"] for t in r["trace"]) + f"\n{r['hitl_status']}")
    return 0


def cmd_replay(args) -> int:
    s = _settings()
    from proofcell.eval import replay

    _print(replay.calibrate(s, args.limit, args.shard) if args.action == "calibrate" else replay.run_exp4(s, args.limit, args.shard))
    return 0


def cmd_exp5(args) -> int:
    s = _settings()
    from proofcell.eval import exp5

    if args.action in ("analyse", "evaluate"):
        from proofcell.eval import exp5_result

        out = getattr(exp5_result, args.action)(s, Path(args.work) if args.work else None)
    else:
        out = exp5.prepare(s, args.split) if args.action == "prepare" else exp5.collect(s, args.split, args.shard, args.limit)
    _print(out)
    return 1 if out.get("missing") else 0  # an incomplete shard must not look finished


def cmd_site(args) -> int:
    s = _settings()
    from proofcell.reporting import site

    if args.parity:
        _print({"cases": site.parity(s, Path(args.parity))})
    else:
        _print(site.build(s, s.root / "site"))
    return 0


def cmd_mcp(_args) -> int:
    from loguru import logger

    from proofcell.agents.mcp_server import create_server

    logger.remove()  # stdout belongs to the protocol and clients often show stderr as errors
    create_server().run("stdio")
    return 0


# ----------------------------------------------------------------- application (Phases 10-11)
def cmd_user(args) -> int:
    import getpass
    import os

    from sqlalchemy import select

    from proofcell.api.auth import hash_password
    from proofcell.api.db import User, record_event, session_factory

    s = _settings()
    with session_factory(s)() as db:
        if args.action == "list":
            for u in db.scalars(select(User).order_by(User.email)):
                print(f"{u.email}  {u.role}")
            return 0
        if not args.email:
            print("usage: proofcell user add EMAIL --role auditor|reviewer|admin", file=sys.stderr)
            return 2
        email = args.email.strip().lower()
        password = os.environ.get("PROOFCELL_NEW_PASSWORD") or getpass.getpass("Password (10+ characters): ")
        user = db.scalar(select(User).where(User.email == email)) or User(email=email)
        try:
            user.password_hash, user.role = hash_password(password), args.role
        except ValueError as exc:
            print(exc, file=sys.stderr)
            return 2
        db.add(user)
        db.flush()
        record_event(db, user.user_id, "USER_SAVED", user.user_id, {"role": user.role})
        db.commit()
        print(f"saved {email} as {args.role}")
    return 0


def cmd_serve(args) -> int:
    import uvicorn

    uvicorn.run("proofcell.api.main:create_app", factory=True, host=args.host, port=args.port, log_level="warning")
    return 0


def cmd_ui(args) -> int:
    import subprocess

    app = Path(__file__).parent / "ui" / "streamlit_app.py"
    return subprocess.call([sys.executable, "-m", "streamlit", "run", str(app), "--server.port", str(args.port),
                            "--server.address", args.host, "--server.headless", "true"], cwd=_settings().root)


# ------------------------------------------------------------------------------ reproduce
def cmd_reproduce(args) -> int:
    steps = [["info"], ["data", "generate"] + (["--overwrite"] if args.overwrite else []),
             ["data", "scans"] + (["--overwrite"] if args.overwrite else []), ["models", "download-ocr"],
             ["data", "download"], ["data", "eda"], ["validate-ingestion"], ["ssl", "train"], ["ssl", "export"],
             ["ssl", "eval"], ["anomaly", "train", "--rebuild"], ["models", "download-text"], ["rag", "index"], ["rag", "eval"]]
    if args.replay:
        steps += [["replay", "calibrate"], ["replay", "eval"]]
    for step in steps:
        print(f"\n=== proofcell {' '.join(step)} ===", flush=True)
        code = main(step)
        if code:
            return code
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="proofcell", description="ProofCell AI: evidence-first invoice auditing")
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("info", help="environment / hardware / configuration check").set_defaults(fn=cmd_info)

    d = sub.add_parser("data", help="datasets")
    d.add_argument("action", choices=["generate", "scans", "download", "eda"])
    d.add_argument("--overwrite", action="store_true", help="replace an existing synthetic suite / scans")
    d.add_argument("--only", nargs="+", choices=["funsd", "finqa", "tatdqa", "doclaynet"])
    d.add_argument("--pages", type=int, default=600, help="DocLayNet pages to stream")
    d.add_argument("--tatdqa-train-docs", action="store_true", help="also fetch the 1.2 GB TAT-DQA train archive")
    d.set_defaults(fn=cmd_data)

    m = sub.add_parser("models", help="model downloads")
    m.add_argument("action", choices=["download-ocr", "download-text"])
    m.set_defaults(fn=cmd_models)

    i = sub.add_parser("ingest", help="ingest one document into the canonical schema")
    i.add_argument("file")
    i.add_argument("--enhance", choices=["none", "threshold", "ssl_dae"], default="none")
    i.add_argument("--out")
    i.set_defaults(fn=cmd_ingest)

    v = sub.add_parser("validate-ingestion", help="Phase 3 validation report")
    v.add_argument("--limit", type=int, help="only the first N scans (quick check)")
    v.set_defaults(fn=cmd_validate_ingestion)

    s = sub.add_parser("ssl", help="Phase 4 SSL-DAE")
    s.add_argument("action", choices=["train", "export", "eval"])
    s.add_argument("--profile", choices=["cpu_local", "colab_t4"])
    s.add_argument("--minutes", type=float, help="override the profile's time box")
    s.add_argument("--limit", type=int, help="eval: synthetic test scans")
    s.add_argument("--funsd-limit", type=int, help="eval: FUNSD pages")
    s.add_argument("--report-only", action="store_true", help="eval: re-summarise the saved per-page CSVs (no OCR)")
    s.set_defaults(fn=cmd_ssl)

    a = sub.add_parser("audit", help="three-way match one case")
    a.add_argument("case_id")
    a.add_argument("--scan", action="store_true", help="use the degraded invoice scan (OCR path)")
    a.add_argument("--enhance", choices=["none", "threshold", "ssl_dae"], default="none")
    a.add_argument("--json", action="store_true")
    a.add_argument("--isolated", action="store_true",
                   help="skip replaying earlier invoices (no duplicate-invoice check)")
    a.set_defaults(fn=cmd_audit)

    n = sub.add_parser("anomaly", help="Phase 5 ML anomaly detection")
    n.add_argument("action", choices=["train", "explain"])
    n.add_argument("case_id", nargs="?")
    n.add_argument("--rebuild", action="store_true", help="re-ingest all cases before training")
    n.set_defaults(fn=cmd_anomaly)

    g = sub.add_parser("rag", help="Phase 6 hybrid retrieval")
    g.add_argument("action", choices=["index", "search", "eval", "check"])
    g.add_argument("query", nargs="?")
    g.add_argument("--case", help="only this case")
    g.add_argument("--doc-type", choices=["work_order", "measurement_book", "invoice", "supplement"])
    g.add_argument("--mode", choices=["dense", "bm25", "rrf", "rerank"], help="default: rag.mode from the config")
    g.add_argument("-k", type=int, default=5)
    g.add_argument("--limit", type=int, help="eval: only the first N reports (quick check)")
    g.add_argument("--update", action="store_true", help="check: store the current result as the new baseline")
    g.set_defaults(fn=cmd_rag)

    q = sub.add_parser("ask", help="ask the audit agents a question")
    q.add_argument("question")
    q.add_argument("--case")
    q.add_argument("--scan", action="store_true", help="use the scanned invoice")
    q.add_argument("--json", action="store_true")
    q.set_defaults(fn=cmd_ask)

    y = sub.add_parser("replay", help="Phase 9 calibration and EXP-4")
    y.add_argument("action", choices=["calibrate", "eval"])
    y.add_argument("--limit", type=int, help="only the first N questions (quick check, no report)")
    y.add_argument("--shard", help="answer only part i of n, e.g. 2/4 (no fit, no report)")
    y.set_defaults(fn=cmd_replay)
    w = sub.add_parser("site", help="data and images of the public project site (site/)")
    w.add_argument("--parity", metavar="FILE", help="only write all 500 cases for site/engine.test.mjs")
    w.set_defaults(fn=cmd_site)
    x = sub.add_parser("exp5", help="EXP-5: RAG Replay with independent derivations")
    x.add_argument("action", choices=("prepare", "collect", "analyse", "evaluate"),
                   help="analyse: choose the method on dev. evaluate: grade the frozen method on test")
    x.add_argument("--work", metavar="DIR", help="folder with questions.json and the collected rows (analyse, evaluate)")
    x.add_argument("--split", choices=("dev", "test"), default="dev")
    x.add_argument("--shard", help="e.g. 2/16: only every 16th question, starting with the second")
    x.add_argument("--limit", type=int)
    x.set_defaults(fn=cmd_exp5)

    sub.add_parser("mcp", help="read-only MCP server on stdio").set_defaults(fn=cmd_mcp)

    u = sub.add_parser("user", help="accounts for the API")
    u.add_argument("action", choices=["add", "list"])
    u.add_argument("email", nargs="?")
    u.add_argument("--role", choices=["auditor", "reviewer", "admin"], default="auditor")
    u.set_defaults(fn=cmd_user)

    for name, fn, port in (("serve", cmd_serve, 8000), ("ui", cmd_ui, 8501)):
        w = sub.add_parser(name, help="REST API" if name == "serve" else "dashboard")
        w.add_argument("--host", default="127.0.0.1")
        w.add_argument("--port", type=int, default=port)
        w.set_defaults(fn=fn)

    r = sub.add_parser("reproduce", help="run every measured step in order")
    r.add_argument("--overwrite", action="store_true")
    r.add_argument("--replay", action="store_true", help="also EXP-4, which needs Ollama and several hours")
    r.set_defaults(fn=cmd_reproduce)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if getattr(args, "command", None) == "anomaly" and args.action == "explain" and not args.case_id:
        print("usage: proofcell anomaly explain CASE_ID", file=sys.stderr)
        return 2
    return int(args.fn(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
