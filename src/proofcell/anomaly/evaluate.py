"""EXP-3 (Blueprint Phase 12 matrix): Rules-only vs Isolation Forest vs XGBoost vs hybrids.

Protocol: fit on train (IF on clean train rows only), early-stop + pick thresholds on val,
report once on the untouched test split. Vendor-cluster bootstrap CIs and McNemar's exact
test quantify uncertainty; a vendor-grouped 5-fold CV over all 500 cases adds a more stable
threshold-free (PR-AUC) estimate because the test split is small.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve
from sklearn.model_selection import GroupKFold
from xgboost import XGBClassifier

from proofcell.anomaly.dataset import build_case_table, with_labels
from proofcell.anomaly.features import FEATURES
from proofcell.anomaly.ml_detector import AnomalyDetector
from proofcell.anomaly.shap_explainer import explain_row, plot_case, plot_summary
from proofcell.core.config import Settings
from proofcell.core.logger import get_logger
from proofcell.core.tracking import mlflow_run
from proofcell.eval.metrics import classification, cluster_bootstrap, mcnemar_exact

log = get_logger("anomaly.evaluate")
METHODS = ["rules", "iforest", "xgboost", "rules+iforest", "rules+xgboost"]


def method_outputs(df: pd.DataFrame, det: AnomalyDetector) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """method -> (binary prediction, continuous score)."""
    t = det.thresholds
    rule = df["rule_flag"].to_numpy(int)
    s_if, s_x = df["if_score"].to_numpy(), df["xgb_prob"].to_numpy()
    h_if, h_x = np.maximum(rule, s_if), np.maximum(rule, s_x)
    return {
        "rules": (rule, rule.astype(float)),
        "iforest": ((s_if >= t["iforest"]).astype(int), s_if),
        "xgboost": ((s_x >= t["xgboost"]).astype(int), s_x),
        "rules+iforest": ((h_if >= t["hybrid_iforest"]).astype(int), h_if),
        "rules+xgboost": ((h_x >= t["hybrid_xgb"]).astype(int), h_x),
    }


def per_group_recall(df: pd.DataFrame, pred: np.ndarray, column: str) -> dict[str, float]:
    out = {}
    for name, idx in df.groupby(column).indices.items():
        out[name] = round(float(pred[idx].mean()), 3)
    return out


def grouped_cv(df: pd.DataFrame, det: AnomalyDetector, folds: int = 5) -> dict[str, float]:
    x, y, groups = df[FEATURES].astype(float).to_numpy(), df["y"].to_numpy(int), df["vendor"].to_numpy()
    rule = df["rule_flag"].to_numpy(int)
    oof_if, oof_x = np.zeros(len(df)), np.zeros(len(df))
    n_trees = max(det.meta.get("best_iteration", 150) + 1, 50)
    params = {k: v for k, v in det.xgb_params.items() if k not in ("early_stopping_rounds", "n_estimators")}
    for tr, te in GroupKFold(n_splits=folds).split(x, y, groups):
        clean = tr[y[tr] == 0]
        imp = SimpleImputer(strategy="median").fit(x[clean])
        forest = IsolationForest(random_state=det.seed, **det.iforest_params).fit(imp.transform(x[clean]))
        oof_if[te] = -forest.score_samples(imp.transform(x[te]))
        pos, neg = y[tr].sum(), (y[tr] == 0).sum()
        model = XGBClassifier(**params, n_estimators=n_trees, scale_pos_weight=neg / max(pos, 1),
                              random_state=det.seed, n_jobs=2, tree_method="hist").fit(x[tr], y[tr])
        oof_x[te] = model.predict_proba(x[te])[:, 1]
    return {"rules": float(average_precision_score(y, rule)),
            "iforest": float(average_precision_score(y, oof_if)),
            "xgboost": float(average_precision_score(y, oof_x)),
            "rules+iforest": float(average_precision_score(y, np.maximum(rule, oof_if))),
            "rules+xgboost": float(average_precision_score(y, np.maximum(rule, oof_x)))}


def _pr_plot(df: pd.DataFrame, outputs: dict, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    for name, (_, score) in outputs.items():
        p, r, _ = precision_recall_curve(df["y"], score)
        ax.step(r, p, where="post", label=f"{name} (AP={average_precision_score(df['y'], score):.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("EXP-3 precision-recall, test split")
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def run_phase5(settings: Settings, rebuild: bool = False) -> dict:
    processed, reports = settings.paths.processed_dir, settings.paths.reports_dir
    feats_path = processed / "features.csv"
    if rebuild or not feats_path.exists():
        log.info("Building case table (ingestion -> rules -> features) for all cases")
        table = build_case_table(settings, findings_dir=processed / "findings")
        processed.mkdir(parents=True, exist_ok=True)
        table.to_csv(feats_path, index=False)
    table = pd.read_csv(feats_path, dtype={"case_id": str, "vendor": str})
    df = with_labels(table, settings.paths.synthetic_dir)
    train, val, test = (df[df["split"] == s].copy() for s in ("train", "val", "test"))
    cfg = settings.anomaly
    det = AnomalyDetector(cfg.iforest, cfg.xgboost, settings.seed).fit(train, val)
    det.save(settings.paths.models_dir / "anomaly")
    df = df.join(det.score(df))
    results: dict = {"generated_at": datetime.now(UTC).isoformat(timespec="seconds"), "thresholds": det.thresholds,
                     "detector": det.meta, "splits": {}}
    for split in ("val", "test"):
        part = df[df["split"] == split].reset_index(drop=True)
        outputs = method_outputs(part, det)
        results["splits"][split] = {
            "n": len(part), "positives": int(part["y"].sum()),
            "rule_status_counts": part["rule_status"].value_counts().to_dict(),
            "methods": {m: {**classification(part["y"], pred, score),
                            "recall_by_category": per_group_recall(part[part["y"] == 1].reset_index(drop=True),
                                                                   pred[part["y"].to_numpy() == 1], "category")}
                        for m, (pred, score) in outputs.items()},
            "recall_by_scenario": {m: per_group_recall(part, pred, "scenario") for m, (pred, _) in outputs.items()},
        }
    test = df[df["split"] == "test"].reset_index(drop=True)
    outputs = method_outputs(test, det)
    y = test["y"].to_numpy(int)
    (h_pred, h_score), (r_pred, r_score) = outputs["rules+xgboost"], outputs["rules"]
    results["significance"] = {
        "f1_gain_hybrid_minus_rules": cluster_bootstrap(test["vendor"], lambda i: f1_score(y[i], h_pred[i], zero_division=0)
                                                        - f1_score(y[i], r_pred[i], zero_division=0), cfg.bootstrap_resamples, settings.seed),
        "prauc_gain_hybrid_minus_rules": cluster_bootstrap(test["vendor"], lambda i: average_precision_score(y[i], h_score[i])
                                                           - average_precision_score(y[i], r_score[i]) if len(set(y[i])) > 1 else np.nan,
                                                           cfg.bootstrap_resamples, settings.seed),
        "mcnemar_rules_vs_hybrid": mcnemar_exact(y, r_pred, h_pred),
    }
    results["grouped_cv_pr_auc_all_500"] = grouped_cv(df, det)
    figures = reports / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    _pr_plot(test, outputs, figures / "exp3_pr_curves.png")
    plot_summary(det.xgb, test, figures / "shap_summary_test.png")
    examples = {"PC-0001 (anchor)": df[df["case_id"] == "PC-0001"]}
    for scen in ("rate_spike", "quantity_spike", "near_threshold"):
        hit = test[test["scenario"] == scen].head(1)
        if len(hit):
            examples[f"{hit['case_id'].iloc[0]} ({scen})"] = hit
    results["shap_examples"] = {}
    for label, row in examples.items():
        exp = explain_row(det.xgb, row)
        exp["xgb_prob"] = round(float(row["xgb_prob"].iloc[0]), 4)
        results["shap_examples"][label] = exp
        plot_case(exp, f"SHAP - {label}, P(anomaly)={exp['xgb_prob']}", figures / f"shap_{label.split()[0]}.png")
    (reports / "metrics").mkdir(parents=True, exist_ok=True)
    (reports / "metrics" / "anomaly.json").write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    df.to_csv(processed / "anomaly_scores.csv", index=False)
    write_report(results, reports / "phase5_anomaly_report.md")
    with mlflow_run("phase5-anomaly", "exp3", {"phase": "5"}) as run:
        if run is not None:
            import mlflow

            mlflow.log_params({f"xgb_{k}": v for k, v in cfg.xgboost.items()} | {"seed": settings.seed})
            mlflow.log_params({f"thr_{k}": round(v, 4) for k, v in det.thresholds.items()})
            for m, vals in results["splits"]["test"]["methods"].items():
                mlflow.log_metrics({f"test_{m.replace('+', '_')}_{k}": vals[k] for k in ("precision", "recall", "f1", "fpr", "pr_auc") if k in vals})
            mlflow.log_artifact(str(reports / "metrics" / "anomaly.json"))
            mlflow.log_artifacts(str(figures), "figures")
    return results


def write_report(r: dict, path: Path) -> None:
    t = r["splits"]["test"]
    lines = ["# Phase 5 - Anomaly detection report (EXP-3)", "",
             f"Generated {r['generated_at']} by `proofcell anomaly train` - every number below is computed, not typed.", "",
             f"Test split: {t['n']} cases ({t['positives']} anomalous) from vendors never seen in training. "
             f"Rule engine outcomes on test: {t['rule_status_counts']}.", "",
             "## Test-split comparison", "", "| Method | Precision | Recall | F1 | PR-AUC | FPR |", "|---|---|---|---|---|---|"]
    for m in METHODS:
        v = t["methods"][m]
        lines.append(f"| {m} | {v['precision']:.3f} | {v['recall']:.3f} | {v['f1']:.3f} | {v.get('pr_auc', float('nan')):.3f} | {v['fpr']:.3f} |")
    lines += ["", "## Recall by anomaly category (test)", "", "| Method | " + " | ".join(sorted(t["methods"]["rules"]["recall_by_category"])) + " |",
              "|---|" + "---|" * len(t["methods"]["rules"]["recall_by_category"])]
    for m in METHODS:
        rc = t["methods"][m]["recall_by_category"]
        lines.append(f"| {m} | " + " | ".join(f"{rc[k]:.2f}" for k in sorted(rc)) + " |")
    s = r["significance"]
    f1g, apg, mc = s["f1_gain_hybrid_minus_rules"], s["prauc_gain_hybrid_minus_rules"], s["mcnemar_rules_vs_hybrid"]
    lines += ["", "## Significance (rules+xgboost vs rules-only, test split)", "",
              f"- F1 gain: {f1g['mean']:+.3f}, 95% vendor-cluster bootstrap CI [{f1g['ci95'][0]:+.3f}, {f1g['ci95'][1]:+.3f}]",
              f"- PR-AUC gain: {apg['mean']:+.3f}, 95% CI [{apg['ci95'][0]:+.3f}, {apg['ci95'][1]:+.3f}]",
              f"- McNemar exact: hybrid-only correct {mc['only_b_correct']}, rules-only correct {mc['only_a_correct']}, p = {mc['p_value']:.4g}",
              "", "## Vendor-grouped 5-fold CV over all 500 cases (out-of-fold PR-AUC)", "",
              "| Method | PR-AUC |", "|---|---|"]
    lines += [f"| {m} | {v:.3f} |" for m, v in r["grouped_cv_pr_auc_all_500"].items()]
    lines += ["", "## SHAP explanations", "", "![global](figures/shap_summary_test.png)", ""]
    for label, e in r["shap_examples"].items():
        top = ", ".join(f"`{c['feature']}={c['value']}` ({c['share_of_abs']:.0%})" for c in e["contributions"][:3])
        lines.append(f"- **{label}** - P(anomaly) = {e['xgb_prob']}; top drivers: {top}")
    lines += ["", "![pr](figures/exp3_pr_curves.png)", "",
              "## Reading these results honestly", "",
              "- The suite is synthetic and balanced (50% positives); real audits have <5% anomalies, so precision here "
              "is optimistic. PR-AUC and per-category recall are the more transferable numbers.",
              "- Rules are exact for calculation and documentation issues by construction. The ML layer's job is the "
              "`suspected_anomaly` category (behavioural patterns with internally consistent arithmetic).",
              "- The test split holds 15 vendors; confidence intervals are wide. Treat the grouped CV as the stabler estimate.",
              "- ML flags are 'suspected anomaly - human review', never a confirmed finding."]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
