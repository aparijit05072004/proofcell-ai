"""EXP-5, analysis: choose the method on dev by a fixed rule, freeze it, then grade it once on test.

Selection rule (committed before the dev collection was complete, so before any comparison could be read):
every candidate gets a grouped cross-validated net benefit at the release threshold of 2/3. Of all candidates within
`CLOSE` of the best one, the method with the fewest model calls wins, then the one with the fewest features, then the
one with the higher net benefit.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from proofcell.agents.verify import UNRESOLVED
from proofcell.core.config import Settings
from proofcell.eval.exp5 import CANDIDATES, SAMPLES, candidate_answer, compare, folder, load_rows
from proofcell.eval.metrics import cluster_bootstrap
from proofcell.eval.replay import ARMS, WRONG_ANSWER_COST, ece, fit_weights, grade, pick_l2, summarise

CLOSE = 0.01  # one point of net benefit per 100 questions
LOW = WRONG_ANSWER_COST / (1 + WRONG_ANSWER_COST)
CALLS = {"samples": SAMPLES, "page": 1, "second": 1, "single": 1, "p_yes": 1}


def calls(model: str, answer: str) -> int:
    """Model calls per question. A majority needs every vote."""
    votes = sum(CALLS.get(c, 0) for c in CANDIDATES[model] if c != "p_yes") if answer == "draft" else SAMPLES + 3
    return 1 + votes + ("p_yes" in CANDIDATES[model])


def choose(table: list[dict]) -> dict:
    best = max(r["net_benefit"] for r in table)
    close = [r for r in table if r["net_benefit"] >= best - CLOSE]
    return min(close, key=lambda r: (calls(r["model"], r["answer"]), len(CANDIDATES[r["model"]]), -r["net_benefit"]))


def fit(rows: list[dict], model: str, answer: str) -> dict:
    cols, used = CANDIDATES[model], [(r, a) for r in rows if (a := candidate_answer(r, answer == "majority")) and a["from"]]
    x, y = np.array([[a["x"][c] for c in cols] for _, a in used]), np.array([float(a["correct"]) for _, a in used])
    w, bias = fit_weights(x, y, pick_l2(x, y, [r["group"] for r, _ in used]))
    return {"model": model, "answer": answer, "features": cols, "weights": [round(float(v), 4) for v in w], "bias": round(float(bias), 4),
            "low": round(LOW, 4), "calls": calls(model, answer)}


def release(row: dict, method: dict) -> dict:
    """What the frozen method does with one question, in the shape that EXP-4's grader reads."""
    a, p = candidate_answer(row, method["answer"] == "majority"), 0.0
    if a and a["from"]:
        z = sum(w * a["x"][c] for w, c in zip(method["weights"], method["features"], strict=True)) + method["bias"]
        p = float(1 / (1 + np.exp(-z)))
    go = p >= method["low"]
    return {"answer": a["answer"] if go else "", "released": go, "confidence": p, "seconds": None, "supported": None, "causes": [],
            "asserted_figure": bool(a and a["from"]), "would_be_correct": bool(a and a["correct"])}


def arms(row: dict, method: dict) -> dict:
    base = row["attempts"]["base"]
    drafted = bool(base["answer"]) and base["evidence_found"] and UNRESOLVED not in base["answer"]
    math = {"answer": base["answer"] if drafted else "", "released": drafted, "seconds": base["seconds"], "supported": None}
    return {k: row[k] for k in ("qid", "kind", "group", "answerable", "question", "gold")} | {
        "single": row["single"], "math": math, "replay": release(row, method)}


def analyse(s: Settings, work: Path | None = None) -> dict:
    """Dev only: compare, choose, fit on all dev answers, freeze."""
    work = work or folder(s, "dev")
    rows = _complete(work)
    table = compare(rows)
    pick = choose(table)
    method = fit(rows, pick["model"], pick["answer"])
    out = {"questions": len(rows), "answerable": sum(r["answerable"] for r in rows), "companies": len({r["group"] for r in rows}),
           "baseline": {a: v for a, v in summarise([arms(r, method) for r in rows], s)["overall"].items() if a != "replay"},
           "candidates": table, "chosen": pick, "method": method}
    (s.paths.reports_dir / "metrics" / "exp5_dev.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    return out


def evaluate(s: Settings, work: Path | None = None) -> dict:
    """Test, once: the frozen method against the single LLM, with the statistics of EXP-4 and an interval for the net benefit."""
    metrics = s.paths.reports_dir / "metrics"
    method = json.loads((metrics / "exp5_dev.json").read_text(encoding="utf-8"))["method"]
    rows = _complete(work or folder(s, "test"))
    data = [arms(r, method) for r in rows]
    result = summarise(data, s)
    result.pop("h3_supported")
    for k in ("replay_causes", "writer"):
        result.pop(k)
    groups = np.array([d["group"] for d in data])
    gain = {a: np.array([g["correct"] - WRONG_ANSWER_COST * g["hallucinated"] for g in (grade(d[a], d) for d in data)], float) for a in ARMS}

    def interval(v: np.ndarray) -> dict:
        ci = cluster_bootstrap(groups, lambda i: float(v[i].mean()), s.anomaly.bootstrap_resamples, s.seed)["ci95"]
        return {"mean": float(v.mean()), "ci95": ci}

    result["net_benefit"] = {"confirmed": interval(gain["replay"]), "minus_single": interval(gain["replay"] - gain["single"]),
                             "minus_math": interval(gain["replay"] - gain["math"])}
    main = result["replay_vs_single"]
    result["conditions"] = {"hallucination_rate": main["hallucination_rate"]["ci95"][1] < 0,
                            "abstention_accuracy": main["abstention_accuracy"]["ci95"][0] > 0,
                            "net_benefit": result["net_benefit"]["confirmed"]["ci95"][0] > 0}
    result["h3b_supported"] = all(result["conditions"].values())
    seen = [d["replay"] for d in data if d["replay"]["asserted_figure"]]
    p, y = np.array([r["confidence"] for r in seen]), np.array([float(r["would_be_correct"]) for r in seen])
    result["confidence"] = {"asserted": len(seen), "auroc": float(roc_auc_score(y, p)), "ece": ece(p, y),
                            "curve": [{"threshold": t, "released": int((p >= t).sum()), "wrong_share": float(1 - y[p >= t].mean()) if (p >= t).any() else None}
                                      for t in (0.0, 0.4, 0.5, 0.6, method["low"], 0.7, 0.8, 0.9)]}
    result["method"], result["companies"] = method, len(set(groups))
    (metrics / "exp5_confirm.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    with (metrics / "exp5_rows.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for d in data:
            f.write(json.dumps({k: d[k] for k in ("qid", "kind", "answerable", "question", "gold")} | {
                a: {k: grade(d[a], d)[k] for k in ("answer", "asserted", "correct")} for a in ARMS}
                | {"confidence": round(d["replay"]["confidence"], 4)}, ensure_ascii=False) + "\n")
    return result


def _complete(work: Path) -> list[dict]:
    rows, n = load_rows(work), len(json.loads((work / "questions.json").read_text(encoding="utf-8")))
    if len(rows) != n:  # gaps are not random: a model crashes on the long questions first
        raise SystemExit(f"{n - len(rows)} of {n} questions have no complete answer. Continue the collection first (workflow input `resume`).")
    return rows
