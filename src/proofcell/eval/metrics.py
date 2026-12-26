"""Evaluation metrics and significance tests used by EXP-1 (OCR) and EXP-3 (anomaly).

Rule from the blueprint: never fabricate numbers. Everything here is computed from saved
predictions, and every comparison carries a confidence interval or an exact test.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence

import numpy as np
from rapidfuzz.distance import Levenshtein
from scipy.stats import binomtest
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score

_NUM = re.compile(r"\d[\d,]*\.?\d*")


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def cer_counts(prediction: str, reference: str) -> tuple[int, int]:
    """(edit distance, reference length) at character level."""
    p, r = _norm(prediction), _norm(reference)
    return Levenshtein.distance(p, r), len(r)


def wer_counts(prediction: str, reference: str) -> tuple[int, int]:
    p, r = _norm(prediction).split(), _norm(reference).split()
    return Levenshtein.distance(p, r), len(r)


def numeric_tokens(text: str) -> list[str]:
    return [t.rstrip(".,") for t in _NUM.findall(text) if any(ch.isdigit() for ch in t)]


def classification(y_true: Sequence[int], y_pred: Sequence[int], score: Sequence[float] | None = None) -> dict:
    y_true, y_pred = np.asarray(y_true, int), np.asarray(y_pred, int)
    neg = (y_true == 0).sum()
    out = {
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "fpr": float(((y_pred == 1) & (y_true == 0)).sum() / neg) if neg else 0.0,
        "tp": int(((y_pred == 1) & (y_true == 1)).sum()), "fp": int(((y_pred == 1) & (y_true == 0)).sum()),
        "fn": int(((y_pred == 0) & (y_true == 1)).sum()), "tn": int(((y_pred == 0) & (y_true == 0)).sum()),
    }
    if score is not None and len(set(y_true.tolist())) > 1:
        out["pr_auc"] = float(average_precision_score(y_true, np.asarray(score, float)))
    return out


def best_f1_threshold(y_true: Sequence[int], score: Sequence[float]) -> float:
    """Threshold maximising F1 (chosen on validation data only)."""
    y, s = np.asarray(y_true, int), np.asarray(score, float)
    candidates = np.unique(s)
    best_t, best_f = 0.5, -1.0
    for t in candidates:
        f = f1_score(y, (s >= t).astype(int), zero_division=0)
        if f > best_f:
            best_t, best_f = float(t), f
    return best_t


def cluster_bootstrap(groups: Sequence[str], stat: Callable[[np.ndarray], float], n: int = 2000, seed: int = 42) -> dict:
    """Resample whole groups (vendors) with replacement; returns mean and 95% percentile CI."""
    groups = np.asarray(groups)
    unique = np.unique(groups)
    index = {g: np.flatnonzero(groups == g) for g in unique}
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n):
        picked = rng.choice(unique, size=len(unique), replace=True)
        idx = np.concatenate([index[g] for g in picked])
        v = stat(idx)
        if np.isfinite(v):
            values.append(v)
    arr = np.asarray(values)
    return {"mean": float(arr.mean()), "ci95": [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))],
            "p_le_zero": float((arr <= 0).mean()), "resamples": len(arr)}


def mcnemar_exact(y_true: Sequence[int], pred_a: Sequence[int], pred_b: Sequence[int]) -> dict:
    y, a, b = (np.asarray(x, int) for x in (y_true, pred_a, pred_b))
    a_ok, b_ok = a == y, b == y
    only_b = int((~a_ok & b_ok).sum())
    only_a = int((a_ok & ~b_ok).sum())
    n = only_a + only_b
    p = float(binomtest(min(only_a, only_b), n, 0.5).pvalue) if n else 1.0
    return {"only_a_correct": only_a, "only_b_correct": only_b, "p_value": p}
