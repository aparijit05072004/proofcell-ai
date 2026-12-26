"""Retrieval-trace anomaly detection (Blueprint Phase 9, stage 4).

A tiny autoencoder learns what the trace of a successful retrieval looks like (scores, gaps, agreement
between rankers). A trace it cannot reconstruct is unusual, e.g. a flat similarity profile, which often means
the needed document is not there.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from proofcell.rag.retriever import Hit

TRACE_FEATURES = ["top1_cosine", "cosine_gap_1_5", "cosine_std", "top1_rerank", "rerank_gap_1_2", "bm25_top1_log",
                  "ranker_agreement", "min_ocr_confidence", "n_hits"]


def trace_features(hits: list[Hit], top: int = 5) -> np.ndarray:
    """Only the first `top` hits count: a replay fetches more, and size alone must not look like an anomaly."""
    hits = hits[:top]
    cos = sorted((h.dense_score for h in hits if h.dense_score is not None), reverse=True) or [0.0]
    rer = sorted((h.rerank_score for h in hits if h.rerank_score is not None), reverse=True) or [0.0]
    bm = max((h.bm25_score or 0.0 for h in hits), default=0.0)
    both = sum(h.dense_rank is not None and h.bm25_rank is not None for h in hits)
    return np.array([cos[0], cos[0] - cos[min(4, len(cos) - 1)], float(np.std(cos)), rer[0],
                     rer[0] - rer[1] if len(rer) > 1 else rer[0], float(np.log1p(bm)), both / max(len(hits), 1),
                     min((h.chunk.ocr_confidence for h in hits), default=0.0), float(len(hits))])


class TraceModel:
    def __init__(self, seed: int = 42):
        self.seed = seed
        self.mean, self.scale = np.zeros(len(TRACE_FEATURES)), np.ones(len(TRACE_FEATURES))
        self.weights: list[np.ndarray] = []
        self.biases: list[np.ndarray] = []
        self.reference = np.zeros(1)

    def fit(self, good: np.ndarray) -> TraceModel:
        scaler = StandardScaler().fit(good)
        self.mean, self.scale = scaler.mean_, scaler.scale_
        x = scaler.transform(good)
        net = MLPRegressor(hidden_layer_sizes=(6, 3, 6), activation="tanh", alpha=1e-3, max_iter=1500, solver="lbfgs",
                           random_state=self.seed)
        with warnings.catch_warnings():  # reaching max_iter is fine: the error ranking is what matters
            warnings.simplefilter("ignore", ConvergenceWarning)
            net.fit(x, x)
        self.weights, self.biases = net.coefs_, net.intercepts_
        self.reference = np.sort(self._error(good))
        return self

    def _error(self, x: np.ndarray) -> np.ndarray:
        z = np.clip((np.atleast_2d(x) - self.mean) / self.scale, -8, 8)
        out = z
        for i, (w, b) in enumerate(zip(self.weights, self.biases, strict=True)):
            out = out @ w + b
            if i < len(self.weights) - 1:
                out = np.tanh(out)
        return ((out - z) ** 2).mean(axis=1)

    def score(self, x: np.ndarray) -> np.ndarray:
        """S_trace in [0, 1]: the share of successful traces that were at least as unusual as this one."""
        return 1.0 - np.searchsorted(self.reference, self._error(x), side="left") / max(len(self.reference), 1)

    def save(self, path: Path) -> None:
        """Plain JSON: readable, diffable, and loading it cannot execute code as a pickle could."""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({
            "features": TRACE_FEATURES, "mean": self.mean.tolist(), "scale": self.scale.tolist(),
            "weights": [w.tolist() for w in self.weights], "biases": [b.tolist() for b in self.biases],
            "reference": np.round(self.reference, 6).tolist()}), encoding="utf-8")

    @staticmethod
    def load(path: Path) -> TraceModel:
        d = json.loads(path.read_text(encoding="utf-8"))
        if d["features"] != TRACE_FEATURES:
            raise ValueError(f"{path} was fitted on other trace features: run `proofcell replay calibrate`")
        m = TraceModel()
        m.mean, m.scale, m.reference = np.array(d["mean"]), np.array(d["scale"]), np.array(d["reference"])
        m.weights, m.biases = [np.array(w) for w in d["weights"]], [np.array(b) for b in d["biases"]]
        return m
