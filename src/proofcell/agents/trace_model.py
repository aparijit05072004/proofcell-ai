"""Retrieval-trace anomaly detection (Blueprint Phase 9, stage 4).

A tiny autoencoder learns what the trace of a successful retrieval looks like (scores, gaps, agreement
between rankers). A trace it cannot reconstruct is unusual, e.g. a flat similarity profile, which often means
the needed document is not there.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import joblib
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from proofcell.rag.retriever import Hit

TRACE_FEATURES = ["top1_cosine", "cosine_gap_1_5", "cosine_std", "top1_rerank", "rerank_gap_1_2", "bm25_top1_log",
                  "ranker_agreement", "min_ocr_confidence", "n_hits"]


def trace_features(hits: list[Hit]) -> np.ndarray:
    cos = sorted((h.dense_score for h in hits if h.dense_score is not None), reverse=True) or [0.0]
    rer = sorted((h.rerank_score for h in hits if h.rerank_score is not None), reverse=True) or [0.0]
    bm = max((h.bm25_score or 0.0 for h in hits), default=0.0)
    both = sum(h.dense_rank is not None and h.bm25_rank is not None for h in hits)
    return np.array([cos[0], cos[0] - cos[min(4, len(cos) - 1)], float(np.std(cos)), rer[0],
                     rer[0] - rer[1] if len(rer) > 1 else rer[0], float(np.log1p(bm)), both / max(len(hits), 1),
                     min((h.chunk.ocr_confidence for h in hits), default=0.0), float(len(hits))])


class TraceModel:
    def __init__(self, seed: int = 42):
        self.scaler = StandardScaler()
        self.net = MLPRegressor(hidden_layer_sizes=(6, 3, 6), activation="tanh", alpha=1e-3, max_iter=1500, solver="lbfgs",
                                random_state=seed)
        self.reference = np.zeros(1)

    def fit(self, good: np.ndarray) -> TraceModel:
        x = self.scaler.fit_transform(good)
        with warnings.catch_warnings():  # reaching max_iter is fine: the error ranking is what matters
            warnings.simplefilter("ignore", ConvergenceWarning)
            self.net.fit(x, x)
        self.reference = np.sort(self._error(good))
        return self

    def _error(self, x: np.ndarray) -> np.ndarray:
        z = np.clip(self.scaler.transform(np.atleast_2d(x)), -8, 8)
        return ((self.net.predict(z) - z) ** 2).mean(axis=1)

    def score(self, x: np.ndarray) -> np.ndarray:
        """S_trace in [0, 1]: the share of successful traces that were at least as unusual as this one."""
        return 1.0 - np.searchsorted(self.reference, self._error(x), side="left") / max(len(self.reference), 1)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path: Path) -> TraceModel:
        return joblib.load(path)
