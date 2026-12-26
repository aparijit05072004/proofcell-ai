"""BM25 (Robertson/Lucene idf) over a sparse term matrix.

The tokeniser is written for audit text: `INV-2026-0412` stays one token (and is also indexed by its
parts), and amounts are normalised so that `12,00,000.00`, `1,200,000` and `1200000` are one term.
"""

from __future__ import annotations

import re
from collections import Counter

import numpy as np
from scipy import sparse

_TOKEN = re.compile(r"\d[\d,]*(?:\.\d+)?|[^\W_]+(?:[-/][^\W_]+)*", re.UNICODE)
_STOP = frozenset(["a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have", "in", "is", "it", "its", "of", "on", "or", "that", "the", "this", "to", "was", "were", "what", "which", "who", "will", "with", "how", "did", "does", "do"])


def tokenize(text: str) -> list[str]:
    out = []
    for tok in _TOKEN.findall(text.casefold()):
        if tok[0].isdigit() and re.fullmatch(r"[\d,]+(?:\.\d+)?", tok):
            number = tok.replace(",", "")
            out.append(number.rstrip("0").rstrip(".") if "." in number else number)
        elif tok not in _STOP:
            out.append(tok)
            if "-" in tok or "/" in tok:
                out += [p for p in re.split(r"[-/]", tok) if p and p not in _STOP]
    return out


class BM25:
    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.vocab: dict[str, int] = {}
        rows, cols, freqs, lengths = [], [], [], []
        for i, text in enumerate(texts):
            counts = Counter(tokenize(text))
            lengths.append(sum(counts.values()))
            for term, tf in counts.items():
                rows.append(i)
                cols.append(self.vocab.setdefault(term, len(self.vocab)))
                freqs.append(tf)
        n = len(texts)
        self.n = n
        if not n or not freqs:
            self.weights = sparse.csc_matrix((n, max(len(self.vocab), 1)))
            return
        tf, row, col = np.array(freqs, float), np.array(rows), np.array(cols)
        length = np.array(lengths, float)
        df = np.bincount(col, minlength=len(self.vocab))
        idf = np.log(1 + (n - df + 0.5) / (df + 0.5))
        denom = tf + k1 * (1 - b + b * length[row] / length.mean())
        self.weights = sparse.csc_matrix((idf[col] * tf * (k1 + 1) / denom, (row, col)), shape=(n, len(self.vocab)))

    def scores(self, query: str) -> np.ndarray:
        cols = [self.vocab[t] for t in dict.fromkeys(tokenize(query)) if t in self.vocab]
        if not cols:
            return np.zeros(self.n)
        return np.asarray(self.weights[:, cols].sum(axis=1)).ravel()
