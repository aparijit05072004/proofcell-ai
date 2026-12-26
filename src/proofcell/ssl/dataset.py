"""Unlabelled page pools and random patch sampling for SSL-DAE training.

Leakage rule: training pages come only from DocLayNet *train* pages and synthetic documents of
*train-split vendors*. Validation uses DocLayNet *validation* pages and *val-split vendors*.
Test vendors (whose scans are used in EXP-1) are never seen by the model.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from random import Random

import cv2
import numpy as np
import torch

from proofcell.core.config import Settings
from proofcell.core.logger import get_logger
from proofcell.data.scans import render_gray
from proofcell.ssl.corruptions import corrupt

log = get_logger("ssl.dataset")
DOCLAYNET_SPLIT = {"train": "train", "val": "validation"}


@dataclass
class Page:
    image: np.ndarray  # uint8 HxW, clean
    source: str  # 'doclaynet' | 'synthetic'
    scale: tuple[float, float]  # random up-scaling range applied before cropping


def load_pages(settings: Settings, split: str, max_doclaynet: int | None = None, max_synthetic: int = 120,
               seed: int = 42) -> list[Page]:
    rng = Random(f"{seed}-{split}")
    pages: list[Page] = []
    dln = settings.paths.raw_dir / "doclaynet"
    meta = dln / "pages.jsonl"
    if meta.exists():
        rows = [json.loads(line) for line in meta.read_text(encoding="utf-8").splitlines()]
        rows = [r for r in rows if r["split"] == DOCLAYNET_SPLIT[split]]
        rng.shuffle(rows)
        for r in rows[:max_doclaynet]:
            img = cv2.imread(str(dln / r["file"]), cv2.IMREAD_GRAYSCALE)
            if img is not None:
                # DocLayNet renders are ~120 dpi; the OCR path works at 200 dpi -> scale x1.3-2.0
                pages.append(Page(img, "doclaynet", (1.3, 2.0)))
    suite = settings.paths.synthetic_dir
    splits_csv = suite / "splits.csv"
    if splits_csv.exists():
        import csv

        with splits_csv.open(encoding="utf-8") as f:
            cases = [r["case_id"] for r in csv.DictReader(f) if r["split"] == split]
        pdfs = [p for cid in cases for p in sorted((suite / "cases" / cid).glob("*.pdf"))]
        rng.shuffle(pdfs)
        for pdf in pdfs[:max_synthetic]:
            pages.append(Page(render_gray(pdf, settings.ingestion.render_dpi), "synthetic", (0.9, 1.1)))
    counts = {s: sum(p.source == s for p in pages) for s in ("doclaynet", "synthetic")}
    log.info(f"SSL {split} pages: {counts}")
    if not pages:
        raise FileNotFoundError("No SSL pages: generate the synthetic suite and/or download DocLayNet first")
    return pages


class PatchSampler:
    """Random clean patches (text-biased) and their self-supervised corruptions."""

    def __init__(self, pages: list[Page], patch: int, mask_ratio=(0.15, 0.25), mask_block: int = 32,
                 min_ink: float = 0.02, seed: int = 42):
        self.pages, self.patch = pages, patch
        self.mask_ratio, self.mask_block, self.min_ink = tuple(mask_ratio), mask_block, min_ink
        self.rng = Random(seed)
        by_source: dict[str, list[int]] = {}
        for i, p in enumerate(pages):
            by_source.setdefault(p.source, []).append(i)
        self.by_source = list(by_source.values())  # balance sources regardless of their sizes

    def clean_patch(self) -> np.ndarray:
        for _ in range(20):
            page = self.pages[self.rng.choice(self.rng.choice(self.by_source))]
            s = self.rng.uniform(*page.scale)
            side = int(self.patch / s)
            h, w = page.image.shape
            if h < side or w < side:
                continue
            y, x = self.rng.randrange(0, h - side + 1), self.rng.randrange(0, w - side + 1)
            crop = page.image[y:y + side, x:x + side]
            if side != self.patch:
                crop = cv2.resize(crop, (self.patch, self.patch), interpolation=cv2.INTER_CUBIC)
            if (crop < 128).mean() >= self.min_ink or self.rng.random() < 0.1:  # keep a few blank-ish patches
                return crop
        return crop

    def batch(self, n: int) -> tuple[torch.Tensor, torch.Tensor]:
        clean = [self.clean_patch() for _ in range(n)]
        noisy = [corrupt(c, self.rng.randrange(1 << 30), self.mask_ratio, self.mask_block) for c in clean]

        def to_t(a: list[np.ndarray]) -> torch.Tensor:
            return torch.from_numpy(np.stack(a)[:, None].astype(np.float32) / 255.0)

        return to_t(noisy), to_t(clean)

    def fixed_set(self, n: int, seed: int = 7) -> tuple[torch.Tensor, torch.Tensor]:
        """A deterministic validation set (same patches and corruptions every epoch)."""
        state = self.rng.getstate()
        self.rng.seed(seed)
        out = self.batch(n)
        self.rng.setstate(state)
        return out
