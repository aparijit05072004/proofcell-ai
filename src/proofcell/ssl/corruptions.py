"""Self-supervised corruptions: clean patch -> (corrupted input, clean target). No labels needed.

The pretext task combines masked-block inpainting (15-25 % of 32x32 blocks) with the scan
degradations OCR meets in practice: sensor noise, defocus/motion blur, uneven illumination,
JPEG artefacts and salt-and-pepper specks. Masking forces the encoder to model document
structure (strokes, digits, rulings) rather than just smoothing.

The parameters are drawn independently of `proofcell.data.scans` (which makes the evaluation
scans). The two are the same family of degradations, so EXP-1 also reports real FUNSD scans as an
out-of-distribution check.
"""

from __future__ import annotations

from random import Random

import cv2
import numpy as np


def mask_blocks(img: np.ndarray, rng: Random, ratio: tuple[float, float], block: int) -> np.ndarray:
    h, w = img.shape
    gh, gw = max(1, h // block), max(1, w // block)
    n = max(1, round(rng.uniform(*ratio) * gh * gw))
    out = img.copy()
    fill = int(np.median(img))
    for idx in rng.sample(range(gh * gw), n):
        y, x = (idx // gw) * block, (idx % gw) * block
        out[y:y + block, x:x + block] = fill
    return out


def shading(img: np.ndarray, rng: Random) -> np.ndarray:
    h, w = img.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    angle = rng.uniform(0, 2 * np.pi)
    ramp = (np.cos(angle) * xx / w + np.sin(angle) * yy / h)
    ramp = (ramp - ramp.min()) / (np.ptp(ramp) + 1e-6)
    dark = rng.uniform(0.05, 0.35)
    return np.clip(img.astype(np.float32) * (1 - dark * ramp), 0, 255).astype(np.uint8)


def blur(img: np.ndarray, rng: Random) -> np.ndarray:
    if rng.random() < 0.3:  # motion blur
        k = rng.choice([3, 5, 7])
        kernel = np.zeros((k, k), np.float32)
        kernel[k // 2, :] = 1.0 / k
        rot = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), rng.uniform(0, 180), 1.0)
        kernel = cv2.warpAffine(kernel, rot, (k, k))
        return cv2.filter2D(img, -1, kernel / max(kernel.sum(), 1e-6))
    return cv2.GaussianBlur(img, (0, 0), rng.uniform(0.5, 1.4))


def noise(img: np.ndarray, rng: Random, seed: int) -> np.ndarray:
    g = np.random.default_rng(seed)
    out = img.astype(np.float32) + g.normal(0, rng.uniform(3, 14), img.shape)
    if rng.random() < 0.5:
        sp = g.random(img.shape)
        amount = rng.uniform(0.001, 0.01)
        out[sp < amount / 2] = 0
        out[sp > 1 - amount / 2] = 255
    return np.clip(out, 0, 255).astype(np.uint8)


def jpeg(img: np.ndarray, rng: Random) -> np.ndarray:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(35, 85)])
    return cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE) if ok else img


def corrupt(clean: np.ndarray, seed: int, mask_ratio: tuple[float, float] = (0.15, 0.25), mask_block: int = 32,
            p_mask: float = 0.6) -> np.ndarray:
    """uint8 HxW clean patch -> uint8 corrupted patch (same shape). Deterministic for a given seed."""
    rng = Random(seed)
    x = clean
    if rng.random() < 0.6:
        x = shading(x, rng)
    if rng.random() < 0.8:
        x = blur(x, rng)
    if rng.random() < 0.9:
        x = noise(x, rng, seed)
    if rng.random() < 0.7:
        x = jpeg(x, rng)
    if rng.random() < p_mask:
        x = mask_blocks(x, rng, mask_ratio, mask_block)
    return x
