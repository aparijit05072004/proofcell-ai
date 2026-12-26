"""OpenCV scan preprocessing: deskew with an invertible transform, and the thresholding baseline.

Deskew returns the forward affine so every OCR box can be mapped back onto the ORIGINAL scan:
the auditor always sees the untouched image, so provenance must live in its coordinates.
"""

from __future__ import annotations

import cv2
import numpy as np


def to_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY if img.shape[2] == 3 else cv2.COLOR_BGRA2GRAY)


def _profile_score(binary: np.ndarray, angle: float) -> float:
    h, w = binary.shape
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    rotated = cv2.warpAffine(binary, m, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
    rows = rotated.sum(axis=1, dtype=np.float64)
    return float(np.sum(np.diff(rows) ** 2))


def estimate_skew(gray: np.ndarray, max_deg: float = 10.0) -> float:
    """Angle (degrees, OpenCV convention) that makes text lines horizontal when applied."""
    g = to_gray(gray)
    scale = 1000.0 / max(g.shape)
    small = cv2.resize(g, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else g
    _, binary = cv2.threshold(small, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    if binary.mean() < 0.002:
        return 0.0
    coarse = np.arange(-max_deg, max_deg + 1e-9, 0.5)
    best = max(coarse, key=lambda a: _profile_score(binary, a))
    fine = np.arange(best - 0.5, best + 0.5 + 1e-9, 0.05)
    return float(round(max(fine, key=lambda a: _profile_score(binary, a)), 2))


def rotate(img: np.ndarray, angle: float, fill: int = 255) -> tuple[np.ndarray, np.ndarray]:
    """Rotate with canvas expansion. Returns (image, 2x3 forward affine original->rotated)."""
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    cos, sin = abs(m[0, 0]), abs(m[0, 1])
    nw, nh = int(h * sin + w * cos + 0.5), int(h * cos + w * sin + 0.5)
    m[0, 2] += nw / 2 - w / 2
    m[1, 2] += nh / 2 - h / 2
    return cv2.warpAffine(img, m, (nw, nh), flags=cv2.INTER_CUBIC, borderValue=fill), m


def deskew(gray: np.ndarray, max_deg: float = 10.0) -> tuple[np.ndarray, np.ndarray, float]:
    angle = estimate_skew(gray, max_deg)
    if abs(angle) < 0.1:
        return gray, np.array([[1.0, 0, 0], [0, 1.0, 0]]), 0.0
    out, m = rotate(gray, angle)
    return out, m, angle


def map_points(points: np.ndarray, affine: np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    return np.c_[pts, np.ones(len(pts))] @ np.asarray(affine, dtype=np.float64).T


def invert(affine: np.ndarray) -> np.ndarray:
    return cv2.invertAffineTransform(np.asarray(affine, dtype=np.float64))


def normalize_polarity(gray: np.ndarray, min_area_frac: float = 0.002) -> np.ndarray:
    """Invert solid dark bands (e.g. table header rows with white text) to dark-on-light."""
    g = to_gray(gray).copy()
    # Local median at 1/4 scale (9 px there ~ 36 px here): inside a dark band the white text is the
    # minority so the median stays dark; for black text on paper the ink is the minority so it stays
    # light. Morphology on an Otsu mask fails here: white header words cut the band into pieces.
    f = 4
    small = cv2.resize(g, (max(1, g.shape[1] // f), max(1, g.shape[0] // f)), interpolation=cv2.INTER_AREA)
    dark = (cv2.medianBlur(small, 9) < 128).astype(np.uint8)
    n, _, stats, _ = cv2.connectedComponentsWithStats(dark)
    min_area = min_area_frac * g.size
    for i in range(1, n):
        x, y, w, h, area = (int(v) * f if k < 4 else int(v) * f * f for k, v in enumerate(stats[i]))
        if area >= min_area and w > 3 * h and area > 0.6 * w * h:
            region = g[y:y + h, x:x + w]
            if float(np.median(region)) < 128:  # confirm at full resolution
                g[y:y + h, x:x + w] = 255 - region
    return g


def remove_rules(gray: np.ndarray, min_len_frac: float = 0.04, max_thickness: int = 7) -> np.ndarray:
    """Erase long, THIN horizontal/vertical rulings so OCR never reads a grid line as '1' or '|'.
    Thick filled regions are left alone (they are bands, not rules)."""
    g = to_gray(gray)
    _, ink = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    h, w = g.shape

    def thin(mask: np.ndarray, thick_kernel: tuple[int, int]) -> np.ndarray:
        thick = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, thick_kernel))
        return cv2.subtract(mask, cv2.dilate(thick, np.ones((3, 3), np.uint8)))

    horiz = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(15, int(w * min_len_frac)), 1)))
    vert = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(15, int(h * min_len_frac * 0.5)))))
    rules = cv2.bitwise_or(thin(horiz, (1, max_thickness + 1)), thin(vert, (max_thickness + 1, 1)))
    rules = cv2.dilate(rules, np.ones((3, 3), np.uint8))
    out = g.copy()
    out[rules > 0] = 255
    return out


def threshold_baseline(gray: np.ndarray) -> np.ndarray:
    """EXP-1 baseline: median denoise + adaptive Gaussian threshold."""
    g = cv2.medianBlur(to_gray(gray), 3)
    return cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 15)
