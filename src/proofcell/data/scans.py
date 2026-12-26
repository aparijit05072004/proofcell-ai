"""Realistic scan degradation for 40% of invoices (Blueprint Phase 2 §3).

Each scan is written next to a JSON sidecar holding the exact degradation parameters, the
2x3 affine that maps clean-render pixels to scan pixels, and ground-truth text lines with
boxes in scan coordinates. That makes OCR CER and box-level provenance measurable (EXP-1)
without any manual labelling. The original digital invoice is never modified.
"""

from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from random import Random

import cv2
import numpy as np
import pymupdf


def render_gray(pdf: Path, dpi: int = 200, page_no: int = 0) -> np.ndarray:
    with pymupdf.open(pdf) as doc:
        pix = doc[page_no].get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY)
        return np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width).copy()


def pdf_text_lines(pdf: Path, page_no: int = 0) -> list[dict]:
    """Ground-truth lines (text + box in PDF points) from the native text layer."""
    with pymupdf.open(pdf) as doc:
        words = doc[page_no].get_text("words")
    lines: dict[tuple[int, int], list] = defaultdict(list)
    for x0, y0, x1, y1, text, block, line, _ in words:
        lines[(block, line)].append((x0, y0, x1, y1, text))
    out = []
    for parts in lines.values():
        parts.sort(key=lambda p: p[0])
        out.append({"text": " ".join(p[4] for p in parts),
                    "box": [min(p[0] for p in parts), min(p[1] for p in parts),
                            max(p[2] for p in parts), max(p[3] for p in parts)]})
    return out


def transform_box(box: list[float], affine: np.ndarray, scale: float = 1.0) -> list[float]:
    x0, y0, x1, y1 = (v * scale for v in box)
    corners = np.array([[x0, y0, 1], [x1, y0, 1], [x1, y1, 1], [x0, y1, 1]], dtype=np.float64)
    moved = corners @ np.asarray(affine, dtype=np.float64).T
    return [float(moved[:, 0].min()), float(moved[:, 1].min()), float(moved[:, 0].max()), float(moved[:, 1].max())]


def rotate_expand(img: np.ndarray, angle_deg: float, fill: int = 255) -> tuple[np.ndarray, np.ndarray]:
    """Rotate counter-clockwise by angle_deg, growing the canvas. Returns (image, 2x3 affine)."""
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle_deg, 1.0)
    cos, sin = abs(m[0, 0]), abs(m[0, 1])
    nw, nh = int(h * sin + w * cos + 0.5), int(h * cos + w * sin + 0.5)
    m[0, 2] += nw / 2 - w / 2
    m[1, 2] += nh / 2 - h / 2
    out = cv2.warpAffine(img, m, (nw, nh), flags=cv2.INTER_LINEAR, borderValue=fill)
    return out, m


def degrade(gray: np.ndarray, rng: Random) -> tuple[np.ndarray, np.ndarray, dict]:
    p = {"angle_deg": rng.choice([-1, 1]) * rng.uniform(2.0, 5.0), "blur_sigma": rng.uniform(0.6, 1.4),
         "motion_px": rng.choice([0, 0, 3, 5]), "noise_sigma": rng.uniform(4, 12),
         "salt_pepper": rng.uniform(0.002, 0.01), "shade_min": rng.uniform(0.72, 0.95),
         "shade_dir": rng.uniform(0, 2 * np.pi), "jpeg_quality": rng.randint(55, 80)}
    img, affine = rotate_expand(gray, p["angle_deg"])
    f = img.astype(np.float32) / 255.0
    h, w = f.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    proj = np.cos(p["shade_dir"]) * xx / w + np.sin(p["shade_dir"]) * yy / h
    proj = (proj - proj.min()) / (np.ptp(proj) + 1e-6)
    f *= 1.0 - (1.0 - p["shade_min"]) * proj
    f = cv2.GaussianBlur(f, (0, 0), p["blur_sigma"])
    if p["motion_px"]:
        k = np.zeros((p["motion_px"], p["motion_px"]), np.float32)
        k[p["motion_px"] // 2, :] = 1.0 / p["motion_px"]
        f = cv2.filter2D(f, -1, k)
    nrng = np.random.default_rng(rng.randrange(2**32))
    f += nrng.normal(0, p["noise_sigma"] / 255.0, f.shape).astype(np.float32)
    mask = nrng.random(f.shape)
    f[mask < p["salt_pepper"] / 2] = 0.0
    f[mask > 1 - p["salt_pepper"] / 2] = 1.0
    out = np.clip(f * 255.0, 0, 255).astype(np.uint8)
    return out, affine, p


def make_scans(suite: Path, out_root: Path, fraction: float = 0.40, seed: int = 42, dpi: int = 200) -> int:
    """Degrade a seeded `fraction` of invoices into out_root/<split>/<case_id>.jpg (+ .json sidecar)."""
    with (suite / "splits.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    rng = Random(seed)
    chosen = sorted(rng.sample(rows, round(fraction * len(rows))), key=lambda r: r["case_id"])
    manifest = []
    for row in chosen:
        pdf = suite / "cases" / row["case_id"] / "invoice.pdf"
        out = out_root / row["split"] / f"{row['case_id']}.jpg"
        out.parent.mkdir(parents=True, exist_ok=True)
        case_rng = Random(f"{seed}-{row['case_id']}")
        img, affine, params = degrade(render_gray(pdf, dpi), case_rng)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, params["jpeg_quality"]])
        if not ok:
            raise RuntimeError(f"JPEG encoding failed for {out}")
        out.write_bytes(buf.tobytes())
        scale = dpi / 72.0
        truth = [{"text": ln["text"], "box": transform_box(ln["box"], affine, scale)} for ln in pdf_text_lines(pdf)]
        sidecar = {"case_id": row["case_id"], "split": row["split"], "source_pdf": str(pdf.relative_to(suite.parent)),
                   "source_sha256": hashlib.sha256(pdf.read_bytes()).hexdigest(), "dpi": dpi,
                   "size": [int(img.shape[1]), int(img.shape[0])], "params": params,
                   "affine": np.asarray(affine).round(6).tolist(), "lines": truth}
        out.with_suffix(".json").write_text(json.dumps(sidecar, indent=1), encoding="utf-8")
        manifest.append({"case_id": row["case_id"], "split": row["split"], "file": str(out.relative_to(out_root)),
                         **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in params.items()}})
    with (out_root / "scans_manifest.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(manifest[0]))
        writer.writeheader()
        writer.writerows(manifest)
    return len(manifest)
