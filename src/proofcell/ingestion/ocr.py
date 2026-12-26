"""OCR engines (Blueprint Phase 3 §2).

Primary: PaddleOCR's PP-OCRv4 mobile models (DBNet detector + SVTR-LCNet CTC recogniser),
exported to ONNX and executed by OpenVINO. paddlepaddle/onnxruntime/pyclipper publish no
Python 3.15 wheels, so the small pre/post-processing PaddleOCR does around the networks is
re-implemented here with NumPy + OpenCV (the "unclip" polygon offset is computed on the
minimum-area rectangle, which is what DBNet boxes reduce to for printed text).
Fallback: Tesseract through pytesseract when the binary is installed.
"""

from __future__ import annotations

import math
import shutil
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from proofcell.core.exceptions import ModelNotFoundError, OCRUnavailableError

OCR_MODEL_URLS = {
    "ch_PP-OCRv4_det_infer.onnx": "https://huggingface.co/SWHL/RapidOCR/resolve/main/PP-OCRv4/ch_PP-OCRv4_det_infer.onnx",
    "ch_PP-OCRv4_rec_infer.onnx": "https://huggingface.co/SWHL/RapidOCR/resolve/main/PP-OCRv4/ch_PP-OCRv4_rec_infer.onnx",
    "en_PP-OCRv3_rec_infer.onnx": "https://huggingface.co/SWHL/RapidOCR/resolve/main/PP-OCRv3/en_PP-OCRv3_rec_infer.onnx",
    "ppocr_keys_v1.txt": "https://raw.githubusercontent.com/PaddlePaddle/PaddleOCR/release/2.7/ppocr/utils/ppocr_keys_v1.txt",
    "en_dict.txt": "https://raw.githubusercontent.com/PaddlePaddle/PaddleOCR/release/2.7/ppocr/utils/en_dict.txt",
}


@dataclass
class OCRLine:
    text: str
    confidence: float
    polygon: np.ndarray  # 4x2 points in the coordinates of the image passed to recognize()
    extra: dict = field(default_factory=dict)
    alt_text: str | None = None  # independent second reading (numeric lines only)

    @property
    def box(self) -> tuple[float, float, float, float]:
        p = self.polygon
        return float(p[:, 0].min()), float(p[:, 1].min()), float(p[:, 0].max()), float(p[:, 1].max())


class OCREngine(Protocol):
    name: str

    def recognize(self, image: np.ndarray) -> list[OCRLine]: ...


# ----------------------------------------------------------------------------- PP-OCRv4 / OpenVINO

def _order_points(pts: np.ndarray) -> np.ndarray:
    pts = pts[np.argsort(pts[:, 0])]
    left, right = pts[:2], pts[2:]
    tl, bl = left[np.argsort(left[:, 1])]
    tr, br = right[np.argsort(right[:, 1])]
    return np.array([tl, tr, br, bl], dtype=np.float32)


def _mini_box(contour_or_rect) -> tuple[np.ndarray, float, tuple]:
    rect = cv2.minAreaRect(contour_or_rect) if not isinstance(contour_or_rect, tuple) else contour_or_rect
    return _order_points(cv2.boxPoints(rect)), min(rect[1]), rect


def unclip_rect(rect: tuple, ratio: float) -> tuple:
    """DB 'unclip': offset the shrunk text kernel outward by d = A*r/L (Zhou et al. / Liao et al.)."""
    (cx, cy), (w, h), angle = rect
    area, perimeter = w * h, 2 * (w + h)
    if perimeter <= 0:
        return rect
    d = area * ratio / perimeter
    return (cx, cy), (w + 2 * d, h + 2 * d), angle


def _box_score(pred: np.ndarray, box: np.ndarray) -> float:
    h, w = pred.shape
    xmin, xmax = int(np.clip(np.floor(box[:, 0].min()), 0, w - 1)), int(np.clip(np.ceil(box[:, 0].max()), 0, w - 1))
    ymin, ymax = int(np.clip(np.floor(box[:, 1].min()), 0, h - 1)), int(np.clip(np.ceil(box[:, 1].max()), 0, h - 1))
    mask = np.zeros((ymax - ymin + 1, xmax - xmin + 1), dtype=np.uint8)
    shifted = box.copy()
    shifted[:, 0] -= xmin
    shifted[:, 1] -= ymin
    cv2.fillPoly(mask, [shifted.astype(np.int32)], 1)
    return float(cv2.mean(pred[ymin:ymax + 1, xmin:xmax + 1], mask)[0])


def db_postprocess(pred: np.ndarray, src_hw: tuple[int, int], thresh: float = 0.3, box_thresh: float = 0.5,
                   unclip_ratio: float = 1.6, min_size: float = 3.0, max_candidates: int = 1500) -> list[np.ndarray]:
    """Probability map (H, W) -> list of 4x2 boxes in source-image coordinates."""
    bitmap = cv2.dilate((pred > thresh).astype(np.uint8), np.ones((2, 2), np.uint8))
    contours, _ = cv2.findContours(bitmap * 255, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    ph, pw = pred.shape
    sh, sw = src_hw
    boxes = []
    for contour in contours[:max_candidates]:
        pts, sside, rect = _mini_box(contour)
        if sside < min_size or _box_score(pred, pts) < box_thresh:
            continue
        pts, sside, _ = _mini_box(unclip_rect(rect, unclip_ratio))
        if sside < min_size + 2:
            continue
        pts[:, 0] = np.clip(pts[:, 0] * sw / pw, 0, sw - 1)
        pts[:, 1] = np.clip(pts[:, 1] * sh / ph, 0, sh - 1)
        boxes.append(pts)
    return sort_boxes(boxes)


def sort_boxes(boxes: list[np.ndarray]) -> list[np.ndarray]:
    """Reading order: top-to-bottom, then left-to-right within ~one text line."""
    boxes = sorted(boxes, key=lambda b: (b[0][1], b[0][0]))
    for i in range(len(boxes) - 1):
        for j in range(i, -1, -1):
            if abs(boxes[j + 1][0][1] - boxes[j][0][1]) < 10 and boxes[j + 1][0][0] < boxes[j][0][0]:
                boxes[j], boxes[j + 1] = boxes[j + 1], boxes[j]
            else:
                break
    return boxes


def crop_rotated(img: np.ndarray, pts: np.ndarray) -> np.ndarray:
    w = int(max(np.linalg.norm(pts[0] - pts[1]), np.linalg.norm(pts[2] - pts[3])))
    h = int(max(np.linalg.norm(pts[0] - pts[3]), np.linalg.norm(pts[1] - pts[2])))
    w, h = max(w, 1), max(h, 1)
    dst = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)
    crop = cv2.warpPerspective(img, cv2.getPerspectiveTransform(pts.astype(np.float32), dst), (w, h),
                               borderMode=cv2.BORDER_REPLICATE, flags=cv2.INTER_CUBIC)
    if h / w >= 1.5:
        crop = np.rot90(crop)
    return crop


def ctc_decode(probs: np.ndarray, charset: list[str]) -> list[tuple[str, float]]:
    """Greedy CTC: argmax, merge repeats, drop blank (index 0)."""
    idx = probs.argmax(axis=2)
    conf = probs.max(axis=2)
    out = []
    for seq, cs in zip(idx, conf, strict=True):
        keep = np.ones(len(seq), dtype=bool)
        keep[1:] = seq[1:] != seq[:-1]
        keep &= seq != 0
        chars = [charset[i] if i < len(charset) else "" for i in seq[keep]]
        out.append(("".join(chars), float(cs[keep].mean()) if keep.any() else 0.0))
    return out


class PPOCREngine:
    name = "ppocr-v4-openvino"

    def __init__(self, model_dir: Path, det_model: str = "ch_PP-OCRv4_det_infer.onnx",
                 rec_model: str = "ch_PP-OCRv4_rec_infer.onnx", device: str = "CPU", max_side: int = 1920,
                 verify_model: str | None = "en_PP-OCRv3_rec_infer.onnx"):
        import openvino as ov

        det_path, rec_path = model_dir / det_model, model_dir / rec_model
        for p in (det_path, rec_path):
            if not p.exists():
                raise ModelNotFoundError(f"{p} missing. Run: proofcell models download-ocr")
        self.charset = ["blank", *self._load_charset(model_dir, rec_path), " "]
        core = ov.Core()
        self.det = core.compile_model(core.read_model(det_path), device)
        self.rec = core.compile_model(core.read_model(rec_path), device)
        self.max_side = max_side
        self.rec_h = 48
        # An independent second recogniser (different model generation and training data) re-reads
        # every numeric line; downstream, a discrepancy is only asserted when both readers agree.
        self.verifier = None
        vpath = model_dir / verify_model if verify_model else None
        if vpath is not None and vpath.exists():
            self.verifier = core.compile_model(core.read_model(vpath), device)
            self.verifier_charset = ["blank", *self._load_charset(model_dir, vpath), " "]

    @staticmethod
    def _load_charset(model_dir: Path, rec_path: Path) -> list[str]:
        try:
            import onnx

            meta = {p.key: p.value for p in onnx.load(str(rec_path), load_external_data=False).metadata_props}
            if "character" in meta:
                return meta["character"].splitlines()
        except Exception:
            pass
        name = "en_dict.txt" if rec_path.name.startswith("en_") else "ppocr_keys_v1.txt"
        dict_path = model_dir / name
        if not dict_path.exists():
            raise ModelNotFoundError(f"{dict_path} missing. Run: proofcell models download-ocr")
        return dict_path.read_text(encoding="utf-8").splitlines()

    def detect(self, bgr: np.ndarray) -> list[np.ndarray]:
        h, w = bgr.shape[:2]
        ratio = min(1.0, self.max_side / max(h, w))
        rh, rw = max(32, round(h * ratio / 32) * 32), max(32, round(w * ratio / 32) * 32)
        x = cv2.resize(bgr, (rw, rh)).astype(np.float32) / 255.0
        x = (x - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
        pred = self.det(x.transpose(2, 0, 1)[None])[0][0, 0]
        return db_postprocess(pred, (h, w))

    def _rec_batch(self, crops: list[np.ndarray], model=None, charset: list[str] | None = None) -> list[tuple[str, float]]:
        max_ratio = max(320 / 48, *(c.shape[1] / max(c.shape[0], 1) for c in crops))
        width = math.ceil(self.rec_h * max_ratio)
        batch = np.zeros((len(crops), 3, self.rec_h, width), np.float32)
        for i, c in enumerate(crops):
            rw = min(width, math.ceil(self.rec_h * c.shape[1] / max(c.shape[0], 1)))
            r = cv2.resize(c, (max(rw, 1), self.rec_h)).astype(np.float32) / 255.0
            batch[i, :, :, :rw] = ((r - 0.5) / 0.5).transpose(2, 0, 1)
        return ctc_decode((model or self.rec)(batch)[0], charset or self.charset)

    def _rec_all(self, crops: list[np.ndarray], model=None, charset=None) -> list[tuple[str, float]]:
        order = np.argsort([c.shape[1] / max(c.shape[0], 1) for c in crops])  # similar widths per batch
        results: list[tuple[str, float]] = [("", 0.0)] * len(crops)
        for start in range(0, len(order), 8):
            idx = order[start:start + 8]
            for i, res in zip(idx, self._rec_batch([crops[i] for i in idx], model, charset), strict=True):
                results[i] = res
        return results

    def recognize(self, image: np.ndarray) -> list[OCRLine]:
        bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image
        boxes = self.detect(bgr)
        crops = [crop_rotated(bgr, b) for b in boxes]
        results = self._rec_all(crops) if crops else []
        lines = []
        numeric = []
        for box, crop, res in zip(boxes, crops, results, strict=True):
            text = unicodedata.normalize("NFKC", res[0]).strip()
            if text:
                lines.append(OCRLine(text=text, confidence=res[1], polygon=box))
                if self.verifier is not None and any(ch.isdigit() for ch in text):
                    numeric.append((len(lines) - 1, crop))
        if numeric:
            second = self._rec_all([c for _, c in numeric], self.verifier, self.verifier_charset)
            for (i, _), (alt, _) in zip(numeric, second, strict=True):
                lines[i].alt_text = unicodedata.normalize("NFKC", alt).strip()
        return lines


# ----------------------------------------------------------------------------- Tesseract fallback

def tesseract_binary() -> str | None:
    found = shutil.which("tesseract")
    default = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")
    return found or (str(default) if default.exists() else None)


class TesseractEngine:
    name = "tesseract"

    def __init__(self) -> None:
        import pytesseract

        binary = tesseract_binary()
        if not binary:
            raise OCRUnavailableError("Tesseract binary not found (winget install UB-Mannheim.TesseractOCR)")
        pytesseract.pytesseract.tesseract_cmd = binary
        self._pt = pytesseract

    def recognize(self, image: np.ndarray) -> list[OCRLine]:
        data = self._pt.image_to_data(image, output_type=self._pt.Output.DICT, config="--psm 3")
        groups: dict[tuple, list[int]] = {}
        for i, word in enumerate(data["text"]):
            if word.strip() and float(data["conf"][i]) >= 0:
                groups.setdefault((data["block_num"][i], data["par_num"][i], data["line_num"][i]), []).append(i)
        lines = []
        for ids in groups.values():
            x0 = min(data["left"][i] for i in ids)
            y0 = min(data["top"][i] for i in ids)
            x1 = max(data["left"][i] + data["width"][i] for i in ids)
            y1 = max(data["top"][i] + data["height"][i] for i in ids)
            poly = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32)
            conf = float(np.mean([float(data["conf"][i]) for i in ids])) / 100.0
            lines.append(OCRLine(" ".join(data["text"][i] for i in ids), conf, poly))
        return lines


def get_engine(name: str = "auto", model_dir: Path | None = None, device: str = "CPU",
               det_model: str = "ch_PP-OCRv4_det_infer.onnx", rec_model: str = "ch_PP-OCRv4_rec_infer.onnx") -> OCREngine:
    from proofcell.core.config import get_settings

    model_dir = model_dir or get_settings().paths.models_dir / "ocr"
    errors = []
    if name in ("auto", "ppocr"):
        try:
            return PPOCREngine(model_dir, det_model, rec_model, device)
        except (ModelNotFoundError, ImportError) as exc:
            errors.append(str(exc))
            if name == "ppocr":
                raise
    if name in ("auto", "tesseract"):
        try:
            return TesseractEngine()
        except (OCRUnavailableError, ImportError) as exc:
            errors.append(str(exc))
    raise OCRUnavailableError("No OCR engine available: " + " | ".join(errors))
