"""Tiled SSL-DAE inference for whole pages: `denoise()` for the OCR path, `embed()` for page vectors.

OpenVINO runs the exported ONNX graph (CPU or Intel iGPU). Without the ONNX file it falls back to
the PyTorch checkpoint, e.g. on Colab. Tiles overlap by `overlap` px on every side and only
each tile's interior is kept, so no seams appear at tile borders.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from proofcell.core.config import get_settings
from proofcell.core.exceptions import ModelNotFoundError


class Denoiser:
    def __init__(self, model_path: Path | str | None = None, device: str = "CPU", tile: int = 512, overlap: int = 32,
                 batch: int = 4):
        s = get_settings()
        path = Path(model_path) if model_path else s.paths.models_dir / s.ssl.onnx_file
        self.tile, self.overlap, self.batch = tile, overlap, batch
        if path.suffix == ".onnx" and path.exists():
            import openvino as ov

            self._compiled = ov.Core().compile_model(str(path), device)
            self._run = self._run_openvino
            self.backend = f"openvino:{device}"
        else:
            pt = path if path.suffix == ".pt" else s.paths.models_dir / "ssl_dae.pt"
            if not pt.exists():
                raise ModelNotFoundError(f"No SSL-DAE model at {path} (train with `proofcell ssl train`)")
            from proofcell.ssl.export import load_checkpoint

            self._model = load_checkpoint(pt)
            self._run = self._run_torch
            self.backend = "torch:cpu"

    def _run_openvino(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        out = self._compiled([x])
        return out[self._compiled.output("recon")], out[self._compiled.output("z")]

    def _run_torch(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        import torch

        with torch.no_grad():
            r, z = self._model(torch.from_numpy(x))
        return r.numpy(), z.numpy()

    def _tiles(self, gray: np.ndarray):
        h, w = gray.shape
        core = self.tile - 2 * self.overlap
        ny, nx = math.ceil(h / core), math.ceil(w / core)
        padded = np.full((ny * core + 2 * self.overlap, nx * core + 2 * self.overlap), 255, np.uint8)
        padded[self.overlap:self.overlap + h, self.overlap:self.overlap + w] = gray
        coords = [(i, j) for i in range(ny) for j in range(nx)]
        return padded, coords, core, (ny, nx)

    def _process(self, gray: np.ndarray):
        if gray.ndim != 2:
            raise ValueError("Denoiser expects a single-channel uint8 page")
        padded, coords, core, (ny, nx) = self._tiles(gray)
        out = np.empty((ny * core, nx * core), np.float32)
        zs = []
        for k in range(0, len(coords), self.batch):
            chunk = coords[k:k + self.batch]
            x = np.stack([padded[i * core:i * core + self.tile, j * core:j * core + self.tile] for i, j in chunk])
            recon, z = self._run(x[:, None].astype(np.float32) / 255.0)
            zs.append(z)
            o = self.overlap
            for (i, j), r in zip(chunk, recon[:, 0], strict=True):
                out[i * core:(i + 1) * core, j * core:(j + 1) * core] = r[o:o + core, o:o + core]
        return out[: gray.shape[0], : gray.shape[1]], np.concatenate(zs)

    def denoise(self, gray: np.ndarray) -> np.ndarray:
        recon, _ = self._process(gray)
        return np.clip(recon * 255.0 + 0.5, 0, 255).astype(np.uint8)

    def embed(self, gray: np.ndarray) -> np.ndarray:
        """L2-normalised mean of the tile latents: a 256-d page vector."""
        _, z = self._process(gray)
        v = z.mean(axis=0)
        return v / (np.linalg.norm(v) + 1e-8)
