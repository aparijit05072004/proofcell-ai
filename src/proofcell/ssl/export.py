"""Export the trained SSL-DAE to ONNX (outputs: recon, z) and check parity under OpenVINO.

The graph has a fixed tile size and a dynamic batch. Inference always tiles the page
(`proofcell.ssl.inference`), so a fixed spatial size is the most portable choice: the stride-2 /
transpose-conv skips need H, W divisible by 8, and a fixed tile guarantees that.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from proofcell.core.config import Settings, get_settings
from proofcell.core.logger import get_logger
from proofcell.ssl.dae_model import SSLDAE

log = get_logger("ssl.export")
TILE = 512


def load_checkpoint(path: Path) -> SSLDAE:
    state = torch.load(path, map_location="cpu")
    model = SSLDAE(state.get("latent_dim", 256))
    model.load_state_dict(state["state_dict"])
    return model.eval()


def export_onnx(settings: Settings | None = None, tile: int = TILE, opset: int = 18) -> dict:
    settings = settings or get_settings()
    models = settings.paths.models_dir
    ckpt, onnx_path = models / "ssl_dae.pt", models / settings.ssl.onnx_file
    model = load_checkpoint(ckpt)
    dummy = torch.rand(2, 1, tile, tile)
    try:
        batch = torch.export.Dim("batch", min=1, max=64)
        torch.onnx.export(model, (dummy,), str(onnx_path), input_names=["image"], output_names=["recon", "z"],
                          dynamic_shapes={"x": {0: batch}}, opset_version=opset, dynamo=True)
        exporter = "dynamo"
    except Exception as exc:  # older/newer exporter differences: fall back to the TorchScript exporter
        log.warning(f"dynamo export failed ({type(exc).__name__}: {exc}); using the TorchScript exporter")
        torch.onnx.export(model, (dummy,), str(onnx_path), input_names=["image"], output_names=["recon", "z"],
                          dynamic_axes={"image": {0: "batch"}, "recon": {0: "batch"}, "z": {0: "batch"}},
                          opset_version=17, dynamo=False)
        exporter = "torchscript"
    inline_weights(onnx_path)
    parity = check_parity(model, onnx_path, tile)
    try:
        shown = onnx_path.relative_to(settings.root).as_posix()
    except ValueError:
        shown = onnx_path.as_posix()
    info = {"onnx": shown, "bytes": onnx_path.stat().st_size, "tile": tile, "exporter": exporter, **parity}
    (models / "ssl_dae.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    log.info(f"exported {onnx_path.name}: {info}")
    return info


def inline_weights(onnx_path: Path) -> None:
    """Fold an external-data sidecar (`model.onnx.data`) back into the .onnx file.

    The dynamo exporter writes weights to a sidecar by default. At ~2 MB this model is far below
    protobuf's 2 GB limit, and a single file cannot be copied or versioned without its weights.
    """
    import onnx

    sidecar = onnx_path.with_name(onnx_path.name + ".data")
    if not sidecar.exists():
        return
    graph = onnx.load(str(onnx_path), load_external_data=True)  # marks tensors as inline again
    onnx.save_model(graph, str(onnx_path), save_as_external_data=False)
    sidecar.unlink()


def check_parity(model: SSLDAE, onnx_path: Path, tile: int) -> dict:
    import openvino as ov

    x = torch.rand(3, 1, tile, tile)
    with torch.no_grad():
        ref_r, ref_z = (t.numpy() for t in model(x))
    compiled = ov.Core().compile_model(str(onnx_path), "CPU")
    out = compiled([x.numpy()])
    recon, z = out[compiled.output("recon")], out[compiled.output("z")]
    return {"max_abs_diff_recon": float(np.abs(recon - ref_r).max()), "max_abs_diff_z": float(np.abs(z - ref_z).max())}
