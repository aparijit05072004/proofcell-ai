"""Phase 4: SSL-DAE model, corruptions, losses, tiled inference (skipped without torch)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from proofcell.ssl.corruptions import corrupt, mask_blocks  # noqa: E402
from proofcell.ssl.dae_model import SSLDAE, count_parameters  # noqa: E402
from proofcell.ssl.losses import ReconstructionLoss, psnr, ssim  # noqa: E402


def test_model_shapes_and_identity_start():
    m = SSLDAE(latent_dim=256).eval()
    x = torch.rand(2, 1, 64, 96)
    with torch.no_grad():
        r, z = m(x)
    assert r.shape == x.shape and z.shape == (2, 256)
    assert torch.allclose(r, x.clamp(1e-3, 1 - 1e-3), atol=1e-5)  # zero-initialised residual head
    assert 100_000 < count_parameters(m) < 2_000_000


def test_corruption_is_deterministic_and_masks():
    from random import Random

    clean = np.full((128, 128), 255, np.uint8)
    clean[40:60, 10:120] = 0
    a, b = corrupt(clean, seed=5), corrupt(clean, seed=5)
    assert np.array_equal(a, b) and a.shape == clean.shape
    masked = mask_blocks(clean, Random(0), (0.25, 0.25), 32)
    assert (masked != clean).any()


def test_losses():
    x = torch.rand(2, 1, 32, 32)
    assert float(ssim(x, x)) == pytest.approx(1.0, abs=1e-4)
    assert float(psnr(x, x)) > 90
    loss, parts = ReconstructionLoss(0.7, 0.3)(x, x)
    assert float(loss) == pytest.approx(0.0, abs=1e-4) and set(parts) == {"l1", "ssim"}


def test_a_few_steps_reduce_the_loss():
    torch.manual_seed(0)
    m = SSLDAE()
    opt = torch.optim.AdamW(m.parameters(), 3e-3)
    clean = torch.ones(4, 1, 64, 64)
    clean[:, :, 20:30, 8:56] = 0.0
    noisy = (clean + 0.25 * torch.randn_like(clean)).clamp(0, 1)
    lf = ReconstructionLoss()
    first = None
    for _ in range(15):
        loss, _ = lf(m(noisy)[0], clean)
        opt.zero_grad()
        loss.backward()
        opt.step()
        first = first if first is not None else loss.item()
    assert loss.item() < first


def test_inline_weights_folds_the_external_data_sidecar(tmp_path):
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper, numpy_helper

    from proofcell.ssl.export import inline_weights

    w = np.arange(4096, dtype=np.float32).reshape(64, 64)
    graph = helper.make_graph([helper.make_node("Add", ["x", "w"], ["y"])], "g",
                              [helper.make_tensor_value_info("x", TensorProto.FLOAT, [64, 64])],
                              [helper.make_tensor_value_info("y", TensorProto.FLOAT, [64, 64])],
                              [numpy_helper.from_array(w, "w")])
    path = tmp_path / "m.onnx"
    onnx.save_model(helper.make_model(graph), str(path), save_as_external_data=True, location="m.onnx.data",
                    size_threshold=0)
    assert (tmp_path / "m.onnx.data").exists()
    inline_weights(path)
    assert not (tmp_path / "m.onnx.data").exists()
    loaded = onnx.load(str(path), load_external_data=False)  # must not need the sidecar any more
    assert np.array_equal(numpy_helper.to_array(loaded.graph.initializer[0]), w)


def test_exp1_unsafe_means_a_wrong_status_not_fewer_reasons():
    import pandas as pd

    from proofcell.ssl.evaluate import summarise

    base = {"set": "synthetic_test", "seconds": 1.0, "char_edits": 1, "chars": 10, "char_edits_nospace": 1,
            "chars_nospace": 9, "word_edits": 1, "words": 4, "num_hit": 3, "num_total": 4, "fields_ok": 10, "fields": 12}
    rows = [  # digital_status is inferred from the agreeing 'none' rows, as for CSVs written before it existed
        {**base, "page": "A", "condition": "none", "decision_agree": True, "scan_status": "REVIEW"},
        {**base, "page": "A", "condition": "threshold", "decision_agree": False, "scan_status": "REVIEW"},  # fewer reasons
        {**base, "page": "B", "condition": "none", "decision_agree": True, "scan_status": "MATCH"},
        {**base, "page": "B", "condition": "threshold", "decision_agree": False, "scan_status": "REVIEW"},  # false alarm
        {**base, "page": "C", "condition": "none", "decision_agree": False, "scan_status": "ABSTAIN"},
        {**base, "page": "C", "condition": "threshold", "decision_agree": False, "scan_status": "ABSTAIN"},
    ]
    fun = pd.DataFrame(columns=["page", "condition", "word_hit", "gt_words", "ocr_words", "num_hit", "num_total", "seconds"])
    s = summarise(pd.DataFrame(rows), fun)["synthetic_test"]
    assert (s["threshold"]["unsafe_decisions"], s["threshold"]["same_status_other_reasons"]) == (1, 1)
    assert (s["none"]["unsafe_decisions"], s["none"]["same_status_other_reasons"]) == (0, 0)


def test_tiled_denoiser_preserves_page_size(tmp_path, monkeypatch):
    from proofcell.ssl import inference

    ckpt = tmp_path / "ssl_dae.pt"
    torch.save({"state_dict": SSLDAE().state_dict(), "latent_dim": 256}, ckpt)
    den = inference.Denoiser(ckpt, tile=128, overlap=16, batch=2)
    page = np.full((300, 210), 255, np.uint8)
    page[100:120, 20:190] = 0
    out = den.denoise(page)
    assert out.shape == page.shape and out.dtype == np.uint8
    assert np.abs(out.astype(int) - page.astype(int)).max() <= 1  # untrained model == identity
    v = den.embed(page)
    assert v.shape == (256,) and np.isclose(np.linalg.norm(v), 1.0, atol=1e-4)
