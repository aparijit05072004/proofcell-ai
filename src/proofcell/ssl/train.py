"""SSL-DAE training: AdamW + warm-up/cosine LR, early stopping on validation SSIM, hard time box.

Profiles (configs/base.yaml -> ssl.profiles):
    cpu_local : 128 px patches, batch 16, time-boxed (this laptop: 2-core i3, no CUDA)
    colab_t4  : 256 px patches, batch 32, 30 epochs (notebooks/01_ssl_dae_training_colab.ipynb)
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from proofcell.core.config import Settings, get_settings
from proofcell.core.logger import get_logger
from proofcell.core.tracking import mlflow_run
from proofcell.ssl.dae_model import SSLDAE, count_parameters
from proofcell.ssl.dataset import PatchSampler, load_pages
from proofcell.ssl.losses import ReconstructionLoss, psnr, ssim

log = get_logger("ssl.train")


def _project_relative(path: Path, root: Path) -> str:
    """Paths written into versioned reports are project-relative, never local absolute paths."""
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.name


def _seed_all(seed: int) -> None:
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def evaluate(model: SSLDAE, x: torch.Tensor, y: torch.Tensor, device: str, bs: int = 32) -> dict[str, float]:
    model.eval()
    p_in, s_in, p_out, s_out = [], [], [], []
    for i in range(0, len(x), bs):
        xb, yb = x[i:i + bs].to(device), y[i:i + bs].to(device)
        pred, _ = model(xb)
        p_in.append(psnr(xb, yb, reduce=False))
        s_in.append(ssim(xb, yb, reduce=False))
        p_out.append(psnr(pred, yb, reduce=False))
        s_out.append(ssim(pred, yb, reduce=False))
    model.train()
    return {"psnr_input": float(torch.cat(p_in).mean()), "ssim_input": float(torch.cat(s_in).mean()),
            "psnr": float(torch.cat(p_out).mean()), "ssim": float(torch.cat(s_out).mean())}


def save_examples(model: SSLDAE, x: torch.Tensor, y: torch.Tensor, path: Path, device: str, n: int = 6) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with torch.no_grad():
        model.eval()
        pred, _ = model(x[:n].to(device))
        model.train()
    fig, axes = plt.subplots(3, n, figsize=(2.2 * n, 7))
    for j in range(n):
        for i, (img, title) in enumerate([(x[j], "corrupted"), (pred[j].cpu(), "SSL-DAE"), (y[j], "clean")]):
            axes[i, j].imshow(img[0].numpy(), cmap="gray", vmin=0, vmax=1)
            axes[i, j].set_axis_off()
            if j == 0:
                axes[i, j].set_title(title, fontsize=9, loc="left")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def train(settings: Settings | None = None, profile: str | None = None, max_minutes: float | None = None,
          device: str | None = None) -> dict:
    settings = settings or get_settings()
    cfg = settings.ssl
    prof = cfg.profiles[profile or cfg.profile]
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    budget = 60 * (max_minutes if max_minutes is not None else prof.max_minutes)
    _seed_all(settings.seed)
    if device == "cpu":
        torch.set_num_threads(max(1, torch.get_num_threads()))

    train_pages = load_pages(settings, "train", seed=settings.seed)
    val_pages = load_pages(settings, "val", max_doclaynet=60, max_synthetic=30, seed=settings.seed)
    sampler = PatchSampler(train_pages, prof.patch_size, cfg.mask_ratio, cfg.mask_block, seed=settings.seed)
    vx, vy = PatchSampler(val_pages, prof.patch_size, cfg.mask_ratio, cfg.mask_block, seed=settings.seed + 1
                          ).fixed_set(192 if device == "cpu" else 512)

    model = SSLDAE(cfg.latent_dim).to(device)
    loss_fn = ReconstructionLoss(cfg.lambda_l1, cfg.lambda_ssim)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps_per_epoch = max(1, prof.patches_per_epoch // prof.batch_size)
    total = steps_per_epoch * prof.epochs
    warm = max(1, total // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))

    out_dir = settings.paths.models_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = out_dir / "ssl_dae.pt"
    figs = settings.paths.reports_dir / "figures"
    params = {"profile": profile or cfg.profile, "device": device, "patch": prof.patch_size, "batch": prof.batch_size,
              "epochs": prof.epochs, "steps_per_epoch": steps_per_epoch, "lr": cfg.lr, "weight_decay": cfg.weight_decay,
              "lambda_l1": cfg.lambda_l1, "lambda_ssim": cfg.lambda_ssim, "mask_ratio": list(cfg.mask_ratio),
              "latent_dim": cfg.latent_dim, "parameters": count_parameters(model), "train_pages": len(train_pages),
              "val_pages": len(val_pages), "val_patches": len(vx), "time_budget_min": budget / 60}
    log.info(f"SSL-DAE training: {params}")
    history, best, bad, start = [], -1.0, 0, time.time()
    base = evaluate(model, vx, vy, device)  # identity start: reconstruction == input
    log.info(f"epoch 0 (identity): val PSNR {base['psnr']:.2f} SSIM {base['ssim']:.4f}")
    stopped = "completed"
    with mlflow_run("ssl_dae", run_name=f"ssl_dae_{params['profile']}", tags={"phase": "4"}) as run:
        if run is not None:
            import mlflow

            mlflow.log_params(params)
        for epoch in range(1, prof.epochs + 1):
            t0, losses = time.time(), []
            for _ in range(steps_per_epoch):
                x, y = sampler.batch(prof.batch_size)
                pred, _ = model(x.to(device))
                loss, _ = loss_fn(pred, y.to(device))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                losses.append(loss.item())
                if time.time() - start > budget:
                    break
            val = evaluate(model, vx, vy, device)
            rec = {"epoch": epoch, "train_loss": float(np.mean(losses)), "lr": sched.get_last_lr()[0],
                   "seconds": round(time.time() - t0, 1), **val}
            history.append(rec)
            log.info(f"epoch {epoch}: loss {rec['train_loss']:.4f} val PSNR {val['psnr']:.2f} "
                     f"(input {val['psnr_input']:.2f}) SSIM {val['ssim']:.4f} (input {val['ssim_input']:.4f}) "
                     f"{rec['seconds']}s")
            if run is not None:
                mlflow.log_metrics({k: v for k, v in rec.items() if k != "epoch"}, step=epoch)
            if val["ssim"] > best + 1e-4:
                best, bad = val["ssim"], 0
                torch.save({"state_dict": model.state_dict(), "latent_dim": cfg.latent_dim, "epoch": epoch,
                            "val": val, "params": params}, ckpt)
            else:
                bad += 1
            if bad >= prof.patience:
                stopped = f"early stop (no SSIM gain for {prof.patience} epochs)"
                break
            if time.time() - start > budget:
                stopped = f"time box reached ({budget / 60:.0f} min)"
                break
        state = torch.load(ckpt, map_location=device)
        model.load_state_dict(state["state_dict"])
        save_examples(model, vx, vy, figs / "ssl_dae_examples.png", device)
        summary = {"params": params, "baseline_identity": base, "best_epoch": state["epoch"], "best_val": state["val"],
                   "stopped": stopped, "minutes": round((time.time() - start) / 60, 1), "history": history,
                   "checkpoint": _project_relative(ckpt, settings.root)}
        (settings.paths.reports_dir / "metrics").mkdir(parents=True, exist_ok=True)
        (settings.paths.reports_dir / "metrics" / "ssl_dae_training.json").write_text(json.dumps(summary, indent=2),
                                                                                      encoding="utf-8")
        if run is not None:
            mlflow.log_metrics({"best_val_ssim": state["val"]["ssim"], "best_val_psnr": state["val"]["psnr"]})
            mlflow.log_artifact(str(figs / "ssl_dae_examples.png"))
    log.info(f"SSL-DAE done: best epoch {state['epoch']} val SSIM {state['val']['ssim']:.4f} ({stopped})")
    return summary
