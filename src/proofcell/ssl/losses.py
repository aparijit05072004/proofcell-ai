"""Reconstruction objective L = lambda1 * L1 + lambda2 * (1 - SSIM), plus PSNR / SSIM metrics."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _gaussian_window(size: int = 11, sigma: float = 1.5, device=None) -> torch.Tensor:
    ax = torch.arange(size, dtype=torch.float32, device=device) - size // 2
    g = torch.exp(-(ax**2) / (2 * sigma**2))
    g = g / g.sum()
    return (g[:, None] * g[None, :]).expand(1, 1, size, size).contiguous()


def ssim(x: torch.Tensor, y: torch.Tensor, window: int = 11, c1: float = 0.01**2, c2: float = 0.03**2,
         reduce: bool = True) -> torch.Tensor:
    """Structural similarity of (N,1,H,W) tensors in [0, 1] (Wang et al. 2004, Gaussian window)."""
    w = _gaussian_window(window, device=x.device)
    pad = window // 2
    mu_x, mu_y = F.conv2d(x, w, padding=pad), F.conv2d(y, w, padding=pad)
    sxx = F.conv2d(x * x, w, padding=pad) - mu_x**2
    syy = F.conv2d(y * y, w, padding=pad) - mu_y**2
    sxy = F.conv2d(x * y, w, padding=pad) - mu_x * mu_y
    s = ((2 * mu_x * mu_y + c1) * (2 * sxy + c2)) / ((mu_x**2 + mu_y**2 + c1) * (sxx + syy + c2))
    return s.mean() if reduce else s.flatten(1).mean(1)


def psnr(x: torch.Tensor, y: torch.Tensor, reduce: bool = True) -> torch.Tensor:
    mse = ((x - y) ** 2).flatten(1).mean(1).clamp_min(1e-10)
    p = 10 * torch.log10(1.0 / mse)
    return p.mean() if reduce else p


class ReconstructionLoss(torch.nn.Module):
    def __init__(self, lambda_l1: float = 0.7, lambda_ssim: float = 0.3):
        super().__init__()
        self.l1, self.ls = lambda_l1, lambda_ssim

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
        l1 = F.l1_loss(pred, target)
        s = ssim(pred, target)
        loss = self.l1 * l1 + self.ls * (1 - s)
        return loss, {"l1": float(l1.detach()), "ssim": float(s.detach())}
