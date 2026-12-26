"""SSL-DAE: a small convolutional denoising autoencoder for document images (Blueprint Phase 4).

Encoder 32 -> 64 -> 128 channels (stride-2 convs, BatchNorm, GELU), a global-average-pooled
latent z in R^256 (a page/patch embedding reused later for layout similarity), and a
ConvTranspose decoder with U-Net skip connections that predicts the clean page in [0, 1].

The output is a *residual* on the input: clean = sigmoid(logit(x) + delta). A document is mostly
white paper and black strokes that only need small corrections, so learning the correction
converges in minutes on a CPU instead of hours, and an untrained model starts as the identity.
"""

from __future__ import annotations

import torch
from torch import nn


def _block(cin: int, cout: int, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride, 1, bias=False), nn.BatchNorm2d(cout), nn.GELU(),
                         nn.Conv2d(cout, cout, 3, 1, 1, bias=False), nn.BatchNorm2d(cout), nn.GELU())


class _Up(nn.Module):
    def __init__(self, cin: int, cskip: int, cout: int):
        super().__init__()
        self.up = nn.ConvTranspose2d(cin, cout, 2, stride=2)
        self.fuse = _block(cout + cskip, cout)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        return self.fuse(torch.cat([self.up(x), skip], dim=1))


class SSLDAE(nn.Module):
    """Input/outputs: (N, 1, H, W) in [0, 1], H and W divisible by 8. Returns (reconstruction, z)."""

    def __init__(self, latent_dim: int = 256, width: int = 32):
        super().__init__()
        w = width
        self.stem = _block(1, w // 2)  # full resolution, 16 ch
        self.enc1 = _block(w // 2, w, stride=2)  # 1/2, 32
        self.enc2 = _block(w, 2 * w, stride=2)  # 1/4, 64
        self.enc3 = _block(2 * w, 4 * w, stride=2)  # 1/8, 128
        self.latent = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(4 * w, latent_dim))
        self.dec3 = _Up(4 * w, 2 * w, 2 * w)
        self.dec2 = _Up(2 * w, w, w)
        self.dec1 = _Up(w, w // 2, w // 2)
        self.head = nn.Conv2d(w // 2, 1, 1)
        nn.init.zeros_(self.head.weight)  # start as the identity mapping
        nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        s0 = self.stem(x)
        s1 = self.enc1(s0)
        s2 = self.enc2(s1)
        s3 = self.enc3(s2)
        z = self.latent(s3)
        d = self.dec3(s3, s2)
        d = self.dec2(d, s1)
        d = self.dec1(d, s0)
        logit_x = torch.logit(x.clamp(1e-3, 1 - 1e-3))
        return torch.sigmoid(logit_x + self.head(d)), z


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
