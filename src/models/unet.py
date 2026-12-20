"""Compact Full-Resolution 2D U-Net (~0.49M parameters) for 10 m landslide mapping.

Preserves native 128x128 (10 m) spatial resolution at the input stem and routes
a full-resolution skip connection directly to the final decoding stage so that
narrow and sub-hectare (<1 ha, <100 px) landslide scars are not erased by early
strided downsampling.
"""

from typing import Sequence

import torch
from torch import nn
from torch.nn import functional as F


def _conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


class UNet(nn.Module):
    """Full-resolution U-Net returning one unnormalized logit per pixel."""

    def __init__(self, in_channels: int, widths: Sequence[int] = (16, 32, 64, 128)):
        super().__init__()
        if in_channels < 1 or len(widths) < 2 or any(w < 1 for w in widths):
            raise ValueError("UNet requires positive channel widths and at least two scales.")
        widths = tuple(int(w) for w in widths)
        self.in_channels = int(in_channels)
        self.widths = widths

        self.encoder = nn.ModuleList(
            _conv_block(prev_c, cur_c)
            for prev_c, cur_c in zip((self.in_channels, *widths[:-1]), widths)
        )
        self.decoder = nn.ModuleList(
            _conv_block(deep_c + skip_c, skip_c)
            for deep_c, skip_c in zip(widths[:0:-1], widths[-2::-1])
        )
        self.classifier = nn.Conv2d(widths[0], 1, kernel_size=1)

    def init_prior_bias(self, prior_p: float) -> float:
        """Initialize the final classifier bias to log(p / (1 - p))."""
        import math

        if not (0.0 < prior_p < 1.0):
            raise ValueError(f"prior_p must lie in (0, 1), got {prior_p}")
        bias_val = math.log(prior_p / (1.0 - prior_p))
        with torch.no_grad():
            self.classifier.bias.fill_(bias_val)
        return bias_val

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        skips = []
        encoded = image
        for block in self.encoder[:-1]:
            encoded = block(encoded)
            skips.append(encoded)
            encoded = F.max_pool2d(encoded, kernel_size=2)
        encoded = self.encoder[-1](encoded)
        for skip, block in zip(reversed(skips), self.decoder):
            encoded = F.interpolate(
                encoded, size=skip.shape[-2:], mode="bilinear", align_corners=False
            )
            encoded = block(torch.cat((encoded, skip), dim=1))
        return self.classifier(encoded)


class BinarySegmentationLoss(nn.Module):
    """Unweighted BCEWithLogits + per-event SoftDice loss."""

    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = float(smooth)

    def forward(self, logits: torch.Tensor, target: torch.Tensor):
        target_f = target.to(dtype=logits.dtype)
        if logits.shape != target_f.shape:
            raise ValueError(
                f"Logits {tuple(logits.shape)} and target {tuple(target_f.shape)} must match."
            )
        bce = F.binary_cross_entropy_with_logits(logits, target_f)
        probs = logits.sigmoid().flatten(1)
        labels = target_f.flatten(1)
        dice = (2.0 * (probs * labels).sum(dim=1) + self.smooth) / (
            probs.sum(dim=1) + labels.sum(dim=1) + self.smooth
        )
        soft_dice = (1.0 - dice).mean()
        return bce + soft_dice, bce, soft_dice
