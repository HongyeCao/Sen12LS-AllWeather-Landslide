"""ImageNet-pretrained ResNet34-UNet (~24.45M parameters) for cross-architecture verification."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class _ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ResNet34UNet(nn.Module):
    """5-stage ResNet34 encoder (timm) with bilinear U-Net decoder."""

    def __init__(self, in_channels: int, pretrained: bool = True):
        super().__init__()
        try:
            import timm
        except ImportError as exc:
            raise ImportError(
                "timm is required for ResNet34UNet. Install via `pip install timm`."
            ) from exc

        self.in_channels = int(in_channels)
        self.encoder = timm.create_model(
            "resnet34",
            pretrained=pretrained,
            features_only=True,
            in_chans=self.in_channels,
        )
        chs = self.encoder.feature_info.channels()
        if chs != [64, 64, 128, 256, 512]:
            raise RuntimeError(f"Unexpected resnet34 feature channels: {chs}")

        self.dec4 = _ConvBlock(512 + 256, 256)
        self.dec3 = _ConvBlock(256 + 128, 128)
        self.dec2 = _ConvBlock(128 + 64, 64)
        self.dec1 = _ConvBlock(64 + 64, 32)
        self.dec0 = _ConvBlock(32, 16)
        self.classifier = nn.Conv2d(16, 1, kernel_size=1)

    def init_prior_bias(self, prior_p: float) -> float:
        """Initialize the final classifier bias to log(p / (1 - p))."""
        if not (0.0 < prior_p < 1.0):
            raise ValueError(f"prior_p must lie in (0, 1), got {prior_p}")
        bias_val = math.log(prior_p / (1.0 - prior_p))
        with torch.no_grad():
            self.classifier.bias.fill_(bias_val)
        return bias_val

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f0, f1, f2, f3, f4 = self.encoder(x)
        d4 = self.dec4(
            torch.cat(
                [F.interpolate(f4, size=f3.shape[-2:], mode="bilinear", align_corners=False), f3],
                dim=1,
            )
        )
        d3 = self.dec3(
            torch.cat(
                [F.interpolate(d4, size=f2.shape[-2:], mode="bilinear", align_corners=False), f2],
                dim=1,
            )
        )
        d2 = self.dec2(
            torch.cat(
                [F.interpolate(d3, size=f1.shape[-2:], mode="bilinear", align_corners=False), f1],
                dim=1,
            )
        )
        d1 = self.dec1(
            torch.cat(
                [F.interpolate(d2, size=f0.shape[-2:], mode="bilinear", align_corners=False), f0],
                dim=1,
            )
        )
        d0 = self.dec0(F.interpolate(d1, size=x.shape[-2:], mode="bilinear", align_corners=False))
        return self.classifier(d0)
