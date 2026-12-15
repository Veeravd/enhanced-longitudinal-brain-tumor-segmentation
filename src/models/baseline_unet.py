"""Baseline Pure-CNN U-Net (ablation model without Transformer bottleneck, SE, or attention gates)."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .cnn_transformer import _get_norm


class DoubleConvBlock(nn.Module):
    """Standard two-layer convolutional block with GroupNorm and GELU."""

    def __init__(self, in_channels: int, out_channels: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            _get_norm(out_channels),
            nn.GELU(),
            nn.Dropout2d(dropout) if dropout > 0.0 else nn.Identity(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            _get_norm(out_channels),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class BaselineCNNUNet(nn.Module):
    """
    Ablation Baseline: Classic 4-stage pure-CNN U-Net with matched base_channels,
    plain concatenation skips (no AttentionGate), standard convolutions (no SE),
    and a standard CNN bottleneck (no Transformer self-attention).
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 1,
        base_channels: int = 24,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 4
        c4 = base_channels * 8
        c5 = base_channels * 16

        self.enc1 = DoubleConvBlock(in_channels, c1)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = DoubleConvBlock(c1, c2)
        self.pool2 = nn.MaxPool2d(2)
        self.enc3 = DoubleConvBlock(c2, c3, dropout=dropout * 0.5)
        self.pool3 = nn.MaxPool2d(2)
        self.enc4 = DoubleConvBlock(c3, c4, dropout=dropout * 0.5)
        self.pool4 = nn.MaxPool2d(2)

        self.bottleneck = DoubleConvBlock(c4, c5, dropout=dropout)

        self.up4 = nn.Conv2d(c5, c4, kernel_size=3, padding=1, bias=False)
        self.dec4 = DoubleConvBlock(c4 + c4, c4, dropout=dropout * 0.5)

        self.up3 = nn.Conv2d(c4, c3, kernel_size=3, padding=1, bias=False)
        self.dec3 = DoubleConvBlock(c3 + c3, c3, dropout=dropout * 0.5)

        self.up2 = nn.Conv2d(c3, c2, kernel_size=3, padding=1, bias=False)
        self.dec2 = DoubleConvBlock(c2 + c2, c2)

        self.up1 = nn.Conv2d(c2, c1, kernel_size=3, padding=1, bias=False)
        self.dec1 = DoubleConvBlock(c1 + c1, c1)

        self.head = nn.Conv2d(c1, out_channels, kernel_size=1)

    def _up_concat(self, x: torch.Tensor, skip: torch.Tensor, up_conv: nn.Conv2d) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
        x = F.gelu(up_conv(x))
        return torch.cat([x, skip], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s1 = self.enc1(x)
        s2 = self.enc2(self.pool1(s1))
        s3 = self.enc3(self.pool2(s2))
        s4 = self.enc4(self.pool3(s3))
        b = self.bottleneck(self.pool4(s4))

        d4 = self.dec4(self._up_concat(b, s4, self.up4))
        d3 = self.dec3(self._up_concat(d4, s3, self.up3))
        d2 = self.dec2(self._up_concat(d3, s2, self.up2))
        d1 = self.dec1(self._up_concat(d2, s1, self.up1))
        return self.head(d1)
