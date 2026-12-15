"""Hybrid CNN-Transformer U-Net for 2D Brain MRI Tumor Segmentation."""

from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


def _get_norm(num_channels: int, num_groups: int = 8) -> nn.GroupNorm:
    groups = min(num_groups, num_channels)
    while num_channels % groups != 0 and groups > 1:
        groups -= 1
    return nn.GroupNorm(groups, num_channels)


class SEBlock(nn.Module):
    """Lightweight Squeeze-and-Excitation channel attention."""

    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(hidden, channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(x)


class ResidualConvBlock(nn.Module):
    """Two-layer residual convolutional block with GroupNorm, SE attention, and GELU."""

    def __init__(self, in_channels: int, out_channels: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.norm1 = _get_norm(out_channels)
        self.act1 = nn.GELU()
        self.drop = nn.Dropout2d(dropout) if dropout > 0.0 else nn.Identity()
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.norm2 = _get_norm(out_channels)
        self.se = SEBlock(out_channels)
        self.act2 = nn.GELU()

        self.shortcut = (
            nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                _get_norm(out_channels),
            )
            if in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(x)
        out = self.act1(self.norm1(self.conv1(x)))
        out = self.drop(out)
        out = self.se(self.norm2(self.conv2(out)))
        return self.act2(out + residual)


class TransformerBlock(nn.Module):
    """Pre-LN Multi-Head Self-Attention + Feed-Forward MLP block."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.drop_attn = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(embed_dim)
        hidden_dim = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = self.norm1(x)
        attn_out, _ = self.attn(x_norm, x_norm, x_norm, need_weights=False)
        x = x + self.drop_attn(attn_out)
        x = x + self.mlp(self.norm2(x))
        return x


class AttentionGate(nn.Module):
    """Additive spatial attention gate for U-Net skip connections."""

    def __init__(self, gate_channels: int, skip_channels: int, inter_channels: int) -> None:
        super().__init__()
        self.W_g = nn.Sequential(
            nn.Conv2d(gate_channels, inter_channels, kernel_size=1, bias=False),
            _get_norm(inter_channels),
        )
        self.W_x = nn.Sequential(
            nn.Conv2d(skip_channels, inter_channels, kernel_size=1, bias=False),
            _get_norm(inter_channels),
        )
        self.psi = nn.Sequential(
            nn.Conv2d(inter_channels, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, gate: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        g1 = self.W_g(gate)
        x1 = self.W_x(skip)
        if g1.shape[2:] != x1.shape[2:]:
            g1 = F.interpolate(g1, size=x1.shape[2:], mode="bilinear", align_corners=False)
        psi = self.psi(self.relu(g1 + x1))
        return skip * psi


class DecoderBlock(nn.Module):
    """Upsampling + Attention-Gated Skip Connection + Residual Convolution."""

    def __init__(
        self,
        in_channels: int,
        skip_channels: int,
        out_channels: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.up = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            _get_norm(out_channels),
            nn.GELU(),
        )
        inter_channels = max(out_channels // 2, 16)
        self.att_gate = AttentionGate(
            gate_channels=out_channels,
            skip_channels=skip_channels,
            inter_channels=inter_channels,
        )
        self.conv = ResidualConvBlock(out_channels + skip_channels, out_channels, dropout=dropout)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        if x.shape[2:] != skip.shape[2:]:
            x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
        skip_att = self.att_gate(x, skip)
        x = torch.cat([x, skip_att], dim=1)
        return self.conv(x)


class HybridCNNTransformerUNet(nn.Module):
    """
    Hybrid CNN-Transformer U-Net for Brain Tumor MRI Segmentation.

    Architecture:
      - 4-stage multi-scale Residual CNN Encoder (channels: C, 2C, 4C, 8C -> transformer_dim)
      - Spatial Transformer Bottleneck (2D learnable positional embeddings + MHSA layers)
      - Attention-Gated U-Net Decoder recovering sharp tumor boundaries
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 1,
        base_channels: int = 32,
        transformer_dim: int = 256,
        transformer_heads: int = 8,
        transformer_layers: int = 4,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
        base_grid_size: Tuple[int, int] = (16, 16),
    ) -> None:
        super().__init__()
        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 4
        c4 = base_channels * 8

        # CNN Encoder
        self.enc1 = ResidualConvBlock(in_channels, c1)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = ResidualConvBlock(c1, c2)
        self.pool2 = nn.MaxPool2d(2)
        self.enc3 = ResidualConvBlock(c2, c3, dropout=dropout * 0.5)
        self.pool3 = nn.MaxPool2d(2)
        self.enc4 = ResidualConvBlock(c3, c4, dropout=dropout * 0.5)
        self.pool4 = nn.MaxPool2d(2)

        # Bottleneck projection -> Transformer -> projection
        self.bottleneck_in = ResidualConvBlock(c4, transformer_dim, dropout=dropout)
        self.base_grid_size = base_grid_size
        self.pos_embed = nn.Parameter(
            torch.zeros(1, transformer_dim, base_grid_size[0], base_grid_size[1])
        )
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        self.transformer = nn.ModuleList(
            [
                TransformerBlock(
                    embed_dim=transformer_dim,
                    num_heads=transformer_heads,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                )
                for _ in range(transformer_layers)
            ]
        )
        self.transformer_norm = nn.LayerNorm(transformer_dim)
        self.bottleneck_out = ResidualConvBlock(transformer_dim * 2, c4, dropout=dropout * 0.5)

        # Attention-Gated U-Net Decoder
        self.dec4 = DecoderBlock(c4, c4, c3, dropout=dropout * 0.5)
        self.dec3 = DecoderBlock(c3, c3, c2, dropout=dropout * 0.5)
        self.dec2 = DecoderBlock(c2, c2, c1)
        self.dec1 = DecoderBlock(c1, c1, c1)

        self.seg_head = nn.Sequential(
            nn.Conv2d(c1, c1, kernel_size=3, padding=1, bias=False),
            _get_norm(c1),
            nn.GELU(),
            nn.Conv2d(c1, out_channels, kernel_size=1),
        )

    def _get_pos_embed(self, h: int, w: int) -> torch.Tensor:
        if (h, w) == self.base_grid_size:
            return self.pos_embed
        return F.interpolate(self.pos_embed, size=(h, w), mode="bilinear", align_corners=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Encoder
        s1 = self.enc1(x)              # [B, c1, H, W]
        s2 = self.enc2(self.pool1(s1)) # [B, c2, H/2, W/2]
        s3 = self.enc3(self.pool2(s2)) # [B, c3, H/4, W/4]
        s4 = self.enc4(self.pool3(s3)) # [B, c4, H/8, W/8]

        b_feat = self.bottleneck_in(self.pool4(s4))  # [B, D, H/16, W/16]
        b, d, h, w = b_feat.shape

        # Spatial Transformer
        pos = self._get_pos_embed(h, w)
        tokens = (b_feat + pos).flatten(2).transpose(1, 2)  # [B, H*W, D]
        for blk in self.transformer:
            tokens = blk(tokens)
        tokens = self.transformer_norm(tokens)
        t_feat = tokens.transpose(1, 2).reshape(b, d, h, w)

        # Fuse CNN bottleneck and Transformer global context
        z = self.bottleneck_out(torch.cat([b_feat, t_feat], dim=1))

        # Decoder with attention-gated skips
        d4 = self.dec4(z, s4)
        d3 = self.dec3(d4, s3)
        d2 = self.dec2(d3, s2)
        d1 = self.dec1(d2, s1)

        return self.seg_head(d1)
