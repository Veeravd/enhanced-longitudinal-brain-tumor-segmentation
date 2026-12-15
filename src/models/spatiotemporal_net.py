"""Spatio-Temporal Growth Prediction Network combining CNN encoder, ConvLSTM, and multi-task heads."""

from typing import Dict, Sequence, Union
import torch
import torch.nn as nn
import torch.nn.functional as F

from .cnn_transformer import ResidualConvBlock, _get_norm
from .convlstm import ConvLSTM2d


class SpatioTemporalGrowthNet(nn.Module):
    """
    Predicts future tumor segmentation mask, growth rate, and progression class
    from a sequence of multi-timepoint MRI + segmentation probability maps.

    Input:
        x: [B, T, 4, H, W] (3 MRI channels + 1 tumor probability mask per timepoint)
    Outputs:
        dict with:
          - pred_mask_logits: [B, 1, H, W]
          - growth_rate: [B, 1]
          - progression_logits: [B, 3] (0: Regressing, 1: Stable, 2: Progressing)
    """

    def __init__(
        self,
        in_channels: int = 4,
        base_channels: int = 32,
        convlstm_hidden_dims: Union[int, Sequence[int]] = (128, 128),
        num_classes: int = 3,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 4

        if isinstance(convlstm_hidden_dims, int):
            hidden_dims = [convlstm_hidden_dims]
        else:
            hidden_dims = list(convlstm_hidden_dims)
        lstm_dim = hidden_dims[-1]

        # Shared Per-Timepoint Spatial Encoder
        self.enc1 = ResidualConvBlock(in_channels, c1)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = ResidualConvBlock(c1, c2)
        self.pool2 = nn.MaxPool2d(2)
        self.enc3 = ResidualConvBlock(c2, c3, dropout=dropout * 0.5)
        self.pool3 = nn.MaxPool2d(2)
        self.enc4 = ResidualConvBlock(c3, c3, dropout=dropout * 0.5)

        # Temporal ConvLSTM over [B, T, c3, H/8, W/8]
        self.convlstm = ConvLSTM2d(
            input_dim=c3,
            hidden_dims=hidden_dims,
            kernel_size=3,
            batch_first=True,
        )

        # Future-Mask Decoder (conditioned on ConvLSTM hidden state + last-frame skips)
        self.bridge = ResidualConvBlock(lstm_dim + c3, c3, dropout=dropout * 0.5)
        self.up3 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(c3, c3, kernel_size=3, padding=1, bias=False),
            _get_norm(c3),
            nn.GELU(),
        )
        self.dec3 = ResidualConvBlock(c3 + c3, c2)
        self.up2 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(c2, c2, kernel_size=3, padding=1, bias=False),
            _get_norm(c2),
            nn.GELU(),
        )
        self.dec2 = ResidualConvBlock(c2 + c2, c1)
        self.up1 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(c1, c1, kernel_size=3, padding=1, bias=False),
            _get_norm(c1),
            nn.GELU(),
        )
        self.dec1 = ResidualConvBlock(c1 + c1 + 1, c1)
        self.mask_head = nn.Conv2d(c1, 1, kernel_size=1)

        # Multi-task temporal trajectory head (spatial ConvLSTM features + geometric mask trajectory stats)
        # Spatial stats: avg(h_T) [lstm_dim] + max(h_T) [lstm_dim] + avg(s4_last - s4_first) [c3]
        # Geometric stats: [area_first, area_last, abs_delta, rel_delta, recent_delta, mask_max_prob] -> 6 dims
        geom_proj_dim = 32
        self.geom_mlp = nn.Sequential(
            nn.Linear(6, geom_proj_dim),
            nn.GELU(),
            nn.Linear(geom_proj_dim, geom_proj_dim),
            nn.GELU(),
        )

        head_in_dim = lstm_dim * 2 + c3 + geom_proj_dim
        self.shared_temporal_mlp = nn.Sequential(
            nn.Linear(head_in_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.GELU(),
        )
        self.growth_rate_head = nn.Linear(64, 1)
        self.progression_head = nn.Linear(64, num_classes)

    def _compute_geometric_trajectory(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extracts normalized tumor mask area dynamics directly from channel 3 of input [B, T, 4, H, W].
        """
        masks = x[:, :, 3, :, :]  # [B, T, H, W]
        areas = masks.mean(dim=(2, 3))  # [B, T], fraction of image occupied by tumor
        area_first = areas[:, 0]
        area_last = areas[:, -1]
        abs_delta = area_last - area_first
        eps = 1e-4
        rel_delta = abs_delta / (area_first + eps)
        recent_delta = (areas[:, -1] - areas[:, -2]) / (areas[:, -2] + eps) if areas.shape[1] >= 2 else rel_delta
        max_prob = masks[:, -1].amax(dim=(1, 2))
        stats = torch.stack(
            [area_first * 100.0, area_last * 100.0, abs_delta * 100.0, rel_delta, recent_delta, max_prob],
            dim=-1,
        )
        return torch.clamp(stats, -10.0, 10.0)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        if x.ndim != 5:
            raise ValueError(f"Expected 5D input [B, T, C, H, W], got shape {tuple(x.shape)}")

        b, t, c, h, w = x.shape
        flat = x.reshape(b * t, c, h, w)

        s1 = self.enc1(flat)               # [B*T, c1, H, W]
        s2 = self.enc2(self.pool1(s1))     # [B*T, c2, H/2, W/2]
        s3 = self.enc3(self.pool2(s2))     # [B*T, c3, H/4, W/4]
        s4 = self.enc4(self.pool3(s3))     # [B*T, c3, H/8, W/8]

        _, c_bot, hb, wb = s4.shape
        seq_feat = s4.reshape(b, t, c_bot, hb, wb)

        _, last_states = self.convlstm(seq_feat)
        h_last = last_states[-1][0]  # [B, lstm_dim, H/8, W/8]

        # Extract last timepoint skip features for crisp spatial alignment
        s1_last = s1.reshape(b, t, -1, h, w)[:, -1]
        s2_last = s2.reshape(b, t, -1, s2.shape[2], s2.shape[3])[:, -1]
        s3_last = s3.reshape(b, t, -1, s3.shape[2], s3.shape[3])[:, -1]
        s4_first = seq_feat[:, 0]
        s4_last = seq_feat[:, -1]

        # Future-Mask Decoder
        z = self.bridge(torch.cat([h_last, s4_last], dim=1))
        d3 = self.up3(z)
        if d3.shape[2:] != s3_last.shape[2:]:
            d3 = F.interpolate(d3, size=s3_last.shape[2:], mode="bilinear", align_corners=False)
        d3 = self.dec3(torch.cat([d3, s3_last], dim=1))

        d2 = self.up2(d3)
        if d2.shape[2:] != s2_last.shape[2:]:
            d2 = F.interpolate(d2, size=s2_last.shape[2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([d2, s2_last], dim=1))

        d1 = self.up1(d2)
        if d1.shape[2:] != s1_last.shape[2:]:
            d1 = F.interpolate(d1, size=s1_last.shape[2:], mode="bilinear", align_corners=False)
        last_mask = x[:, -1, 3:4, :, :]
        d1 = self.dec1(torch.cat([d1, s1_last, last_mask], dim=1))
        pred_mask_logits = self.mask_head(d1)

        # Temporal Growth & Progression Heads
        h_avg = F.adaptive_avg_pool2d(h_last, 1).flatten(1)
        h_max = F.adaptive_max_pool2d(h_last, 1).flatten(1)
        diff_avg = F.adaptive_avg_pool2d(s4_last - s4_first, 1).flatten(1)
        geom_emb = self.geom_mlp(self._compute_geometric_trajectory(x))

        temporal_repr = torch.cat([h_avg, h_max, diff_avg, geom_emb], dim=1)
        hidden_vec = self.shared_temporal_mlp(temporal_repr)

        growth_rate = self.growth_rate_head(hidden_vec)
        progression_logits = self.progression_head(hidden_vec)

        return {
            "pred_mask_logits": pred_mask_logits,
            "growth_rate": growth_rate,
            "progression_logits": progression_logits,
        }
