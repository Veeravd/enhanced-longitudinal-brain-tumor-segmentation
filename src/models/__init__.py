"""Model definitions, losses, metrics, and explainability utilities."""

from .cnn_transformer import HybridCNNTransformerUNet
from .baseline_unet import BaselineCNNUNet
from .convlstm import ConvLSTMCell, ConvLSTM2d
from .spatiotemporal_net import SpatioTemporalGrowthNet
from .losses import (
    DiceLoss,
    IoULoss,
    FocalLoss,
    BoundaryLoss,
    CombinedSegmentationLoss,
    SpatioTemporalGrowthLoss,
)
from .metrics import (
    dice_coefficient,
    iou_score,
    pixel_accuracy,
    precision_recall_f1,
    hausdorff_or_boundary_f1,
    volume_mae,
    progression_accuracy,
)
from .explainability import (
    SegmentationExplainer,
    GrowthExplainer,
    compute_seg_gradcam_and_attention,
    compute_growth_gradcam,
    heatmap_to_rgb_overlay,
)

__all__ = [
    "HybridCNNTransformerUNet",
    "BaselineCNNUNet",
    "ConvLSTMCell",
    "ConvLSTM2d",
    "SpatioTemporalGrowthNet",
    "DiceLoss",
    "IoULoss",
    "FocalLoss",
    "BoundaryLoss",
    "CombinedSegmentationLoss",
    "SpatioTemporalGrowthLoss",
    "dice_coefficient",
    "iou_score",
    "pixel_accuracy",
    "precision_recall_f1",
    "hausdorff_or_boundary_f1",
    "volume_mae",
    "progression_accuracy",
    "SegmentationExplainer",
    "GrowthExplainer",
    "compute_seg_gradcam_and_attention",
    "compute_growth_gradcam",
    "heatmap_to_rgb_overlay",
]
