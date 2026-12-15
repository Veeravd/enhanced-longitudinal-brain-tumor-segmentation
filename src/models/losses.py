"""Loss functions for Brain Tumor Segmentation and Spatio-Temporal Growth Prediction."""

from typing import Dict, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    """Soft Dice loss computed over batch spatial dimensions."""

    def __init__(self, smooth: float = 1.0) -> None:
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        targets = targets.float()
        intersection = torch.sum(probs * targets, dim=(0, 2, 3))
        union = torch.sum(probs, dim=(0, 2, 3)) + torch.sum(targets, dim=(0, 2, 3))
        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        return 1.0 - dice.mean()


class IoULoss(nn.Module):
    """Soft Jaccard / IoU loss."""

    def __init__(self, smooth: float = 1.0) -> None:
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        targets = targets.float()
        intersection = torch.sum(probs * targets, dim=(0, 2, 3))
        total = torch.sum(probs + targets, dim=(0, 2, 3))
        union = total - intersection
        iou = (intersection + self.smooth) / (union + self.smooth)
        return 1.0 - iou.mean()


class FocalLoss(nn.Module):
    """Binary Focal Loss with logits for foreground-background class imbalance."""

    def __init__(self, alpha: float = 0.65, gamma: float = 2.0) -> None:
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        targets = targets.float()
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        probs = torch.sigmoid(logits)
        p_t = probs * targets + (1.0 - probs) * (1.0 - targets)
        alpha_t = self.alpha * targets + (1.0 - self.alpha) * (1.0 - targets)
        focal_weight = alpha_t * ((1.0 - p_t) ** self.gamma)
        return (focal_weight * bce).mean()


class BoundaryLoss(nn.Module):
    """
    Differentiable morphological boundary loss emphasizing sharp tumor contours.
    Extracts soft morphological gradients (dilation - erosion) on predictions & targets.
    """

    def __init__(self, kernel_size: int = 5, smooth: float = 1.0) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.padding = kernel_size // 2
        self.smooth = smooth

    def _soft_boundary(self, mask: torch.Tensor) -> torch.Tensor:
        dilated = F.max_pool2d(mask, kernel_size=self.kernel_size, stride=1, padding=self.padding)
        eroded = -F.max_pool2d(-mask, kernel_size=self.kernel_size, stride=1, padding=self.padding)
        return torch.clamp(dilated - eroded, min=0.0, max=1.0)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        targets = targets.float()
        pred_b = self._soft_boundary(probs)
        targ_b = self._soft_boundary(targets)

        l1 = F.l1_loss(pred_b, targ_b)
        inter = torch.sum(pred_b * targ_b, dim=(0, 2, 3))
        union = torch.sum(pred_b, dim=(0, 2, 3)) + torch.sum(targ_b, dim=(0, 2, 3))
        b_dice = (2.0 * inter + self.smooth) / (union + self.smooth)
        return l1 + (1.0 - b_dice.mean())


class CombinedSegmentationLoss(nn.Module):
    """Combined Dice + IoU + BCEWithLogits + Focal + Boundary loss for segmentation."""

    def __init__(
        self,
        dice_weight: float = 1.0,
        iou_weight: float = 0.5,
        bce_weight: float = 0.5,
        focal_weight: float = 0.5,
        boundary_weight: float = 0.5,
    ) -> None:
        super().__init__()
        self.dice_weight = dice_weight
        self.iou_weight = iou_weight
        self.bce_weight = bce_weight
        self.focal_weight = focal_weight
        self.boundary_weight = boundary_weight

        self.dice = DiceLoss()
        self.iou = IoULoss()
        self.bce = nn.BCEWithLogitsLoss()
        self.focal = FocalLoss()
        self.boundary = BoundaryLoss()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        targets = targets.float()
        loss = (
            self.dice_weight * self.dice(logits, targets)
            + self.iou_weight * self.iou(logits, targets)
            + self.bce_weight * self.bce(logits, targets)
            + self.focal_weight * self.focal(logits, targets)
            + self.boundary_weight * self.boundary(logits, targets)
        )
        return loss


class SpatioTemporalGrowthLoss(nn.Module):
    """Multi-task loss for SpatioTemporalGrowthNet (future mask + growth rate + progression)."""

    def __init__(
        self,
        mask_weight: float = 1.0,
        growth_weight: float = 2.0,
        progression_weight: float = 1.0,
    ) -> None:
        super().__init__()
        self.mask_weight = mask_weight
        self.growth_weight = growth_weight
        self.progression_weight = progression_weight

        self.seg_loss = CombinedSegmentationLoss(
            dice_weight=1.0,
            iou_weight=0.5,
            bce_weight=0.5,
            focal_weight=0.25,
            boundary_weight=0.25,
        )
        self.smooth_l1 = nn.SmoothL1Loss(beta=0.1)
        self.ce = nn.CrossEntropyLoss(label_smoothing=0.05)

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        target_mask: torch.Tensor,
        target_growth_rate: torch.Tensor,
        target_prog_label: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        pred_mask_logits = outputs["pred_mask_logits"]
        pred_growth = outputs["growth_rate"].squeeze(-1)
        pred_prog = outputs["progression_logits"]

        l_mask = self.seg_loss(pred_mask_logits, target_mask.float())
        l_growth = self.smooth_l1(pred_growth, target_growth_rate.float().view(-1))
        l_prog = self.ce(pred_prog, target_prog_label.long().view(-1))

        total = (
            self.mask_weight * l_mask
            + self.growth_weight * l_growth
            + self.progression_weight * l_prog
        )
        breakdown = {
            "total": float(total.detach().item()),
            "mask": float(l_mask.detach().item()),
            "growth": float(l_growth.detach().item()),
            "progression": float(l_prog.detach().item()),
        }
        return total, breakdown
