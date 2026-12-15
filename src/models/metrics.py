"""Evaluation metrics for Brain Tumor Segmentation and Spatio-Temporal Growth Prediction."""

from typing import Dict
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt


def _to_binary_masks(
    preds: torch.Tensor,
    targets: torch.Tensor,
    threshold: float = 0.5,
    from_logits: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    if from_logits:
        probs = torch.sigmoid(preds)
    else:
        probs = preds
    pred_bin = (probs >= threshold).float()
    targ_bin = (targets >= 0.5).float()
    return pred_bin, targ_bin


def dice_coefficient(
    preds: torch.Tensor,
    targets: torch.Tensor,
    threshold: float = 0.5,
    from_logits: bool = True,
    smooth: float = 1e-6,
) -> float:
    """Exact Sørensen–Dice coefficient over the provided tensor batch."""
    pred_bin, targ_bin = _to_binary_masks(preds, targets, threshold, from_logits)
    intersection = torch.sum(pred_bin * targ_bin).item()
    denom = torch.sum(pred_bin).item() + torch.sum(targ_bin).item()
    if denom == 0:
        return 1.0
    return float((2.0 * intersection + smooth) / (denom + smooth))


def iou_score(
    preds: torch.Tensor,
    targets: torch.Tensor,
    threshold: float = 0.5,
    from_logits: bool = True,
    smooth: float = 1e-6,
) -> float:
    """Exact Intersection over Union (Jaccard index)."""
    pred_bin, targ_bin = _to_binary_masks(preds, targets, threshold, from_logits)
    intersection = torch.sum(pred_bin * targ_bin).item()
    union = torch.sum(pred_bin).item() + torch.sum(targ_bin).item() - intersection
    if union == 0:
        return 1.0
    return float((intersection + smooth) / (union + smooth))


def pixel_accuracy(
    preds: torch.Tensor,
    targets: torch.Tensor,
    threshold: float = 0.5,
    from_logits: bool = True,
) -> float:
    """Exact pixel-wise classification accuracy."""
    pred_bin, targ_bin = _to_binary_masks(preds, targets, threshold, from_logits)
    correct = torch.sum(pred_bin == targ_bin).item()
    total = pred_bin.numel()
    return float(correct / max(total, 1))


def precision_recall_f1(
    preds: torch.Tensor,
    targets: torch.Tensor,
    threshold: float = 0.5,
    from_logits: bool = True,
    eps: float = 1e-6,
) -> Dict[str, float]:
    """Exact pixel-level precision, recall, and F1 score."""
    pred_bin, targ_bin = _to_binary_masks(preds, targets, threshold, from_logits)
    tp = torch.sum(pred_bin * targ_bin).item()
    fp = torch.sum(pred_bin * (1.0 - targ_bin)).item()
    fn = torch.sum((1.0 - pred_bin) * targ_bin).item()

    if tp + fp == 0 and tp + fn == 0:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0}

    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    f1 = 2.0 * precision * recall / (precision + recall + eps)
    return {"precision": float(precision), "recall": float(recall), "f1": float(f1)}


def _extract_boundary(mask_t: torch.Tensor) -> torch.Tensor:
    dil = F.max_pool2d(mask_t, kernel_size=3, stride=1, padding=1)
    ero = -F.max_pool2d(-mask_t, kernel_size=3, stride=1, padding=1)
    return (dil - ero > 0.5).float()


def hausdorff_or_boundary_f1(
    preds: torch.Tensor,
    targets: torch.Tensor,
    threshold: float = 0.5,
    from_logits: bool = True,
    dilation_radius: int = 2,
    eps: float = 1e-6,
) -> Dict[str, float]:
    """
    Computes Boundary F1-score (within tolerance `dilation_radius` px) and
    mean 95th-percentile Hausdorff Distance (HD95 in pixels) over non-empty masks.
    """
    pred_bin, targ_bin = _to_binary_masks(preds, targets, threshold, from_logits)
    if pred_bin.ndim == 3:
        pred_bin = pred_bin.unsqueeze(1)
        targ_bin = targ_bin.unsqueeze(1)

    pred_b = _extract_boundary(pred_bin)
    targ_b = _extract_boundary(targ_bin)

    k = 2 * dilation_radius + 1
    pred_b_dil = F.max_pool2d(pred_b, kernel_size=k, stride=1, padding=dilation_radius)
    targ_b_dil = F.max_pool2d(targ_b, kernel_size=k, stride=1, padding=dilation_radius)

    tp_p = torch.sum(pred_b * targ_b_dil).item()
    tp_t = torch.sum(targ_b * pred_b_dil).item()
    p_total = torch.sum(pred_b).item()
    t_total = torch.sum(targ_b).item()

    if p_total == 0 and t_total == 0:
        boundary_f1 = 1.0
    else:
        b_prec = tp_p / (p_total + eps)
        b_rec = tp_t / (t_total + eps)
        boundary_f1 = (2.0 * b_prec * b_rec) / (b_prec + b_rec + eps)

    # Compute HD95 on non-empty pairs
    hd95_list = []
    pred_np = pred_b[:, 0].detach().cpu().numpy().astype(bool)
    targ_np = targ_b[:, 0].detach().cpu().numpy().astype(bool)
    for pb, tb in zip(pred_np, targ_np):
        if pb.any() and tb.any():
            dt_t = distance_transform_edt(~tb)
            dt_p = distance_transform_edt(~pb)
            d1 = dt_t[pb]
            d2 = dt_p[tb]
            all_d = np.concatenate([d1, d2])
            hd95_list.append(float(np.percentile(all_d, 95)))
        elif pb.any() or tb.any():
            # Penalty when one mask is empty and the other is not
            hd95_list.append(float(max(pb.shape)))

    hd95 = float(np.mean(hd95_list)) if hd95_list else 0.0
    return {"boundary_f1": float(boundary_f1), "hd95": hd95}


def volume_mae(pred_growth_rate: torch.Tensor, target_growth_rate: torch.Tensor) -> float:
    """Mean Absolute Error of predicted relative tumor area/volume growth rate."""
    pred = pred_growth_rate.detach().float().view(-1)
    targ = target_growth_rate.detach().float().view(-1)
    return float(torch.mean(torch.abs(pred - targ)).item())


def progression_accuracy(pred_logits: torch.Tensor, target_labels: torch.Tensor) -> float:
    """Classification accuracy across 0=Regressing, 1=Stable, 2=Progressing."""
    preds = torch.argmax(pred_logits.detach(), dim=-1).view(-1)
    targs = target_labels.detach().long().view(-1)
    return float((preds == targs).float().mean().item())
