"""Held-out test-set evaluation, ablation, diagnostics, XAI grids, and plotting."""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
import torch
from torch.utils.data import DataLoader

from src.data.dataset import BrainTumorSegDataset, LongitudinalTumorDataset
from src.models import (
    BaselineCNNUNet,
    HybridCNNTransformerUNet,
    SegmentationExplainer,
    SpatioTemporalGrowthNet,
    dice_coefficient,
    hausdorff_or_boundary_f1,
    iou_score,
    pixel_accuracy,
    precision_recall_f1,
    progression_accuracy,
    volume_mae,
)
from src.train import _unpack_longitudinal_batch, get_device, load_config


PROGRESSION_NAMES = {0: "Regressing", 1: "Stable", 2: "Progressing"}


def _fast_exact_pixel_roc_pr(
    probs: torch.Tensor,
    targets: torch.Tensor,
    stride: int = 8,
) -> Dict[str, Any]:
    """Compute pixel-level ROC AUC, PR AUC, and downsampled curves via uniform deterministic striding."""
    p_flat = probs.numpy().ravel()[::stride]
    t_flat = (targets.numpy().ravel()[::stride] >= 0.5).astype(np.int32)

    roc_auc = float(roc_auc_score(t_flat, p_flat))
    pr_auc = float(average_precision_score(t_flat, p_flat))

    fpr, tpr, _ = roc_curve(t_flat, p_flat)
    prec, rec, _ = precision_recall_curve(t_flat, p_flat)

    r_step = max(1, len(fpr) // 250)
    p_step = max(1, len(prec) // 250)
    return {
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "fpr": fpr[::r_step],
        "tpr": tpr[::r_step],
        "precision": prec[::p_step],
        "recall": rec[::p_step],
    }


@torch.no_grad()
def _evaluate_seg_model(
    model: torch.nn.Module,
    ckpt: Dict[str, Any],
    ckpt_path: str,
    model_name: str,
    test_ds: BrainTumorSegDataset,
    batch_size: int,
    device: torch.device,
) -> Dict[str, Any]:
    threshold = float(ckpt.get("threshold", 0.5))
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    all_probs: List[torch.Tensor] = []
    all_targs: List[torch.Tensor] = []
    all_imgs: List[torch.Tensor] = []
    patient_ids: List[str] = []

    for batch in test_loader:
        images, masks, meta = batch
        logits = model(images.to(device))
        probs = torch.sigmoid(logits).cpu()
        all_probs.append(probs)
        all_targs.append(masks.cpu())
        all_imgs.append(images.cpu())
        patient_ids.extend(list(meta["patient_id"]))

    probs_cat = torch.cat(all_probs, dim=0)
    targs_cat = torch.cat(all_targs, dim=0)
    imgs_cat = torch.cat(all_imgs, dim=0)

    overall_dice = dice_coefficient(probs_cat, targs_cat, threshold=threshold, from_logits=False)
    overall_iou = iou_score(probs_cat, targs_cat, threshold=threshold, from_logits=False)
    overall_acc = pixel_accuracy(probs_cat, targs_cat, threshold=threshold, from_logits=False)
    overall_prf = precision_recall_f1(probs_cat, targs_cat, threshold=threshold, from_logits=False)
    overall_bound = hausdorff_or_boundary_f1(probs_cat, targs_cat, threshold=threshold, from_logits=False)

    tumor_mask_indices = [i for i in range(len(targs_cat)) if targs_cat[i].sum().item() > 0]
    empty_mask_indices = [i for i in range(len(targs_cat)) if targs_cat[i].sum().item() == 0]

    per_slice_all_dice: List[float] = []
    per_slice_tumor_dice: List[float] = []
    per_slice_tumor_iou: List[float] = []
    empty_specificity: List[float] = []
    by_patient: Dict[str, Dict[str, float]] = defaultdict(lambda: {"inter": 0.0, "p": 0.0, "t": 0.0})

    pred_bin = (probs_cat >= threshold).float()
    targ_bin = (targs_cat >= 0.5).float()

    for i in range(len(targs_cat)):
        p_i = pred_bin[i]
        t_i = targ_bin[i]
        p_sum = float(p_i.sum().item())
        t_sum = float(t_i.sum().item())
        inter = float((p_i * t_i).sum().item())
        pid = patient_ids[i]

        by_patient[pid]["inter"] += inter
        by_patient[pid]["p"] += p_sum
        by_patient[pid]["t"] += t_sum

        d = 1.0 if (t_sum == 0 and p_sum == 0) else (2.0 * inter + 1e-6) / (p_sum + t_sum + 1e-6)
        per_slice_all_dice.append(d)

        if t_sum > 0:
            per_slice_tumor_dice.append(d)
            union = p_sum + t_sum - inter
            per_slice_tumor_iou.append((inter + 1e-6) / (union + 1e-6))
        else:
            empty_specificity.append(1.0 if p_sum == 0 else 0.0)

    per_patient_dice = {
        pid: float((2.0 * v["inter"] + 1e-6) / (v["p"] + v["t"] + 1e-6))
        for pid, v in sorted(by_patient.items())
    }

    if tumor_mask_indices:
        t_probs = probs_cat[tumor_mask_indices]
        t_targs = targs_cat[tumor_mask_indices]
        tumor_global_dice = dice_coefficient(t_probs, t_targs, threshold=threshold, from_logits=False)
        tumor_global_iou = iou_score(t_probs, t_targs, threshold=threshold, from_logits=False)
        tumor_acc = pixel_accuracy(t_probs, t_targs, threshold=threshold, from_logits=False)
        tumor_prf = precision_recall_f1(t_probs, t_targs, threshold=threshold, from_logits=False)
        tumor_bound = hausdorff_or_boundary_f1(t_probs, t_targs, threshold=threshold, from_logits=False)
    else:
        tumor_global_dice = overall_dice
        tumor_global_iou = overall_iou
        tumor_acc = overall_acc
        tumor_prf = overall_prf
        tumor_bound = overall_bound

    roc_pr = _fast_exact_pixel_roc_pr(probs_cat, targs_cat)

    metrics = {
        "model": model_name,
        "checkpoint": ckpt_path,
        "best_epoch": int(ckpt.get("epoch", 0)),
        "threshold": threshold,
        "num_params": int(sum(p.numel() for p in model.parameters())),
        "test_total_slices": int(len(targs_cat)),
        "test_tumor_slices": int(len(tumor_mask_indices)),
        "test_empty_slices": int(len(empty_mask_indices)),
        "overall_slices": {
            "dice": float(overall_dice),
            "mean_slice_dice": float(np.mean(per_slice_all_dice)) if per_slice_all_dice else 0.0,
            "iou": float(overall_iou),
            "pixel_accuracy": float(overall_acc),
            "precision": float(overall_prf["precision"]),
            "recall": float(overall_prf["recall"]),
            "f1": float(overall_prf["f1"]),
            "boundary_f1": float(overall_bound["boundary_f1"]),
            "hd95": float(overall_bound["hd95"]),
            "empty_slice_specificity": float(np.mean(empty_specificity)) if empty_specificity else 1.0,
        },
        "tumor_slices": {
            "dice": float(tumor_global_dice),
            "mean_slice_dice": float(np.mean(per_slice_tumor_dice)) if per_slice_tumor_dice else 0.0,
            "iou": float(tumor_global_iou),
            "mean_slice_iou": float(np.mean(per_slice_tumor_iou)) if per_slice_tumor_iou else 0.0,
            "pixel_accuracy": float(tumor_acc),
            "precision": float(tumor_prf["precision"]),
            "recall": float(tumor_prf["recall"]),
            "f1": float(tumor_prf["f1"]),
            "boundary_f1": float(tumor_bound["boundary_f1"]),
            "hd95": float(tumor_bound["hd95"]),
        },
    }

    return {
        "metrics": metrics,
        "roc_pr": roc_pr,
        "per_patient_dice": per_patient_dice,
        "samples": {
            "images": imgs_cat,
            "targets": targs_cat,
            "probs": probs_cat,
            "tumor_indices": tumor_mask_indices,
            "threshold": threshold,
            "model": model,
        },
    }


def evaluate_segmentation(cfg: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    paths_cfg = cfg["paths"]
    data_cfg = cfg["data"]
    ckpt_path = paths_cfg["seg_checkpoint"]
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    m_cfg = ckpt.get("model_config", cfg["segmentation_model"])

    model = HybridCNNTransformerUNet(
        in_channels=int(m_cfg["in_channels"]),
        out_channels=int(m_cfg["out_channels"]),
        base_channels=int(m_cfg["base_channels"]),
        transformer_dim=int(m_cfg["transformer_dim"]),
        transformer_heads=int(m_cfg["transformer_heads"]),
        transformer_layers=int(m_cfg["transformer_layers"]),
        mlp_ratio=float(m_cfg.get("mlp_ratio", 4.0)),
        dropout=float(m_cfg.get("dropout", 0.1)),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    test_ds = BrainTumorSegDataset(split="test", img_size=int(data_cfg["img_size"]), augment=False)
    return _evaluate_seg_model(
        model=model,
        ckpt=ckpt,
        ckpt_path=ckpt_path,
        model_name="HybridCNNTransformerUNet",
        test_ds=test_ds,
        batch_size=int(cfg["training_seg"]["batch_size"]),
        device=device,
    )


def evaluate_baseline(cfg: Dict[str, Any], device: torch.device) -> Optional[Dict[str, Any]]:
    paths_cfg = cfg["paths"]
    ckpt_path = paths_cfg.get("baseline_checkpoint", "checkpoints/baseline_unet.pt")
    if not Path(ckpt_path).exists():
        return None

    data_cfg = cfg["data"]
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    m_cfg = ckpt.get("model_config", cfg.get("baseline_model", {}))

    model = BaselineCNNUNet(
        in_channels=int(m_cfg.get("in_channels", 3)),
        out_channels=int(m_cfg.get("out_channels", 1)),
        base_channels=int(m_cfg.get("base_channels", 24)),
        dropout=float(m_cfg.get("dropout", 0.2)),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    test_ds = BrainTumorSegDataset(split="test", img_size=int(data_cfg["img_size"]), augment=False)
    return _evaluate_seg_model(
        model=model,
        ckpt=ckpt,
        ckpt_path=ckpt_path,
        model_name="BaselineCNNUNet",
        test_ds=test_ds,
        batch_size=int(cfg["training_seg"]["batch_size"]),
        device=device,
    )


@torch.no_grad()
def evaluate_growth(cfg: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    paths_cfg = cfg["paths"]
    data_cfg = cfg["data"]
    ckpt_path = paths_cfg["growth_checkpoint"]

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    m_cfg = ckpt.get("model_config", cfg["growth_model"])
    threshold = float(ckpt.get("threshold", cfg["training_growth"].get("threshold", 0.5)))

    model = SpatioTemporalGrowthNet(
        in_channels=int(m_cfg["in_channels"]),
        base_channels=int(m_cfg["base_channels"]),
        convlstm_hidden_dims=list(m_cfg["convlstm_hidden_dims"]),
        num_classes=int(m_cfg["num_classes"]),
        dropout=float(m_cfg.get("dropout", 0.15)),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    test_ds = LongitudinalTumorDataset(
        split="test",
        seq_len=int(data_cfg["seq_len"]),
        img_size=int(data_cfg["img_size"]),
    )
    test_loader = DataLoader(test_ds, batch_size=int(cfg["training_growth"]["batch_size"]), shuffle=False)

    all_probs: List[torch.Tensor] = []
    all_targs: List[torch.Tensor] = []
    all_pg: List[torch.Tensor] = []
    all_tg: List[torch.Tensor] = []
    all_pp: List[torch.Tensor] = []
    all_tp: List[torch.Tensor] = []
    sample_seq_imgs: List[torch.Tensor] = []
    sample_seq_masks: List[torch.Tensor] = []

    for batch in test_loader:
        seq_imgs, seq_masks, _, target_mask, growth_label, growth_rate = _unpack_longitudinal_batch(batch)
        x_seq = torch.cat([seq_imgs, seq_masks], dim=2).to(device)
        out = model(x_seq)

        all_probs.append(torch.sigmoid(out["pred_mask_logits"]).cpu())
        all_targs.append(target_mask.cpu())
        all_pg.append(out["growth_rate"].cpu())
        all_tg.append(growth_rate.cpu())
        all_pp.append(out["progression_logits"].cpu())
        all_tp.append(growth_label.cpu())

        if len(sample_seq_imgs) < 4:
            sample_seq_imgs.append(seq_imgs.cpu())
            sample_seq_masks.append(seq_masks.cpu())

    probs_cat = torch.cat(all_probs, dim=0)
    targs_cat = torch.cat(all_targs, dim=0)
    pg_cat = torch.cat(all_pg, dim=0)
    tg_cat = torch.cat(all_tg, dim=0)
    pp_cat = torch.cat(all_pp, dim=0)
    tp_cat = torch.cat(all_tp, dim=0)

    future_dice = dice_coefficient(probs_cat, targs_cat, threshold=threshold, from_logits=False)
    future_iou = iou_score(probs_cat, targs_cat, threshold=threshold, from_logits=False)
    future_acc = pixel_accuracy(probs_cat, targs_cat, threshold=threshold, from_logits=False)
    future_prf = precision_recall_f1(probs_cat, targs_cat, threshold=threshold, from_logits=False)
    future_bound = hausdorff_or_boundary_f1(probs_cat, targs_cat, threshold=threshold, from_logits=False)
    mae = volume_mae(pg_cat, tg_cat)
    prog_acc = progression_accuracy(pp_cat, tp_cat)

    prog_probs = torch.softmax(pp_cat, dim=-1).numpy()
    pred_cls = np.argmax(prog_probs, axis=-1)
    targ_cls = tp_cat.numpy()
    cm = confusion_matrix(targ_cls, pred_cls, labels=[0, 1, 2])

    per_class_acc = {}
    per_class_roc_auc = {}
    roc_curves: Dict[str, Tuple[np.ndarray, np.ndarray, float]] = {}
    for cls_id, cls_name in PROGRESSION_NAMES.items():
        mask = targ_cls == cls_id
        if mask.any():
            per_class_acc[cls_name] = float((pred_cls[mask] == targ_cls[mask]).mean())
            y_bin = (targ_cls == cls_id).astype(np.int32)
            auc_val = float(roc_auc_score(y_bin, prog_probs[:, cls_id]))
            fpr_c, tpr_c, _ = roc_curve(y_bin, prog_probs[:, cls_id])
            per_class_roc_auc[cls_name] = auc_val
            roc_curves[cls_name] = (fpr_c, tpr_c, auc_val)

    macro_roc_auc = float(np.mean(list(per_class_roc_auc.values()))) if per_class_roc_auc else 0.0

    metrics = {
        "model": "SpatioTemporalGrowthNet",
        "checkpoint": ckpt_path,
        "best_epoch": int(ckpt.get("epoch", 0)),
        "threshold": threshold,
        "num_params": int(sum(p.numel() for p in model.parameters())),
        "test_sequences": int(len(targs_cat)),
        "future_mask_dice": float(future_dice),
        "future_mask_iou": float(future_iou),
        "future_mask_pixel_accuracy": float(future_acc),
        "future_mask_precision": float(future_prf["precision"]),
        "future_mask_recall": float(future_prf["recall"]),
        "future_mask_f1": float(future_prf["f1"]),
        "future_mask_boundary_f1": float(future_bound["boundary_f1"]),
        "future_mask_hd95": float(future_bound["hd95"]),
        "volume_mae": float(mae),
        "progression_accuracy": float(prog_acc),
        "per_class_progression_accuracy": per_class_acc,
    }

    return {
        "metrics": metrics,
        "diagnostics": {
            "confusion_matrix": cm.tolist(),
            "roc_auc": {
                "macro": macro_roc_auc,
                **per_class_roc_auc,
            },
            "roc_curves": roc_curves,
        },
        "samples": {
            "seq_imgs": torch.cat(sample_seq_imgs, dim=0) if sample_seq_imgs else None,
            "seq_masks": torch.cat(sample_seq_masks, dim=0) if sample_seq_masks else None,
            "target_masks": targs_cat,
            "pred_probs": probs_cat,
            "pred_growth": pg_cat,
            "targ_growth": tg_cat,
            "pred_cls": pred_cls,
            "targ_cls": targ_cls,
            "threshold": threshold,
        },
    }


def plot_training_curves(outputs_dir: str, save_path: str) -> None:
    seg_hist_path = Path(outputs_dir) / "seg_history.json"
    growth_hist_path = Path(outputs_dir) / "growth_history.json"

    seg_hist = json.loads(seg_hist_path.read_text()) if seg_hist_path.exists() else None
    growth_hist = json.loads(growth_hist_path.read_text()) if growth_hist_path.exists() else None

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle("Training & Validation Curves", fontsize=14, fontweight="bold")

    if seg_hist:
        epochs = range(1, len(seg_hist["train_loss"]) + 1)
        axes[0, 0].plot(epochs, seg_hist["train_loss"], label="Train Loss", linewidth=2)
        axes[0, 0].plot(epochs, seg_hist["val_loss"], label="Val Loss", linewidth=2)
        axes[0, 0].set_title("Segmentation Loss (Hybrid CNN-Transformer)")
        axes[0, 0].set_xlabel("Epoch")
        axes[0, 0].set_ylabel("Loss")
        axes[0, 0].legend()
        axes[0, 0].grid(alpha=0.3)

        axes[0, 1].plot(epochs, seg_hist["val_global_dice"], label="Val Global Dice", linewidth=2)
        axes[0, 1].plot(epochs, seg_hist["val_tumor_dice"], label="Val Tumor-Slice Dice", linewidth=2)
        axes[0, 1].plot(epochs, seg_hist["val_iou"], label="Val IoU", linewidth=2, linestyle="--")
        axes[0, 1].axhline(0.80, color="gray", linestyle=":", label="0.80 Target")
        axes[0, 1].set_title("Segmentation Validation Dice & IoU")
        axes[0, 1].set_xlabel("Epoch")
        axes[0, 1].set_ylabel("Score")
        axes[0, 1].set_ylim(0, 1.02)
        axes[0, 1].legend()
        axes[0, 1].grid(alpha=0.3)

    if growth_hist:
        epochs_g = range(1, len(growth_hist["train_loss"]) + 1)
        axes[1, 0].plot(epochs_g, growth_hist["train_loss"], label="Train Loss", linewidth=2)
        axes[1, 0].plot(epochs_g, growth_hist["val_loss"], label="Val Loss", linewidth=2)
        axes[1, 0].set_title("Longitudinal Growth Loss (ConvLSTM)")
        axes[1, 0].set_xlabel("Epoch")
        axes[1, 0].set_ylabel("Loss")
        axes[1, 0].legend()
        axes[1, 0].grid(alpha=0.3)

        axes[1, 1].plot(epochs_g, growth_hist["val_future_dice"], label="Val Future Mask Dice", linewidth=2)
        axes[1, 1].plot(epochs_g, growth_hist["val_progression_acc"], label="Val Progression Acc", linewidth=2)
        axes[1, 1].axhline(0.80, color="gray", linestyle=":", label="0.80 Target")
        axes[1, 1].set_title("Longitudinal Validation Dice & Progression Acc")
        axes[1, 1].set_xlabel("Epoch")
        axes[1, 1].set_ylabel("Score")
        axes[1, 1].set_ylim(0, 1.02)
        axes[1, 1].legend()
        axes[1, 1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_qualitative_predictions(
    seg_samples: Dict[str, Any],
    growth_samples: Dict[str, Any],
    save_path: str,
) -> None:
    fig, axes = plt.subplots(4, 4, figsize=(14, 14))
    fig.suptitle(
        "Held-Out Test Set: Segmentation (Rows 1-2) & Longitudinal Growth Prediction (Rows 3-4)",
        fontsize=13,
        fontweight="bold",
    )

    tumor_idx = seg_samples["tumor_indices"]
    pick_seg = tumor_idx[:2] if len(tumor_idx) >= 2 else [0, 1]
    if len(tumor_idx) >= 4:
        pick_seg = [tumor_idx[0], tumor_idx[len(tumor_idx) // 2]]
    th_s = seg_samples["threshold"]

    for row_i, idx in enumerate(pick_seg):
        img = seg_samples["images"][idx, 0].numpy()
        gt = seg_samples["targets"][idx, 0].numpy()
        pr = (seg_samples["probs"][idx, 0].numpy() >= th_s).astype(np.float32)

        inter = (gt * pr).sum()
        d = (2 * inter + 1e-6) / (gt.sum() + pr.sum() + 1e-6)

        axes[row_i, 0].imshow(img, cmap="gray")
        axes[row_i, 0].set_title("MRI Input (Ch0)")
        axes[row_i, 1].imshow(img, cmap="gray")
        axes[row_i, 1].imshow(gt, cmap="Greens", alpha=0.45 * (gt > 0))
        axes[row_i, 1].set_title("Ground Truth Mask")
        axes[row_i, 2].imshow(img, cmap="gray")
        axes[row_i, 2].imshow(pr, cmap="Reds", alpha=0.45 * (pr > 0))
        axes[row_i, 2].set_title(f"Predicted Mask (Dice={d:.3f})")

        overlay = np.stack([img, img, img], axis=-1)
        tp = (gt > 0.5) & (pr > 0.5)
        fp = (gt <= 0.5) & (pr > 0.5)
        fn = (gt > 0.5) & (pr <= 0.5)
        overlay[tp] = [0.2, 0.9, 0.2]
        overlay[fp] = [0.95, 0.2, 0.2]
        overlay[fn] = [0.2, 0.5, 1.0]
        axes[row_i, 3].imshow(np.clip(overlay, 0, 1))
        axes[row_i, 3].set_title("Agreement (G=TP, R=FP, B=FN)")

    th_g = growth_samples["threshold"]
    seq_imgs = growth_samples["seq_imgs"]
    n_seq_avail = seq_imgs.shape[0] if seq_imgs is not None else 0
    pick_g = list(range(min(2, n_seq_avail)))

    for offset, idx in enumerate(pick_g):
        row_i = 2 + offset
        t_last_img = seq_imgs[idx, -1, 0].numpy()
        t_last_mask = growth_samples["seq_masks"][idx, -1, 0].numpy()
        gt_next = growth_samples["target_masks"][idx, 0].numpy()
        pr_next = (growth_samples["pred_probs"][idx, 0].numpy() >= th_g).astype(np.float32)

        gt_cls = PROGRESSION_NAMES[int(growth_samples["targ_cls"][idx])]
        pr_cls = PROGRESSION_NAMES[int(growth_samples["pred_cls"][idx])]
        gt_rate = float(growth_samples["targ_growth"][idx].item()) * 100.0
        pr_rate = float(growth_samples["pred_growth"][idx].item()) * 100.0

        axes[row_i, 0].imshow(t_last_img, cmap="gray")
        axes[row_i, 0].imshow(t_last_mask, cmap="Blues", alpha=0.45 * (t_last_mask > 0))
        axes[row_i, 0].set_title("Last Observed (t_{T-1})")

        axes[row_i, 1].imshow(t_last_img, cmap="gray")
        axes[row_i, 1].imshow(gt_next, cmap="Greens", alpha=0.45 * (gt_next > 0))
        axes[row_i, 1].set_title(f"GT Future ({gt_cls}, {gt_rate:+.1f}%)")

        axes[row_i, 2].imshow(t_last_img, cmap="gray")
        axes[row_i, 2].imshow(pr_next, cmap="Oranges", alpha=0.45 * (pr_next > 0))
        axes[row_i, 2].set_title(f"Pred Future ({pr_cls}, {pr_rate:+.1f}%)")

        change_vis = np.stack([t_last_img, t_last_img, t_last_img], axis=-1)
        prev_b = t_last_mask > 0.5
        next_b = pr_next > 0.5
        change_vis[prev_b & next_b] = [0.2, 0.85, 0.2]
        change_vis[(~prev_b) & next_b] = [0.95, 0.2, 0.2]
        change_vis[prev_b & (~next_b)] = [0.2, 0.5, 1.0]
        axes[row_i, 3].imshow(np.clip(change_vis, 0, 1))
        axes[row_i, 3].set_title("Pred Trajectory (R=Grow, B=Shrink)")

    for ax in axes.ravel():
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_ablation_comparison(
    seg_metrics: Dict[str, Any],
    base_metrics: Dict[str, Any],
    save_path: str,
) -> None:
    labels = [
        "Overall Dice",
        "Tumor-Slice Dice",
        "Overall IoU",
        "Tumor-Slice IoU",
        "Boundary F1",
        "Pixel Accuracy",
    ]
    base_vals = [
        base_metrics["overall_slices"]["dice"],
        base_metrics["tumor_slices"]["dice"],
        base_metrics["overall_slices"]["iou"],
        base_metrics["tumor_slices"]["iou"],
        base_metrics["tumor_slices"]["boundary_f1"],
        base_metrics["overall_slices"]["pixel_accuracy"],
    ]
    hybrid_vals = [
        seg_metrics["overall_slices"]["dice"],
        seg_metrics["tumor_slices"]["dice"],
        seg_metrics["overall_slices"]["iou"],
        seg_metrics["tumor_slices"]["iou"],
        seg_metrics["tumor_slices"]["boundary_f1"],
        seg_metrics["overall_slices"]["pixel_accuracy"],
    ]

    x = np.arange(len(labels))
    width = 0.36

    fig, ax = plt.subplots(figsize=(11, 5.5))
    b1 = ax.bar(x - width / 2, base_vals, width, label=f"BaselineCNNUNet ({base_metrics['num_params']/1e6:.2f}M)", color="#64748b")
    b2 = ax.bar(x + width / 2, hybrid_vals, width, label=f"HybridCNNTransformerUNet ({seg_metrics['num_params']/1e6:.2f}M)", color="#0ea5e9")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.3f}", xy=(bar.get_x() + bar.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8.5)

    ax.set_ylabel("Held-Out Test Score")
    ax.set_title("Ablation Study: Pure-CNN U-Net vs. Hybrid CNN-Transformer U-Net (568 Test Slices)", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylim(0, 1.08)
    ax.axhline(0.80, color="#ef4444", linestyle=":", linewidth=1.2, label="0.80 Target")
    ax.legend(loc="lower right")
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_confusion_matrix_and_roc(
    growth_diag: Dict[str, Any],
    seg_roc_pr: Dict[str, Any],
    base_roc_pr: Optional[Dict[str, Any]],
    save_path: str,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("Held-Out Test Diagnostics: Confusion Matrix, Progression ROC, and Segmentation ROC/PR", fontweight="bold")

    # 1. 3x3 Confusion Matrix
    cm = np.array(growth_diag["confusion_matrix"])
    im = axes[0].imshow(cm, cmap="Blues")
    cls_names = ["Regressing", "Stable", "Progressing"]
    axes[0].set_xticks(range(3))
    axes[0].set_yticks(range(3))
    axes[0].set_xticklabels(cls_names, rotation=20, ha="right")
    axes[0].set_yticklabels(cls_names)
    axes[0].set_xlabel("Predicted Class")
    axes[0].set_ylabel("True Class")
    axes[0].set_title("Progression Confusion Matrix (n=208)")
    thresh = cm.max() / 2.0
    for i in range(3):
        for j in range(3):
            axes[0].text(j, i, str(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > thresh else "black", fontweight="bold", fontsize=12)
    plt.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04)

    # 2. Multi-class Progression ROC
    for cls_name, (fpr_c, tpr_c, auc_v) in growth_diag["roc_curves"].items():
        axes[1].plot(fpr_c, tpr_c, linewidth=2, label=f"{cls_name} (AUC={auc_v:.4f})")
    axes[1].plot([0, 1], [0, 1], "k--", alpha=0.4)
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate")
    axes[1].set_title(f"Progression ROC (Macro AUC={growth_diag['roc_auc']['macro']:.4f})")
    axes[1].legend(loc="lower right", fontsize=8.5)
    axes[1].grid(alpha=0.3)

    # 3. Segmentation Pixel ROC & PR
    axes[2].plot(seg_roc_pr["fpr"], seg_roc_pr["tpr"], linewidth=2, color="#0ea5e9", label=f"Hybrid ROC (AUC={seg_roc_pr['roc_auc']:.4f})")
    axes[2].plot(seg_roc_pr["recall"], seg_roc_pr["precision"], linewidth=2, color="#10b981", label=f"Hybrid PR (AUC={seg_roc_pr['pr_auc']:.4f})")
    if base_roc_pr is not None:
        axes[2].plot(base_roc_pr["fpr"], base_roc_pr["tpr"], linewidth=1.8, linestyle="--", color="#64748b", label=f"Baseline ROC (AUC={base_roc_pr['roc_auc']:.4f})")
        axes[2].plot(base_roc_pr["recall"], base_roc_pr["precision"], linewidth=1.8, linestyle="--", color="#f59e0b", label=f"Baseline PR (AUC={base_roc_pr['pr_auc']:.4f})")
    axes[2].set_xlabel("FPR (ROC) / Recall (PR)")
    axes[2].set_ylabel("TPR (ROC) / Precision (PR)")
    axes[2].set_title("Pixel-Level Segmentation ROC & PR")
    axes[2].legend(loc="lower left", fontsize=8)
    axes[2].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_patient_dice_distribution(
    hybrid_patient_dice: Dict[str, float],
    base_patient_dice: Optional[Dict[str, float]],
    save_path: str,
) -> None:
    pids = list(hybrid_patient_dice.keys())
    h_vals = [hybrid_patient_dice[p] for p in pids]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6), gridspec_kw={"width_ratios": [2.4, 1.0]})
    fig.suptitle("Held-Out Test Set: Per-Patient Dice Distribution (16 Patients)", fontweight="bold")

    y = np.arange(len(pids))
    if base_patient_dice is not None:
        b_vals = [base_patient_dice.get(p, 0.0) for p in pids]
        ax1.barh(y + 0.18, h_vals, height=0.35, label="HybridCNNTransformerUNet", color="#0ea5e9")
        ax1.barh(y - 0.18, b_vals, height=0.35, label="BaselineCNNUNet", color="#94a3b8")
    else:
        ax1.barh(y, h_vals, height=0.6, label="HybridCNNTransformerUNet", color="#0ea5e9")

    ax1.axvline(0.80, color="#ef4444", linestyle=":", linewidth=1.3, label="0.80 Target")
    ax1.axvline(float(np.mean(h_vals)), color="#0284c7", linestyle="--", linewidth=1.3, label=f"Hybrid Mean ({np.mean(h_vals):.3f})")
    ax1.set_yticks(y)
    ax1.set_yticklabels(pids, fontsize=8.5)
    ax1.set_xlim(0, 1.02)
    ax1.set_xlabel("Patient-Level Dice Coefficient")
    ax1.set_title("Per-Patient Held-Out Test Dice")
    ax1.legend(loc="lower left", fontsize=8.5)
    ax1.grid(axis="x", alpha=0.3)

    box_data = [h_vals] + ([b_vals] if base_patient_dice is not None else [])
    box_labels = ["Hybrid\nCNN-Trans"] + (["Baseline\nCNN U-Net"] if base_patient_dice is not None else [])
    bp = ax2.boxplot(box_data, tick_labels=box_labels, patch_artist=True)
    colors = ["#bae6fd", "#e2e8f0"]
    for patch, col in zip(bp["boxes"], colors):
        patch.set_facecolor(col)
    ax2.axhline(0.80, color="#ef4444", linestyle=":", linewidth=1.3)
    ax2.set_ylim(0, 1.02)
    ax2.set_ylabel("Dice Score")
    ax2.set_title("Distribution Summary")
    ax2.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_xai_gradcam_examples(
    seg_samples: Dict[str, Any],
    save_path: str,
) -> None:
    model = seg_samples["model"]
    explainer = SegmentationExplainer(model)
    tumor_idx = seg_samples["tumor_indices"]
    th_s = seg_samples["threshold"]

    # Pick 4 representative tumor slices spread across the test set with clear tumors
    candidates = [i for i in tumor_idx if seg_samples["targets"][i].sum().item() > 250]
    if len(candidates) < 4:
        candidates = tumor_idx
    step = max(1, len(candidates) // 4)
    picks = [candidates[min(k * step + step // 2, len(candidates) - 1)] for k in range(4)]

    fig, axes = plt.subplots(4, 5, figsize=(16, 13))
    fig.suptitle(
        "Explainable AI (Held-Out Test Set): Grad-CAM & Attention Gate Spatial Maps",
        fontsize=13,
        fontweight="bold",
    )

    col_titles = [
        "MRI Input (Ch0)",
        "Ground Truth Mask",
        "Predicted Mask",
        "Grad-CAM Overlay",
        "Attention Gate Overlay",
    ]
    for c_i, title in enumerate(col_titles):
        axes[0, c_i].set_title(title, fontsize=10.5, fontweight="bold")

    for r_i, idx in enumerate(picks):
        img_t = seg_samples["images"][idx]
        img = img_t[0].numpy()
        gt = seg_samples["targets"][idx, 0].numpy()
        pr = (seg_samples["probs"][idx, 0].numpy() >= th_s).astype(np.float32)
        d = (2.0 * (gt * pr).sum() + 1e-6) / (gt.sum() + pr.sum() + 1e-6)

        xai = explainer.explain(img_t)

        axes[r_i, 0].imshow(img, cmap="gray")
        axes[r_i, 1].imshow(img, cmap="gray")
        axes[r_i, 1].imshow(gt, cmap="Greens", alpha=0.45 * (gt > 0))
        axes[r_i, 2].imshow(img, cmap="gray")
        axes[r_i, 2].imshow(pr, cmap="Reds", alpha=0.45 * (pr > 0))
        axes[r_i, 2].set_xlabel(f"Dice = {d:.3f}", fontsize=9)
        axes[r_i, 3].imshow(xai["gradcam_overlay"])
        axes[r_i, 4].imshow(xai["attention_overlay"])

    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def run_evaluation(config_path: str = "configs/config.yaml") -> Dict[str, Any]:
    cfg = load_config(config_path)
    device = get_device(cfg.get("device", "mps"))
    paths_cfg = cfg["paths"]
    os.makedirs(paths_cfg["outputs_dir"], exist_ok=True)

    seg_res = evaluate_segmentation(cfg, device)
    base_res = evaluate_baseline(cfg, device)
    growth_res = evaluate_growth(cfg, device)

    h_patient_vals = list(seg_res["per_patient_dice"].values())
    diagnostics_payload = {
        "confusion_matrix": growth_res["diagnostics"]["confusion_matrix"],
        "roc_auc": growth_res["diagnostics"]["roc_auc"],
        "segmentation_roc_auc": seg_res["roc_pr"]["roc_auc"],
        "segmentation_pr_auc": seg_res["roc_pr"]["pr_auc"],
        "patient_dice_summary": {
            "num_patients": len(h_patient_vals),
            "mean": float(np.mean(h_patient_vals)) if h_patient_vals else 0.0,
            "std": float(np.std(h_patient_vals)) if h_patient_vals else 0.0,
            "median": float(np.median(h_patient_vals)) if h_patient_vals else 0.0,
            "min": float(np.min(h_patient_vals)) if h_patient_vals else 0.0,
            "max": float(np.max(h_patient_vals)) if h_patient_vals else 0.0,
            "per_patient": seg_res["per_patient_dice"],
        },
    }

    summary: Dict[str, Any] = {
        "segmentation": seg_res["metrics"],
        "longitudinal_growth": growth_res["metrics"],
        "diagnostics": diagnostics_payload,
    }

    if base_res is not None:
        summary["ablation_baseline_unet"] = base_res["metrics"]

    with open(paths_cfg["metrics_summary"], "w") as f:
        json.dump(summary, f, indent=2)

    plot_training_curves(paths_cfg["outputs_dir"], paths_cfg["training_curves"])
    plot_qualitative_predictions(
        seg_res["samples"],
        growth_res["samples"],
        paths_cfg["qualitative_predictions"],
    )
    if base_res is not None:
        plot_ablation_comparison(
            seg_res["metrics"],
            base_res["metrics"],
            paths_cfg.get("ablation_comparison", "outputs/ablation_comparison.png"),
        )
    plot_confusion_matrix_and_roc(
        growth_res["diagnostics"],
        seg_res["roc_pr"],
        base_res["roc_pr"] if base_res is not None else None,
        paths_cfg.get("confusion_matrix_and_roc", "outputs/confusion_matrix_and_roc.png"),
    )
    plot_patient_dice_distribution(
        seg_res["per_patient_dice"],
        base_res["per_patient_dice"] if base_res is not None else None,
        paths_cfg.get("patient_dice_distribution", "outputs/patient_dice_distribution.png"),
    )
    plot_xai_gradcam_examples(
        seg_res["samples"],
        paths_cfg.get("xai_gradcam_examples", "outputs/xai_gradcam_examples.png"),
    )

    print("\n=== HELD-OUT TEST EVALUATION SUMMARY ===")
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained brain tumor models on test split")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to config YAML")
    args = parser.parse_args()
    run_evaluation(args.config)


if __name__ == "__main__":
    main()
