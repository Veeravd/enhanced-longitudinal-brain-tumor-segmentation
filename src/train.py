"""Training pipeline for HybridCNNTransformerUNet and SpatioTemporalGrowthNet."""

import argparse
import copy
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from tqdm import tqdm
import yaml

from src.data.dataset import BrainTumorSegDataset, LongitudinalTumorDataset
from src.models import (
    BaselineCNNUNet,
    CombinedSegmentationLoss,
    HybridCNNTransformerUNet,
    SpatioTemporalGrowthLoss,
    SpatioTemporalGrowthNet,
    dice_coefficient,
    iou_score,
    pixel_accuracy,
    progression_accuracy,
    volume_mae,
)


def load_config(config_path: str = "configs/config.yaml") -> Dict[str, Any]:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(preferred: str = "mps") -> torch.device:
    if preferred == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")
    if preferred == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available() and preferred != "cpu":
        return torch.device("mps")
    return torch.device("cpu")


def _unpack_seg_batch(batch: Any) -> Tuple[torch.Tensor, torch.Tensor]:
    if isinstance(batch, (list, tuple)):
        return batch[0], batch[1]
    if isinstance(batch, dict):
        return batch["image"], batch["mask"]
    raise TypeError(f"Unsupported segmentation batch type: {type(batch)}")


def _unpack_longitudinal_batch(
    batch: Any,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if isinstance(batch, (list, tuple)):
        return batch[0], batch[1], batch[2], batch[3], batch[4], batch[5]
    if isinstance(batch, dict):
        return (
            batch["seq_images"],
            batch["seq_masks"],
            batch["target_image"],
            batch["target_mask"],
            batch["growth_label"],
            batch["growth_rate"],
        )
    raise TypeError(f"Unsupported longitudinal batch type: {type(batch)}")


def _build_seg_sampler(dataset: Any, tumor_weight: float) -> Optional[WeightedRandomSampler]:
    records = getattr(dataset, "records", None)
    if tumor_weight <= 1.0 or not records:
        return None
    weights: List[float] = []
    for rec in records:
        has_tumor = bool(rec.get("has_tumor", False)) if isinstance(rec, dict) else False
        weights.append(float(tumor_weight) if has_tumor else 1.0)
    if not weights or all(w == 1.0 for w in weights):
        return None
    return WeightedRandomSampler(weights=weights, num_samples=len(weights), replacement=True)


class CachedSegDataset(Dataset):
    """RAM-cached segmentation dataset with rich dihedral + affine + photometric augmentations."""

    def __init__(self, base_ds: BrainTumorSegDataset, augment: bool = False, seed: int = 42) -> None:
        self.records = base_ds.records
        self.augment = augment
        self._rng = np.random.default_rng(seed)

        imgs_u8: List[np.ndarray] = []
        masks_u8: List[np.ndarray] = []
        for idx in range(len(base_ds)):
            img_t, mask_t, _ = base_ds[idx]
            imgs_u8.append((img_t.numpy() * 255.0).round().astype(np.uint8))
            masks_u8.append((mask_t.numpy() > 0.5).astype(np.uint8))

        self.images = np.stack(imgs_u8, axis=0)  # [N, 3, H, W] uint8
        self.masks = np.stack(masks_u8, axis=0)  # [N, 1, H, W] uint8

    def __len__(self) -> int:
        return len(self.records)

    def _augment(self, img_f32: np.ndarray, mask_f32: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        rng = self._rng
        # Dihedral symmetry (90-deg rotations + flips)
        k = int(rng.integers(0, 4))
        if k > 0:
            img_f32 = np.rot90(img_f32, k=k, axes=(1, 2)).copy()
            mask_f32 = np.rot90(mask_f32, k=k, axes=(1, 2)).copy()
        if rng.random() < 0.5:
            img_f32 = img_f32[:, :, ::-1].copy()
            mask_f32 = mask_f32[:, :, ::-1].copy()
        if rng.random() < 0.3:
            img_f32 = img_f32[:, ::-1, :].copy()
            mask_f32 = mask_f32[:, ::-1, :].copy()

        # Random affine (rotation, scale, translation)
        if rng.random() < 0.75:
            _, h, w = img_f32.shape
            angle = float(rng.uniform(-20.0, 20.0))
            scale = float(rng.uniform(0.86, 1.14))
            tx = float(rng.uniform(-0.06 * w, 0.06 * w))
            ty = float(rng.uniform(-0.06 * h, 0.06 * h))
            mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
            mat[0, 2] += tx
            mat[1, 2] += ty
            img_f32 = np.stack(
                [cv2.warpAffine(img_f32[c], mat, (w, h), flags=cv2.INTER_LINEAR, borderValue=0.0) for c in range(img_f32.shape[0])],
                axis=0,
            ).astype(np.float32)
            m2d = cv2.warpAffine(mask_f32[0], mat, (w, h), flags=cv2.INTER_NEAREST, borderValue=0.0)
            mask_f32 = (m2d > 0.5).astype(np.float32)[None, :, :]

        # Photometric gamma + contrast + noise on brain foreground (forces contrast/edge learning over raw brightness)
        fg = img_f32 > 0.02
        if rng.random() < 0.65:
            gamma = float(rng.uniform(0.75, 1.35))
            img_f32 = np.where(fg, np.power(np.clip(img_f32, 1e-4, 1.0), gamma), 0.0).astype(np.float32)
        if rng.random() < 0.5:
            gain = float(rng.uniform(0.85, 1.15))
            bias = float(rng.uniform(-0.04, 0.04))
            img_f32 = np.where(fg, np.clip(img_f32 * gain + bias, 0.0, 1.0), 0.0).astype(np.float32)
        if rng.random() < 0.4:
            noise = rng.normal(0.0, 0.015, size=img_f32.shape).astype(np.float32)
            img_f32 = np.where(fg, np.clip(img_f32 + noise, 0.0, 1.0), 0.0).astype(np.float32)

        return np.clip(img_f32, 0.0, 1.0).astype(np.float32), mask_f32.astype(np.float32)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img_f32 = self.images[idx].astype(np.float32) / 255.0
        mask_f32 = self.masks[idx].astype(np.float32)
        if self.augment:
            img_f32, mask_f32 = self._augment(img_f32, mask_f32)
        return (
            torch.from_numpy(np.ascontiguousarray(img_f32)).float(),
            torch.from_numpy(np.ascontiguousarray(mask_f32)).float(),
        )


def _update_ema(ema_model: nn.Module, model: nn.Module, decay: float = 0.99) -> None:
    with torch.no_grad():
        for ema_p, p in zip(ema_model.parameters(), model.parameters()):
            ema_p.mul_(decay).add_(p.data, alpha=1.0 - decay)
        for ema_b, b in zip(ema_model.buffers(), model.buffers()):
            ema_b.copy_(b)


@torch.no_grad()
def _evaluate_seg_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    threshold: float = 0.5,
) -> Dict[str, float]:
    model.eval()
    total_loss = 0.0
    n_batches = 0

    all_preds: List[torch.Tensor] = []
    all_targets: List[torch.Tensor] = []
    tumor_slice_dices: List[float] = []
    all_slice_dices: List[float] = []

    for batch in loader:
        images, masks = _unpack_seg_batch(batch)
        images = images.to(device, non_blocking=False)
        masks = masks.to(device, non_blocking=False)

        logits = model(images)
        loss = criterion(logits, masks)
        total_loss += float(loss.item())
        n_batches += 1

        probs = torch.sigmoid(logits).cpu()
        targs = masks.cpu()
        all_preds.append(probs)
        all_targets.append(targs)

        pred_bin = (probs >= threshold).float()
        targ_bin = (targs >= 0.5).float()
        for p_i, t_i in zip(pred_bin, targ_bin):
            t_sum = float(t_i.sum().item())
            p_sum = float(p_i.sum().item())
            if t_sum == 0 and p_sum == 0:
                d = 1.0
            else:
                inter = float((p_i * t_i).sum().item())
                d = (2.0 * inter + 1e-6) / (p_sum + t_sum + 1e-6)
            all_slice_dices.append(d)
            if t_sum > 0:
                tumor_slice_dices.append(d)

    preds_cat = torch.cat(all_preds, dim=0)
    targs_cat = torch.cat(all_targets, dim=0)

    global_dice = dice_coefficient(preds_cat, targs_cat, threshold=threshold, from_logits=False)
    global_iou = iou_score(preds_cat, targs_cat, threshold=threshold, from_logits=False)
    pix_acc = pixel_accuracy(preds_cat, targs_cat, threshold=threshold, from_logits=False)
    mean_all_dice = float(np.mean(all_slice_dices)) if all_slice_dices else 0.0
    mean_tumor_dice = float(np.mean(tumor_slice_dices)) if tumor_slice_dices else global_dice

    return {
        "loss": total_loss / max(n_batches, 1),
        "global_dice": global_dice,
        "mean_all_dice": mean_all_dice,
        "mean_tumor_dice": mean_tumor_dice,
        "iou": global_iou,
        "pixel_accuracy": pix_acc,
        "_preds": preds_cat,
        "_targets": targs_cat,
    }


def _find_best_val_threshold(probs: torch.Tensor, targets: torch.Tensor) -> Tuple[float, float]:
    best_thresh = 0.5
    best_dice = -1.0
    for th in [0.35, 0.40, 0.45, 0.50, 0.55, 0.60]:
        d = dice_coefficient(probs, targets, threshold=th, from_logits=False)
        if d > best_dice:
            best_dice = d
            best_thresh = th
    return best_thresh, best_dice


def _train_seg_architecture(
    cfg: Dict[str, Any],
    model: nn.Module,
    model_cfg: Dict[str, Any],
    checkpoint_path: str,
    history_filename: str,
    label: str,
    epochs_override: Optional[int] = None,
    batch_size_override: Optional[int] = None,
) -> Dict[str, Any]:
    device = get_device(cfg.get("device", "mps"))
    data_cfg = cfg["data"]
    tr_cfg = cfg["training_seg"]
    paths_cfg = cfg["paths"]

    os.makedirs(paths_cfg["checkpoints_dir"], exist_ok=True)
    os.makedirs(paths_cfg["outputs_dir"], exist_ok=True)

    img_size = int(data_cfg["img_size"])
    num_workers = int(data_cfg.get("num_workers", 0))
    batch_size = int(batch_size_override or tr_cfg["batch_size"])
    epochs = int(epochs_override or tr_cfg["epochs"])

    print(f"[{label}] Caching preprocessed train & val slices into RAM...")
    raw_train_ds = BrainTumorSegDataset(split="train", img_size=img_size, augment=False)
    raw_val_ds = BrainTumorSegDataset(split="val", img_size=img_size, augment=False)
    train_ds = CachedSegDataset(raw_train_ds, augment=True, seed=int(cfg.get("seed", 42)))
    val_ds = CachedSegDataset(raw_val_ds, augment=False, seed=int(cfg.get("seed", 42)))

    sampler = _build_seg_sampler(train_ds, float(tr_cfg.get("tumor_sample_weight", 1.0)))
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=num_workers,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    model = model.to(device)
    ema_model = copy.deepcopy(model).to(device)
    ema_model.eval()

    lw = tr_cfg["loss_weights"]
    criterion = CombinedSegmentationLoss(
        dice_weight=float(lw["dice"]),
        iou_weight=float(lw["iou"]),
        bce_weight=float(lw["bce"]),
        focal_weight=float(lw["focal"]),
        boundary_weight=float(lw["boundary"]),
    )

    base_lr = float(tr_cfg["lr"])
    min_lr = float(tr_cfg["min_lr"])
    warmup_epochs = min(int(tr_cfg.get("warmup_epochs", 2)), max(epochs - 1, 0))

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=base_lr,
        weight_decay=float(tr_cfg["weight_decay"]),
    )

    def _lr_lambda(ep_idx: int) -> float:
        if warmup_epochs > 0 and ep_idx < warmup_epochs:
            return float(ep_idx + 1) / float(warmup_epochs)
        progress = (ep_idx - warmup_epochs) / max(epochs - warmup_epochs, 1)
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))
        return (min_lr / base_lr) + (1.0 - min_lr / base_lr) * cosine

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

    best_score = -1.0
    best_epoch = 0
    best_threshold = float(tr_cfg.get("threshold", 0.5))
    patience = int(tr_cfg.get("early_stopping_patience", 10))
    no_improve = 0

    history: Dict[str, List[float]] = {
        "train_loss": [],
        "val_loss": [],
        "val_global_dice": [],
        "val_tumor_dice": [],
        "val_iou": [],
        "val_pixel_acc": [],
        "lr": [],
    }

    print(
        f"[{label}] Training {model.__class__.__name__} on {device} | "
        f"train={len(train_ds)}, val={len(val_ds)}, epochs={epochs}, bs={batch_size}"
    )

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        running_loss = 0.0
        n_batches = 0

        for batch in tqdm(train_loader, desc=f"{label} Epoch {epoch}/{epochs}", leave=False):
            images, masks = _unpack_seg_batch(batch)
            images = images.to(device)
            masks = masks.to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, masks)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            _update_ema(ema_model, model, decay=0.99)

            running_loss += float(loss.item())
            n_batches += 1

        scheduler.step()
        train_loss = running_loss / max(n_batches, 1)
        val_raw = _evaluate_seg_loader(model, val_loader, criterion, device, threshold=0.5)
        val_ema = _evaluate_seg_loader(ema_model, val_loader, criterion, device, threshold=0.5)

        raw_score = 0.5 * val_raw["global_dice"] + 0.5 * val_raw["mean_tumor_dice"]
        ema_score = 0.5 * val_ema["global_dice"] + 0.5 * val_ema["mean_tumor_dice"]
        if ema_score >= raw_score:
            val_stats = val_ema
            val_score = ema_score
            eval_model = ema_model
            tag = "EMA"
        else:
            val_stats = val_raw
            val_score = raw_score
            eval_model = model
            tag = "RAW"

        cur_lr = float(optimizer.param_groups[0]["lr"])

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_stats["loss"])
        history["val_global_dice"].append(val_stats["global_dice"])
        history["val_tumor_dice"].append(val_stats["mean_tumor_dice"])
        history["val_iou"].append(val_stats["iou"])
        history["val_pixel_acc"].append(val_stats["pixel_accuracy"])
        history["lr"].append(cur_lr)

        elapsed = time.time() - t0
        print(
            f"[{label}] Epoch {epoch:02d}/{epochs:02d} ({elapsed:.1f}s, {tag}) | "
            f"train_loss={train_loss:.4f} | val_loss={val_stats['loss']:.4f} | "
            f"val_global_dice={val_stats['global_dice']:.4f} | "
            f"val_tumor_dice={val_stats['mean_tumor_dice']:.4f} | "
            f"val_iou={val_stats['iou']:.4f} | val_acc={val_stats['pixel_accuracy']:.4f}"
        )

        if val_score > best_score:
            best_score = val_score
            best_epoch = epoch
            no_improve = 0
            best_threshold, calibrated_dice = _find_best_val_threshold(
                val_stats["_preds"], val_stats["_targets"]
            )
            ckpt = {
                "model_state_dict": eval_model.state_dict(),
                "model_config": model_cfg,
                "img_size": img_size,
                "epoch": epoch,
                "val_global_dice": val_stats["global_dice"],
                "val_tumor_dice": val_stats["mean_tumor_dice"],
                "val_iou": val_stats["iou"],
                "val_pixel_accuracy": val_stats["pixel_accuracy"],
                "threshold": best_threshold,
                "calibrated_val_dice": calibrated_dice,
            }
            torch.save(ckpt, checkpoint_path)
            print(
                f"  -> Saved best {label.lower()} checkpoint (epoch={epoch}, {tag}, "
                f"global_dice={val_stats['global_dice']:.4f}, best_th={best_threshold:.2f})"
            )
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"[{label}] Early stopping triggered at epoch {epoch} (best epoch {best_epoch}).")
                break

    history_path = Path(paths_cfg["outputs_dir"]) / history_filename
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)

    return {
        "best_epoch": best_epoch,
        "best_score": best_score,
        "best_threshold": best_threshold,
        "checkpoint": checkpoint_path,
        "history": history,
    }


def train_segmentation(
    cfg: Dict[str, Any],
    epochs_override: Optional[int] = None,
    batch_size_override: Optional[int] = None,
) -> Dict[str, Any]:
    seg_cfg = cfg["segmentation_model"]
    model = HybridCNNTransformerUNet(
        in_channels=int(seg_cfg["in_channels"]),
        out_channels=int(seg_cfg["out_channels"]),
        base_channels=int(seg_cfg["base_channels"]),
        transformer_dim=int(seg_cfg["transformer_dim"]),
        transformer_heads=int(seg_cfg["transformer_heads"]),
        transformer_layers=int(seg_cfg["transformer_layers"]),
        mlp_ratio=float(seg_cfg.get("mlp_ratio", 4.0)),
        dropout=float(seg_cfg.get("dropout", 0.1)),
    )
    return _train_seg_architecture(
        cfg=cfg,
        model=model,
        model_cfg=seg_cfg,
        checkpoint_path=cfg["paths"]["seg_checkpoint"],
        history_filename="seg_history.json",
        label="Seg",
        epochs_override=epochs_override,
        batch_size_override=batch_size_override,
    )


def train_baseline(
    cfg: Dict[str, Any],
    epochs_override: Optional[int] = None,
    batch_size_override: Optional[int] = None,
) -> Dict[str, Any]:
    b_cfg = cfg.get(
        "baseline_model",
        {
            "name": "BaselineCNNUNet",
            "in_channels": 3,
            "out_channels": 1,
            "base_channels": 24,
            "dropout": 0.20,
        },
    )
    model = BaselineCNNUNet(
        in_channels=int(b_cfg["in_channels"]),
        out_channels=int(b_cfg["out_channels"]),
        base_channels=int(b_cfg["base_channels"]),
        dropout=float(b_cfg.get("dropout", 0.2)),
    )
    ckpt_path = cfg["paths"].get("baseline_checkpoint", "checkpoints/baseline_unet.pt")
    return _train_seg_architecture(
        cfg=cfg,
        model=model,
        model_cfg=b_cfg,
        checkpoint_path=ckpt_path,
        history_filename="baseline_history.json",
        label="Baseline",
        epochs_override=epochs_override,
        batch_size_override=batch_size_override,
    )


@torch.no_grad()
def _evaluate_growth_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: SpatioTemporalGrowthLoss,
    device: torch.device,
    threshold: float = 0.5,
) -> Dict[str, float]:
    model.eval()
    total_loss = 0.0
    n_batches = 0

    all_mask_probs: List[torch.Tensor] = []
    all_mask_targs: List[torch.Tensor] = []
    all_pred_growth: List[torch.Tensor] = []
    all_targ_growth: List[torch.Tensor] = []
    all_pred_prog: List[torch.Tensor] = []
    all_targ_prog: List[torch.Tensor] = []

    for batch in loader:
        seq_imgs, seq_masks, _, target_mask, growth_label, growth_rate = _unpack_longitudinal_batch(batch)
        x_seq = torch.cat([seq_imgs, seq_masks], dim=2).to(device)
        target_mask = target_mask.to(device)
        growth_label = growth_label.to(device)
        growth_rate = growth_rate.to(device)

        out = model(x_seq)
        loss, _ = criterion(out, target_mask, growth_rate, growth_label)
        total_loss += float(loss.item())
        n_batches += 1

        all_mask_probs.append(torch.sigmoid(out["pred_mask_logits"]).cpu())
        all_mask_targs.append(target_mask.cpu())
        all_pred_growth.append(out["growth_rate"].cpu())
        all_targ_growth.append(growth_rate.cpu())
        all_pred_prog.append(out["progression_logits"].cpu())
        all_targ_prog.append(growth_label.cpu())

    probs_cat = torch.cat(all_mask_probs, dim=0)
    targs_cat = torch.cat(all_mask_targs, dim=0)
    pg_cat = torch.cat(all_pred_growth, dim=0)
    tg_cat = torch.cat(all_targ_growth, dim=0)
    pp_cat = torch.cat(all_pred_prog, dim=0)
    tp_cat = torch.cat(all_targ_prog, dim=0)

    return {
        "loss": total_loss / max(n_batches, 1),
        "future_dice": dice_coefficient(probs_cat, targs_cat, threshold=threshold, from_logits=False),
        "future_iou": iou_score(probs_cat, targs_cat, threshold=threshold, from_logits=False),
        "future_pixel_acc": pixel_accuracy(probs_cat, targs_cat, threshold=threshold, from_logits=False),
        "volume_mae": volume_mae(pg_cat, tg_cat),
        "progression_acc": progression_accuracy(pp_cat, tp_cat),
    }


def train_growth(
    cfg: Dict[str, Any],
    epochs_override: Optional[int] = None,
    batch_size_override: Optional[int] = None,
) -> Dict[str, Any]:
    device = get_device(cfg.get("device", "mps"))
    data_cfg = cfg["data"]
    g_cfg = cfg["growth_model"]
    tr_cfg = cfg["training_growth"]
    paths_cfg = cfg["paths"]

    os.makedirs(paths_cfg["checkpoints_dir"], exist_ok=True)
    os.makedirs(paths_cfg["outputs_dir"], exist_ok=True)

    img_size = int(data_cfg["img_size"])
    seq_len = int(data_cfg["seq_len"])
    num_workers = int(data_cfg.get("num_workers", 0))
    batch_size = int(batch_size_override or tr_cfg["batch_size"])
    epochs = int(epochs_override or tr_cfg["epochs"])

    train_ds = LongitudinalTumorDataset(split="train", seq_len=seq_len, img_size=img_size)
    val_ds = LongitudinalTumorDataset(split="val", seq_len=seq_len, img_size=img_size)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    model = SpatioTemporalGrowthNet(
        in_channels=int(g_cfg["in_channels"]),
        base_channels=int(g_cfg["base_channels"]),
        convlstm_hidden_dims=list(g_cfg["convlstm_hidden_dims"]),
        num_classes=int(g_cfg["num_classes"]),
        dropout=float(g_cfg.get("dropout", 0.15)),
    ).to(device)

    lw = tr_cfg["loss_weights"]
    criterion = SpatioTemporalGrowthLoss(
        mask_weight=float(lw["mask"]),
        growth_weight=float(lw["growth_rate"]),
        progression_weight=float(lw["progression"]),
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(tr_cfg["lr"]),
        weight_decay=float(tr_cfg["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(epochs, 1),
        eta_min=float(tr_cfg["min_lr"]),
    )

    best_score = -1.0
    best_epoch = 0
    patience = int(tr_cfg.get("early_stopping_patience", 10))
    no_improve = 0
    threshold = float(tr_cfg.get("threshold", 0.5))

    history: Dict[str, List[float]] = {
        "train_loss": [],
        "val_loss": [],
        "val_future_dice": [],
        "val_future_iou": [],
        "val_progression_acc": [],
        "val_volume_mae": [],
        "lr": [],
    }

    print(
        f"[Growth] Training SpatioTemporalGrowthNet on {device} | "
        f"train={len(train_ds)}, val={len(val_ds)}, epochs={epochs}, bs={batch_size}"
    )

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        running_loss = 0.0
        n_batches = 0

        for batch in tqdm(train_loader, desc=f"Growth Epoch {epoch}/{epochs}", leave=False):
            seq_imgs, seq_masks, _, target_mask, growth_label, growth_rate = _unpack_longitudinal_batch(batch)

            # Mild probability jitter on seq_masks during training for robustness to predicted masks
            noisy_masks = seq_masks.clone()
            if torch.rand(1).item() < 0.3:
                noise = torch.randn_like(noisy_masks) * 0.03
                noisy_masks = torch.clamp(noisy_masks + noise, 0.0, 1.0)

            x_seq = torch.cat([seq_imgs, noisy_masks], dim=2).to(device)
            target_mask = target_mask.to(device)
            growth_label = growth_label.to(device)
            growth_rate = growth_rate.to(device)

            optimizer.zero_grad(set_to_none=True)
            out = model(x_seq)
            loss, _ = criterion(out, target_mask, growth_rate, growth_label)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            running_loss += float(loss.item())
            n_batches += 1

        scheduler.step()
        train_loss = running_loss / max(n_batches, 1)
        val_stats = _evaluate_growth_loader(model, val_loader, criterion, device, threshold=threshold)
        cur_lr = float(optimizer.param_groups[0]["lr"])

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_stats["loss"])
        history["val_future_dice"].append(val_stats["future_dice"])
        history["val_future_iou"].append(val_stats["future_iou"])
        history["val_progression_acc"].append(val_stats["progression_acc"])
        history["val_volume_mae"].append(val_stats["volume_mae"])
        history["lr"].append(cur_lr)

        val_score = 0.6 * val_stats["future_dice"] + 0.4 * val_stats["progression_acc"]
        elapsed = time.time() - t0
        print(
            f"[Growth] Epoch {epoch:02d}/{epochs:02d} ({elapsed:.1f}s) | "
            f"train_loss={train_loss:.4f} | val_loss={val_stats['loss']:.4f} | "
            f"val_dice={val_stats['future_dice']:.4f} | val_prog_acc={val_stats['progression_acc']:.4f} | "
            f"val_mae={val_stats['volume_mae']:.4f}"
        )

        if val_score > best_score:
            best_score = val_score
            best_epoch = epoch
            no_improve = 0
            ckpt = {
                "model_state_dict": model.state_dict(),
                "model_config": g_cfg,
                "img_size": img_size,
                "seq_len": seq_len,
                "epoch": epoch,
                "val_future_dice": val_stats["future_dice"],
                "val_future_iou": val_stats["future_iou"],
                "val_progression_acc": val_stats["progression_acc"],
                "val_volume_mae": val_stats["volume_mae"],
                "threshold": threshold,
            }
            torch.save(ckpt, paths_cfg["growth_checkpoint"])
            print(
                f"  -> Saved best growth checkpoint (epoch={epoch}, "
                f"dice={val_stats['future_dice']:.4f}, prog_acc={val_stats['progression_acc']:.4f})"
            )
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"[Growth] Early stopping triggered at epoch {epoch} (best epoch {best_epoch}).")
                break

    history_path = Path(paths_cfg["outputs_dir"]) / "growth_history.json"
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)

    return {
        "best_epoch": best_epoch,
        "best_score": best_score,
        "checkpoint": paths_cfg["growth_checkpoint"],
        "history": history,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Brain Tumor Segmentation & Longitudinal Growth Models")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to config YAML")
    parser.add_argument(
        "--stage",
        type=str,
        default="all",
        choices=["seg", "baseline", "growth", "all"],
        help="Training stage",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Override epochs for quick runs")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(int(cfg.get("seed", 42)))

    if args.stage in ("seg", "all"):
        train_segmentation(cfg, epochs_override=args.epochs, batch_size_override=args.batch_size)
    if args.stage == "baseline":
        train_baseline(cfg, epochs_override=args.epochs, batch_size_override=args.batch_size)
    if args.stage in ("growth", "all"):
        train_growth(cfg, epochs_override=args.epochs, batch_size_override=args.batch_size)


if __name__ == "__main__":
    main()
