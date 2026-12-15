"""End-to-end inference pipeline for brain tumor segmentation & longitudinal growth prediction."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
import torch
import yaml

from src.data.dataset import (
    GROWTH_LABELS,
    LongitudinalTumorDataset,
    load_or_create_splits,
)
from src.data.preprocessing import ImageInput, preprocess_mri_image
from src.models import (
    GrowthExplainer,
    HybridCNNTransformerUNet,
    SegmentationExplainer,
    SpatioTemporalGrowthNet,
    dice_coefficient,
    iou_score,
    pixel_accuracy,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"
DEFAULT_SPLITS_PATH = PROJECT_ROOT / "data" / "splits.json"
DEFAULT_SEG_CKPT = PROJECT_ROOT / "checkpoints" / "best_seg_model.pt"
DEFAULT_GROWTH_CKPT = PROJECT_ROOT / "checkpoints" / "best_growth_model.pt"


def resolve_device(preferred: Optional[str] = None) -> torch.device:
    """Select Apple MPS, CUDA, or CPU gracefully."""
    if preferred is not None:
        pref = preferred.lower().strip()
        if pref == "mps" and torch.backends.mps.is_available():
            return torch.device("mps")
        if pref == "cuda" and torch.cuda.is_available():
            return torch.device("cuda")
        if pref == "cpu":
            return torch.device("cpu")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _load_yaml_config(config_path: Union[str, Path]) -> Dict[str, Any]:
    path = Path(config_path)
    if path.exists():
        with open(path, "r") as f:
            return yaml.safe_load(f) or {}
    return {}


def _to_rgb_uint8(gray_u8: np.ndarray) -> np.ndarray:
    if gray_u8.ndim == 2:
        return cv2.cvtColor(gray_u8, cv2.COLOR_GRAY2RGB)
    if gray_u8.ndim == 3 and gray_u8.shape[2] == 3:
        return gray_u8.copy()
    raise ValueError(f"Expected 2D grayscale or 3-channel image, got shape {gray_u8.shape}")


def render_mask_overlay(
    base_gray_u8: np.ndarray,
    binary_mask: np.ndarray,
    prob_map: Optional[np.ndarray] = None,
    color_rgb: Tuple[int, int, int] = (255, 82, 82),
    alpha: float = 0.45,
) -> np.ndarray:
    """Overlay predicted tumor mask/probability onto a grayscale MRI slice (RGB uint8)."""
    rgb = _to_rgb_uint8(base_gray_u8).astype(np.float32)
    mask_bool = binary_mask > 0
    if prob_map is not None and np.any(mask_bool):
        weight = np.clip(prob_map, 0.25, 1.0) * alpha
        weight = np.where(mask_bool, weight, 0.0)[..., None]
    else:
        weight = np.where(mask_bool, alpha, 0.0)[..., None].astype(np.float32)

    tint = np.array(color_rgb, dtype=np.float32).reshape(1, 1, 3)
    blended = rgb * (1.0 - weight) + tint * weight
    return np.clip(blended, 0, 255).round().astype(np.uint8)


def render_contour_overlay(
    base_gray_u8: np.ndarray,
    binary_mask: np.ndarray,
    contour_color_rgb: Tuple[int, int, int] = (0, 230, 160),
    bbox_color_rgb: Tuple[int, int, int] = (255, 200, 50),
    draw_bbox: bool = True,
    thickness: int = 2,
) -> Tuple[np.ndarray, Optional[Tuple[int, int, int, int]]]:
    """Draw OpenCV tumor contours and optional bounding box onto grayscale MRI (RGB uint8)."""
    rgb = _to_rgb_uint8(base_gray_u8)
    mask_u8 = (binary_mask > 0).astype(np.uint8)
    if int(mask_u8.sum()) == 0:
        return rgb, None

    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        cv2.drawContours(rgb, contours, -1, contour_color_rgb, thickness)

    ys, xs = np.nonzero(mask_u8)
    x1, y1 = int(xs.min()), int(ys.min())
    x2, y2 = int(xs.max()) + 1, int(ys.max()) + 1
    bbox = (x1, y1, x2, y2)

    if draw_bbox:
        cv2.rectangle(rgb, (x1, y1), (max(x1, x2 - 1), max(y1, y2 - 1)), bbox_color_rgb, 1)

    return rgb, bbox


def render_agreement_overlay(
    base_gray_u8: np.ndarray,
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    alpha: float = 0.55,
) -> np.ndarray:
    """Render TP (green), FP (red), FN (blue) comparison against ground truth."""
    rgb = _to_rgb_uint8(base_gray_u8).astype(np.float32)
    pr = pred_mask > 0
    gt = gt_mask > 0

    tp = pr & gt
    fp = pr & (~gt)
    fn = (~pr) & gt

    overlay = rgb.copy()
    if np.any(tp):
        overlay[tp] = rgb[tp] * (1.0 - alpha) + np.array([40.0, 220.0, 90.0]) * alpha
    if np.any(fp):
        overlay[fp] = rgb[fp] * (1.0 - alpha) + np.array([240.0, 60.0, 60.0]) * alpha
    if np.any(fn):
        overlay[fn] = rgb[fn] * (1.0 - alpha) + np.array([60.0, 140.0, 255.0]) * alpha
    return np.clip(overlay, 0, 255).round().astype(np.uint8)


def render_growth_diff_overlay(
    base_gray_u8: np.ndarray,
    prev_mask: np.ndarray,
    next_mask: np.ndarray,
    alpha: float = 0.60,
) -> Tuple[np.ndarray, Dict[str, int]]:
    """Render longitudinal tumor change map: green=stable, red=new growth, blue=regression."""
    rgb = _to_rgb_uint8(base_gray_u8).astype(np.float32)
    prev_b = prev_mask > 0
    next_b = next_mask > 0

    stable = prev_b & next_b
    expansion = (~prev_b) & next_b
    regression = prev_b & (~next_b)

    overlay = rgb.copy()
    if np.any(stable):
        overlay[stable] = rgb[stable] * (1.0 - alpha) + np.array([45.0, 215.0, 100.0]) * alpha
    if np.any(expansion):
        overlay[expansion] = rgb[expansion] * (1.0 - alpha) + np.array([245.0, 65.0, 65.0]) * alpha
    if np.any(regression):
        overlay[regression] = rgb[regression] * (1.0 - alpha) + np.array([65.0, 150.0, 255.0]) * alpha

    counts = {
        "stable_px": int(np.sum(stable)),
        "expansion_px": int(np.sum(expansion)),
        "regression_px": int(np.sum(regression)),
    }
    return np.clip(overlay, 0, 255).round().astype(np.uint8), counts


class BrainTumorPipeline:
    """Unified inference pipeline for MRI segmentation and longitudinal tumor growth prediction."""

    def __init__(
        self,
        seg_checkpoint: Union[str, Path] = DEFAULT_SEG_CKPT,
        growth_checkpoint: Union[str, Path] = DEFAULT_GROWTH_CKPT,
        config_path: Union[str, Path] = DEFAULT_CONFIG_PATH,
        device: Optional[str] = None,
        pixel_spacing_mm: float = 0.85,
        load_growth: bool = True,
    ) -> None:
        self.config = _load_yaml_config(config_path)
        preferred_dev = device if device is not None else self.config.get("device")
        self.device = resolve_device(preferred_dev)
        self.pixel_spacing_mm = float(pixel_spacing_mm)
        self.px_to_mm2 = self.pixel_spacing_mm ** 2

        self.seg_checkpoint_path = Path(seg_checkpoint)
        self.growth_checkpoint_path = Path(growth_checkpoint)

        self.seg_model, self.seg_meta = self._load_seg_model(self.seg_checkpoint_path)
        self.seg_explainer = SegmentationExplainer(self.seg_model)
        self.img_size = int(
            self.seg_meta.get("img_size", self.config.get("data", {}).get("img_size", 256))
        )
        self.seg_threshold = float(
            self.seg_meta.get(
                "threshold",
                self.config.get("training_seg", {}).get("threshold", 0.5),
            )
        )

        self.growth_model: Optional[SpatioTemporalGrowthNet] = None
        self.growth_explainer: Optional[GrowthExplainer] = None
        self.growth_meta: Dict[str, Any] = {}
        self.growth_threshold = float(
            self.config.get("training_growth", {}).get("threshold", 0.5)
        )
        self.seq_len = int(self.config.get("data", {}).get("seq_len", 3))

        if load_growth and self.growth_checkpoint_path.exists():
            self.growth_model, self.growth_meta = self._load_growth_model(
                self.growth_checkpoint_path
            )
            self.growth_explainer = GrowthExplainer(self.growth_model)
            self.growth_threshold = float(
                self.growth_meta.get("threshold", self.growth_threshold)
            )
            self.seq_len = int(self.growth_meta.get("seq_len", self.seq_len))
        elif load_growth and not self.growth_checkpoint_path.exists():
            raise FileNotFoundError(
                f"Growth model checkpoint not found: {self.growth_checkpoint_path}"
            )

    def _load_seg_model(
        self, ckpt_path: Path
    ) -> Tuple[HybridCNNTransformerUNet, Dict[str, Any]]:
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Segmentation checkpoint not found: {ckpt_path}")

        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        m_cfg = ckpt.get("model_config", self.config.get("segmentation_model", {}))
        model = HybridCNNTransformerUNet(
            in_channels=int(m_cfg.get("in_channels", 3)),
            out_channels=int(m_cfg.get("out_channels", 1)),
            base_channels=int(m_cfg.get("base_channels", 32)),
            transformer_dim=int(m_cfg.get("transformer_dim", 256)),
            transformer_heads=int(m_cfg.get("transformer_heads", 8)),
            transformer_layers=int(m_cfg.get("transformer_layers", 4)),
            mlp_ratio=float(m_cfg.get("mlp_ratio", 4.0)),
            dropout=float(m_cfg.get("dropout", 0.1)),
        )
        model.load_state_dict(ckpt["model_state_dict"])
        model.to(self.device)
        model.eval()
        return model, ckpt

    def _load_growth_model(
        self, ckpt_path: Path
    ) -> Tuple[SpatioTemporalGrowthNet, Dict[str, Any]]:
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Growth checkpoint not found: {ckpt_path}")

        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        m_cfg = ckpt.get("model_config", self.config.get("growth_model", {}))
        model = SpatioTemporalGrowthNet(
            in_channels=int(m_cfg.get("in_channels", 4)),
            base_channels=int(m_cfg.get("base_channels", 32)),
            convlstm_hidden_dims=list(m_cfg.get("convlstm_hidden_dims", [128, 128])),
            num_classes=int(m_cfg.get("num_classes", 3)),
            dropout=float(m_cfg.get("dropout", 0.15)),
        )
        model.load_state_dict(ckpt["model_state_dict"])
        model.to(self.device)
        model.eval()
        return model, ckpt

    @torch.no_grad()
    def _predict_seg_from_tensor(
        self,
        image_3ch: np.ndarray,
        threshold: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        th = float(self.seg_threshold if threshold is None else threshold)
        tensor = torch.from_numpy(np.ascontiguousarray(image_3ch)).float().unsqueeze(0)
        logits = self.seg_model(tensor.to(self.device))
        prob_map = torch.sigmoid(logits)[0, 0].detach().cpu().numpy().astype(np.float32)
        binary_mask = (prob_map >= th).astype(np.uint8)
        return prob_map, binary_mask, th

    def segment_scan(
        self,
        image_or_path: Union[ImageInput, torch.Tensor],
        mask_or_path: Optional[ImageInput] = None,
        slice_idx: Optional[int] = None,
        crop_roi: bool = True,
        threshold: Optional[float] = None,
        pixel_spacing_mm: Optional[float] = None,
        include_xai: bool = True,
    ) -> Dict[str, Any]:
        """Run OpenCV preprocessing and Hybrid CNN-Transformer segmentation on one MRI scan."""
        px_mm2 = (
            float(pixel_spacing_mm) ** 2
            if pixel_spacing_mm is not None
            else self.px_to_mm2
        )

        # Support pre-built 3-channel [3, H, W] tensor/array in addition to raw image/path
        if isinstance(image_or_path, torch.Tensor) and image_or_path.ndim == 3 and image_or_path.shape[0] == 3:
            image_3ch = image_or_path.detach().cpu().numpy().astype(np.float32)
            raw_u8 = np.clip(image_3ch[0] * 255.0, 0, 255).round().astype(np.uint8)
            clahe_u8 = np.clip(image_3ch[1] * 255.0, 0, 255).round().astype(np.uint8)
            sharp_u8 = np.clip(image_3ch[2] * 255.0, 0, 255).round().astype(np.uint8)
            roi_u8 = raw_u8.copy()
            h, w = raw_u8.shape
            prep: Dict[str, Any] = {
                "image_3ch": image_3ch,
                "raw": raw_u8,
                "roi_crop": roi_u8,
                "clahe": clahe_u8,
                "sharpened": sharp_u8,
                "roi_bbox": (0, 0, w, h),
                "orig_shape": (h, w),
            }
            if mask_or_path is not None:
                if isinstance(mask_or_path, torch.Tensor):
                    m_np = mask_or_path.detach().cpu().numpy().astype(np.float32)
                    if m_np.ndim == 2:
                        m_np = m_np[None, :, :]
                    prep["mask"] = (m_np > 0.5).astype(np.float32)
                else:
                    m_arr = np.asarray(mask_or_path, dtype=np.float32)
                    if m_arr.ndim == 2:
                        m_arr = m_arr[None, :, :]
                    prep["mask"] = (m_arr > 0.5).astype(np.float32)
        else:
            prep = preprocess_mri_image(
                image_or_path,
                target_size=(self.img_size, self.img_size),
                mask_or_path=mask_or_path,
                slice_idx=slice_idx,
                crop_roi=crop_roi,
            )

        prob_map, binary_mask, th = self._predict_seg_from_tensor(
            prep["image_3ch"], threshold=threshold
        )

        base_vis = prep["clahe"]
        mask_overlay = render_mask_overlay(base_vis, binary_mask, prob_map=prob_map)
        contour_overlay, bbox = render_contour_overlay(base_vis, binary_mask)

        area_px = int(binary_mask.sum())
        area_mm2 = float(area_px * px_mm2)
        has_tumor = area_px > 0
        mean_conf = (
            float(prob_map[binary_mask > 0].mean()) if has_tumor else float(prob_map.max())
        )
        max_conf = float(prob_map.max())

        result: Dict[str, Any] = {
            "raw_image": prep["raw"],
            "roi_image": prep["roi_crop"],
            "clahe_image": prep["clahe"],
            "sharpened_image": prep["sharpened"],
            "image_3ch": prep["image_3ch"],
            "prob_map": prob_map,
            "binary_mask": binary_mask,
            "mask_overlay": mask_overlay,
            "contour_overlay": contour_overlay,
            "tumor_area_px": area_px,
            "tumor_area_mm2": area_mm2,
            "bounding_box": bbox,
            "has_tumor": has_tumor,
            "mean_confidence": mean_conf,
            "max_confidence": max_conf,
            "threshold": th,
            "roi_bbox": prep["roi_bbox"],
            "orig_shape": prep["orig_shape"],
        }

        if include_xai:
            img_t = torch.from_numpy(np.ascontiguousarray(prep["image_3ch"])).float()
            xai = self.seg_explainer.explain(img_t, base_image=base_vis)
            result["gradcam_map"] = xai["gradcam_map"]
            result["gradcam_overlay"] = xai["gradcam_overlay"]
            result["attention_map"] = xai["attention_map"]
            result["attention_overlay"] = xai["attention_overlay"]

        if "mask" in prep:
            gt_mask = (prep["mask"][0] > 0.5).astype(np.uint8)
            p_t = torch.from_numpy(prob_map[None, None, ...]).float()
            g_t = torch.from_numpy(gt_mask[None, None, ...].astype(np.float32)).float()
            result["gt_mask"] = gt_mask
            result["gt_area_px"] = int(gt_mask.sum())
            result["gt_dice"] = float(
                dice_coefficient(p_t, g_t, threshold=th, from_logits=False)
            )
            result["gt_iou"] = float(
                iou_score(p_t, g_t, threshold=th, from_logits=False)
            )
            result["gt_pixel_accuracy"] = float(
                pixel_accuracy(p_t, g_t, threshold=th, from_logits=False)
            )
            result["agreement_overlay"] = render_agreement_overlay(
                base_vis, binary_mask, gt_mask
            )

        return result

    def predict_longitudinal_growth(
        self,
        scan_list: Sequence[Union[ImageInput, torch.Tensor]],
        timepoint_labels: Optional[Sequence[str]] = None,
        crop_roi: bool = True,
        seg_threshold: Optional[float] = None,
        growth_threshold: Optional[float] = None,
        pixel_spacing_mm: Optional[float] = None,
        gt_future_mask: Optional[Union[np.ndarray, torch.Tensor]] = None,
        gt_growth_label: Optional[int] = None,
        gt_growth_rate: Optional[float] = None,
        include_xai: bool = True,
    ) -> Dict[str, Any]:
        """Segment each multi-timepoint scan and predict future tumor growth via ConvLSTM."""
        if self.growth_model is None:
            self.growth_model, self.growth_meta = self._load_growth_model(
                self.growth_checkpoint_path
            )
        if self.growth_explainer is None:
            self.growth_explainer = GrowthExplainer(self.growth_model)

        if len(scan_list) < 2:
            raise ValueError(
                f"predict_longitudinal_growth requires at least 2 timepoint scans, got {len(scan_list)}"
            )

        px_mm2 = (
            float(pixel_spacing_mm) ** 2
            if pixel_spacing_mm is not None
            else self.px_to_mm2
        )
        g_th = float(
            self.growth_threshold if growth_threshold is None else growth_threshold
        )

        if timepoint_labels is None:
            labels = [f"T{i}" for i in range(len(scan_list))]
        else:
            if len(timepoint_labels) != len(scan_list):
                raise ValueError("timepoint_labels length must match scan_list length")
            labels = list(timepoint_labels)

        timepoints: List[Dict[str, Any]] = []
        seq_frames: List[np.ndarray] = []

        for idx, scan in enumerate(scan_list):
            seg_res = self.segment_scan(
                scan,
                crop_roi=crop_roi,
                threshold=seg_threshold,
                pixel_spacing_mm=pixel_spacing_mm,
                include_xai=False,
            )
            # Concatenate [3, H, W] MRI features + [1, H, W] tumor probability map -> [4, H, W]
            frame_4ch = np.concatenate(
                [seg_res["image_3ch"], seg_res["prob_map"][None, :, :]], axis=0
            ).astype(np.float32)
            seq_frames.append(frame_4ch)

            timepoints.append(
                {
                    "label": labels[idx],
                    "raw_image": seg_res["raw_image"],
                    "clahe_image": seg_res["clahe_image"],
                    "prob_map": seg_res["prob_map"],
                    "binary_mask": seg_res["binary_mask"],
                    "mask_overlay": seg_res["mask_overlay"],
                    "contour_overlay": seg_res["contour_overlay"],
                    "area_px": seg_res["tumor_area_px"],
                    "area_mm2": seg_res["tumor_area_mm2"],
                    "bounding_box": seg_res["bounding_box"],
                    "mean_confidence": seg_res["mean_confidence"],
                }
            )

        seq_np = np.stack(seq_frames, axis=0)  # [T, 4, H, W]
        x_seq = torch.from_numpy(seq_np).unsqueeze(0).to(self.device)  # [1, T, 4, H, W]

        with torch.no_grad():
            out = self.growth_model(x_seq)
        pred_future_prob = (
            torch.sigmoid(out["pred_mask_logits"])[0, 0].detach().cpu().numpy().astype(np.float32)
        )
        pred_future_mask = (pred_future_prob >= g_th).astype(np.uint8)
        model_growth_rate = float(out["growth_rate"][0, 0].detach().cpu().item())

        prog_probs_t = torch.softmax(out["progression_logits"][0], dim=-1).detach().cpu()
        prog_probs = {
            GROWTH_LABELS[i]: float(prog_probs_t[i].item()) for i in range(3)
        }
        pred_cls = int(torch.argmax(prog_probs_t).item())
        progression_status = GROWTH_LABELS[pred_cls]

        last_tp = timepoints[-1]
        last_base_vis = last_tp["clahe_image"]
        last_mask = last_tp["binary_mask"]

        pred_future_overlay = render_mask_overlay(
            last_base_vis,
            pred_future_mask,
            prob_map=pred_future_prob,
            color_rgb=(255, 145, 50),
        )
        pred_future_contour, pred_future_bbox = render_contour_overlay(
            last_base_vis,
            pred_future_mask,
            contour_color_rgb=(255, 165, 40),
        )
        diff_overlay, zone_counts = render_growth_diff_overlay(
            last_base_vis, last_mask, pred_future_mask
        )

        pred_future_area_px = int(pred_future_mask.sum())
        pred_future_area_mm2 = float(pred_future_area_px * px_mm2)

        area_traj_px = [tp["area_px"] for tp in timepoints] + [pred_future_area_px]
        area_traj_mm2 = [tp["area_mm2"] for tp in timepoints] + [pred_future_area_mm2]

        last_area = max(last_tp["area_px"], 1)
        mask_area_growth_pct = float(
            (pred_future_area_px - last_tp["area_px"]) / last_area * 100.0
        )
        model_growth_pct = float(model_growth_rate * 100.0)

        next_label = f"T{len(scan_list)} (Pred)"

        result: Dict[str, Any] = {
            "timepoints": timepoints,
            "timepoint_labels": labels + [next_label],
            "next_label": next_label,
            "pred_future_prob_map": pred_future_prob,
            "pred_future_mask": pred_future_mask,
            "pred_future_overlay": pred_future_overlay,
            "pred_future_contour": pred_future_contour,
            "pred_future_bbox": pred_future_bbox,
            "diff_overlay": diff_overlay,
            "stable_px": zone_counts["stable_px"],
            "expansion_px": zone_counts["expansion_px"],
            "regression_px": zone_counts["regression_px"],
            "pred_future_area_px": pred_future_area_px,
            "pred_future_area_mm2": pred_future_area_mm2,
            "area_trajectory_px": area_traj_px,
            "area_trajectory_mm2": area_traj_mm2,
            "model_growth_rate": model_growth_rate,
            "growth_percentage": model_growth_pct,
            "mask_area_growth_pct": mask_area_growth_pct,
            "progression_class": pred_cls,
            "progression_status": progression_status,
            "progression_probabilities": prog_probs,
            "growth_threshold": g_th,
        }

        if include_xai:
            base_imgs = [tp["clahe_image"] for tp in timepoints]
            g_xai = self.growth_explainer.explain(x_seq, base_images=base_imgs)
            result["spatial_heatmaps"] = g_xai["spatial_heatmaps"]
            result["xai_overlays"] = g_xai["xai_overlays"]
            result["temporal_weights"] = g_xai["temporal_weights"]

        if gt_future_mask is not None:
            if isinstance(gt_future_mask, torch.Tensor):
                gt_np = gt_future_mask.detach().cpu().numpy()
            else:
                gt_np = np.asarray(gt_future_mask)
            if gt_np.ndim == 3:
                gt_np = gt_np[0]
            gt_bin = (gt_np > 0.5).astype(np.uint8)
            p_t = torch.from_numpy(pred_future_prob[None, None, ...]).float()
            g_t = torch.from_numpy(gt_bin[None, None, ...].astype(np.float32)).float()
            result["gt_future_mask"] = gt_bin
            result["gt_future_area_px"] = int(gt_bin.sum())
            result["gt_future_dice"] = float(
                dice_coefficient(p_t, g_t, threshold=g_th, from_logits=False)
            )
            result["gt_future_iou"] = float(
                iou_score(p_t, g_t, threshold=g_th, from_logits=False)
            )
            result["gt_agreement_overlay"] = render_agreement_overlay(
                last_base_vis, pred_future_mask, gt_bin
            )

        if gt_growth_label is not None:
            result["gt_progression_status"] = GROWTH_LABELS[int(gt_growth_label)]
        if gt_growth_rate is not None:
            result["gt_growth_percentage"] = float(gt_growth_rate) * 100.0

        return result


def list_test_patient_slices(
    splits_path: Union[str, Path] = DEFAULT_SPLITS_PATH,
    tumor_only: bool = True,
    split: str = "test",
) -> List[Dict[str, Any]]:
    """List held-out patient slices from ``data/splits.json`` for demo/verification."""
    splits_data = load_or_create_splits(splits_path=splits_path)
    records = list(splits_data["splits"][split])
    if tumor_only:
        records = [r for r in records if r.get("has_tumor", False)]

    out: List[Dict[str, Any]] = []
    for r in records:
        img_p = Path(r["image_path"])
        if not img_p.is_absolute():
            img_p = PROJECT_ROOT / img_p
        mask_p = Path(r["mask_path"])
        if not mask_p.is_absolute():
            mask_p = PROJECT_ROOT / mask_p
        out.append(
            {
                "patient_id": r["patient_id"],
                "study_id": r["study_id"],
                "slice_idx": int(r["slice_idx"]),
                "has_tumor": bool(r.get("has_tumor", False)),
                "tumor_area_px": int(r.get("tumor_area_px", 0)),
                "image_path": str(img_p),
                "mask_path": str(mask_p),
            }
        )
    return out


def load_test_patient_scan(
    patient_id: Optional[str] = None,
    slice_idx: Optional[int] = None,
    index: int = 0,
    splits_path: Union[str, Path] = DEFAULT_SPLITS_PATH,
    tumor_only: bool = True,
) -> Dict[str, Any]:
    """Load a single held-out test patient scan record from ``data/splits.json``."""
    records = list_test_patient_slices(splits_path=splits_path, tumor_only=tumor_only)
    if not records:
        records = list_test_patient_slices(splits_path=splits_path, tumor_only=False)
    if not records:
        raise RuntimeError("No test records found in splits.json")

    if patient_id is not None:
        filtered = [r for r in records if r["patient_id"] == patient_id]
        if slice_idx is not None:
            exact = [r for r in filtered if r["slice_idx"] == int(slice_idx)]
            if exact:
                return exact[0]
        if filtered:
            return filtered[min(index, len(filtered) - 1)]

    return records[index % len(records)]


def list_test_longitudinal_cases(
    split: str = "test",
    seq_len: int = 3,
    splits_path: Union[str, Path] = DEFAULT_SPLITS_PATH,
    limit: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """List available test longitudinal trajectory cases anchored on real test patients."""
    ds = LongitudinalTumorDataset(
        split=split, seq_len=seq_len, splits_path=splits_path
    )
    cases: List[Dict[str, Any]] = []
    n = len(ds) if limit is None else min(len(ds), limit)
    for idx in range(n):
        meta = ds.get_record_metadata(idx)
        expected_cls = GROWTH_LABELS[int(idx % 3)]
        cases.append(
            {
                "index": idx,
                "patient_id": meta["patient_id"],
                "study_id": meta["study_id"],
                "slice_idx": meta["slice_idx"],
                "expected_trajectory": expected_cls,
                "trajectory_mode": meta["trajectory_mode"],
            }
        )
    return cases


def load_test_longitudinal_sequence(
    idx: int = 0,
    split: str = "test",
    seq_len: int = 3,
    img_size: int = 256,
    splits_path: Union[str, Path] = DEFAULT_SPLITS_PATH,
) -> Dict[str, Any]:
    """Load a sample multi-timepoint patient sequence from the held-out test split."""
    ds = LongitudinalTumorDataset(
        split=split,
        seq_len=seq_len,
        img_size=img_size,
        splits_path=splits_path,
    )
    if len(ds) == 0:
        raise RuntimeError(f"LongitudinalTumorDataset(split='{split}') is empty")

    safe_idx = idx % len(ds)
    seq_images, seq_masks, target_image, target_mask, growth_label, growth_rate = ds[safe_idx]
    meta = ds.get_record_metadata(safe_idx)

    return {
        "index": safe_idx,
        "seq_images": seq_images,  # [T, 3, H, W]
        "seq_masks": seq_masks,    # [T, 1, H, W]
        "target_image": target_image,
        "target_mask": target_mask,
        "gt_growth_label": int(growth_label),
        "gt_progression_status": GROWTH_LABELS[int(growth_label)],
        "gt_growth_rate": float(growth_rate.item()),
        "metadata": meta,
        "scan_list": [seq_images[t] for t in range(seq_images.shape[0])],
    }
