"""Explainable AI (Grad-CAM, Attention Gate, and ConvLSTM Temporal Saliency) utilities."""

from typing import Any, Dict, List, Optional, Sequence, Union
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _normalize_map(arr: np.ndarray) -> np.ndarray:
    arr = np.nan_to_num(arr.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    lo = float(arr.min())
    hi = float(arr.max())
    if hi - lo < 1e-8:
        return np.zeros_like(arr, dtype=np.float32)
    return np.clip((arr - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


def _to_rgb_uint8(base_image: np.ndarray) -> np.ndarray:
    img = np.asarray(base_image)
    if img.ndim == 2:
        if img.dtype != np.uint8:
            img = np.clip(img * (255.0 if img.max() <= 1.0 else 1.0), 0, 255).astype(np.uint8)
        return np.stack([img, img, img], axis=-1)
    if img.ndim == 3 and img.shape[0] in (1, 3) and img.shape[2] not in (1, 3):
        # [C, H, W] -> [H, W, C]
        img = np.transpose(img, (1, 2, 0))
    if img.dtype != np.uint8:
        img = np.clip(img * (255.0 if img.max() <= 1.0 else 1.0), 0, 255).astype(np.uint8)
    if img.shape[2] == 1:
        return np.repeat(img, 3, axis=2)
    return img[:, :, :3].copy()


def heatmap_to_rgb_overlay(
    base_image: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.45,
    colormap: int = cv2.COLORMAP_JET,
) -> np.ndarray:
    """Blend a normalized [0, 1] 2D heatmap onto a base image and return RGB uint8 (H, W, 3)."""
    base_rgb = _to_rgb_uint8(base_image)
    h, w = base_rgb.shape[:2]
    hm = _normalize_map(heatmap)
    if hm.shape != (h, w):
        hm = cv2.resize(hm, (w, h), interpolation=cv2.INTER_LINEAR)
    hm_u8 = np.clip(hm * 255.0, 0, 255).astype(np.uint8)
    cmap_bgr = cv2.applyColorMap(hm_u8, colormap)
    cmap_rgb = cv2.cvtColor(cmap_bgr, cv2.COLOR_BGR2RGB)
    blended = (1.0 - alpha) * base_rgb.astype(np.float32) + alpha * cmap_rgb.astype(np.float32)
    return np.clip(blended, 0, 255).round().astype(np.uint8)


class SegmentationExplainer:
    """
    Hook-based Grad-CAM + Spatial Attention Gate extractor for HybridCNNTransformerUNet.
    """

    def __init__(self, model: nn.Module) -> None:
        self.model = model

    def explain(
        self,
        image_3ch: torch.Tensor,
        base_image: Optional[np.ndarray] = None,
        alpha: float = 0.45,
    ) -> Dict[str, Any]:
        """
        Compute Grad-CAM and Attention Gate heatmaps for a single MRI tensor.

        Args:
            image_3ch: Tensor of shape [1, 3, H, W] or [3, H, W].
            base_image: Optional 2D/3D numpy image for overlay background (defaults to channel 0).
            alpha: Heatmap overlay blend factor.
        """
        if image_3ch.ndim == 3:
            x = image_3ch.unsqueeze(0)
        elif image_3ch.ndim == 4:
            x = image_3ch[:1]
        else:
            raise ValueError(f"Expected 3D or 4D input tensor, got {tuple(image_3ch.shape)}")

        device = next(self.model.parameters()).device
        x = x.to(device).detach().clone().requires_grad_(True)
        _, _, h, w = x.shape

        activations: Dict[str, torch.Tensor] = {}
        gradients: Dict[str, torch.Tensor] = {}
        att_maps: List[torch.Tensor] = []
        handles = []

        target_layer = getattr(getattr(self.model, "dec2", None), "conv", None)
        if target_layer is None:
            target_layer = getattr(self.model, "bottleneck_out", None)

        def _fwd_hook(_module: nn.Module, _inp: Any, out: torch.Tensor) -> None:
            activations["target"] = out

            def _save_grad(g: torch.Tensor) -> None:
                gradients["target"] = g

            if out.requires_grad:
                out.register_hook(_save_grad)

        def _att_hook(_module: nn.Module, _inp: Any, out: torch.Tensor) -> None:
            att_maps.append(out.detach())

        was_training = self.model.training
        self.model.eval()
        try:
            if target_layer is not None:
                handles.append(target_layer.register_forward_hook(_fwd_hook))

            for dec_name in ("dec3", "dec2", "dec1"):
                dec_mod = getattr(self.model, dec_name, None)
                att_mod = getattr(dec_mod, "att_gate", None) if dec_mod is not None else None
                psi_mod = getattr(att_mod, "psi", None) if att_mod is not None else None
                if psi_mod is not None:
                    handles.append(psi_mod.register_forward_hook(_att_hook))

            with torch.enable_grad():
                self.model.zero_grad(set_to_none=True)
                logits = self.model(x)
                probs = torch.sigmoid(logits)
                fg_mask = (probs > 0.35).float().detach()
                if float(fg_mask.sum().item()) > 0:
                    score = (logits * fg_mask).sum()
                else:
                    score = (logits * probs.detach()).sum()
                score.backward()

            # Compute Grad-CAM from target layer activations & gradients
            if "target" in activations and "target" in gradients:
                act = activations["target"].detach()
                grad = gradients["target"].detach()
                weights = grad.mean(dim=(2, 3), keepdim=True)
                cam = F.relu((weights * act).sum(dim=1, keepdim=True))
                cam_up = F.interpolate(cam, size=(h, w), mode="bilinear", align_corners=False)
                gradcam_np = _normalize_map(cam_up[0, 0].cpu().numpy())
            else:
                gradcam_np = np.zeros((h, w), dtype=np.float32)

            # Fallback to input gradient magnitude if Grad-CAM collapsed to zero
            if float(gradcam_np.max()) < 1e-6 and x.grad is not None:
                saliency = x.grad.detach().abs().max(dim=1, keepdim=True)[0]
                gradcam_np = _normalize_map(saliency[0, 0].cpu().numpy())

            # Combine multi-scale Attention Gate spatial maps
            if att_maps:
                upsampled_att = [
                    F.interpolate(m, size=(h, w), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
                    for m in att_maps
                ]
                att_np = _normalize_map(np.mean(upsampled_att, axis=0))
            else:
                att_np = _normalize_map(probs[0, 0].detach().cpu().numpy())
        finally:
            for handle in handles:
                handle.remove()
            self.model.zero_grad(set_to_none=True)
            if was_training:
                self.model.train()

        if base_image is None:
            base_bg = (x[0, 0].detach().cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
        else:
            base_bg = base_image

        return {
            "gradcam_map": gradcam_np,
            "gradcam_overlay": heatmap_to_rgb_overlay(base_bg, gradcam_np, alpha=alpha),
            "attention_map": att_np,
            "attention_overlay": heatmap_to_rgb_overlay(base_bg, att_np, alpha=alpha, colormap=cv2.COLORMAP_INFERNO),
            "logits": logits.detach().cpu(),
            "probs": probs.detach().cpu(),
        }


class GrowthExplainer:
    """
    Hook-based ConvLSTM spatial Grad-CAM and temporal saliency extractor for SpatioTemporalGrowthNet.
    """

    def __init__(self, model: nn.Module) -> None:
        self.model = model

    def explain(
        self,
        seq_4ch: torch.Tensor,
        base_images: Optional[Sequence[np.ndarray]] = None,
        alpha: float = 0.45,
    ) -> Dict[str, Any]:
        """
        Compute per-timepoint spatial Grad-CAM heatmaps and temporal visit contribution weights.

        Args:
            seq_4ch: Tensor of shape [1, T, 4, H, W] or [T, 4, H, W].
            base_images: Optional list of T 2D/3D images for overlay backgrounds.
            alpha: Blend alpha for overlays.
        """
        if seq_4ch.ndim == 4:
            x = seq_4ch.unsqueeze(0)
        elif seq_4ch.ndim == 5:
            x = seq_4ch[:1]
        else:
            raise ValueError(f"Expected 4D or 5D input tensor, got {tuple(seq_4ch.shape)}")

        device = next(self.model.parameters()).device
        x = x.to(device).detach().clone().requires_grad_(True)
        _, t_steps, _, h, w = x.shape

        activations: Dict[str, torch.Tensor] = {}
        gradients: Dict[str, torch.Tensor] = {}
        handles = []

        target_layer = getattr(self.model, "enc4", None)
        if target_layer is None:
            target_layer = getattr(self.model, "enc3", None)

        def _fwd_hook(_module: nn.Module, _inp: Any, out: torch.Tensor) -> None:
            activations["enc"] = out

            def _save_grad(g: torch.Tensor) -> None:
                gradients["enc"] = g

            if out.requires_grad:
                out.register_hook(_save_grad)

        was_training = self.model.training
        self.model.eval()
        try:
            if target_layer is not None:
                handles.append(target_layer.register_forward_hook(_fwd_hook))

            with torch.enable_grad():
                self.model.zero_grad(set_to_none=True)
                out = self.model(x)
                pred_cls = int(torch.argmax(out["progression_logits"], dim=-1).item())
                prog_score = out["progression_logits"][0, pred_cls]

                pred_mask_logits = out["pred_mask_logits"]
                mask_probs = torch.sigmoid(pred_mask_logits)
                fg = (mask_probs > 0.35).float().detach()
                if float(fg.sum().item()) > 0:
                    mask_score = (pred_mask_logits * fg).mean()
                else:
                    mask_score = (pred_mask_logits * mask_probs.detach()).mean()

                total_score = prog_score + mask_score + 0.5 * out["growth_rate"].abs().sum()
                total_score.backward()

            heatmaps: List[np.ndarray] = []
            raw_energy: List[float] = []

            if "enc" in activations and "enc" in gradients:
                act = activations["enc"].detach()   # [T, C, hb, wb]
                grad = gradients["enc"].detach()    # [T, C, hb, wb]
                for t_idx in range(t_steps):
                    a_t = act[t_idx : t_idx + 1]
                    g_t = grad[t_idx : t_idx + 1]
                    w_t = g_t.mean(dim=(2, 3), keepdim=True)
                    cam_t = F.relu((w_t * a_t).sum(dim=1, keepdim=True))
                    cam_up = F.interpolate(cam_t, size=(h, w), mode="bilinear", align_corners=False)
                    hm_t = _normalize_map(cam_up[0, 0].cpu().numpy())
                    if float(hm_t.max()) < 1e-6 and x.grad is not None:
                        sal_t = x.grad[0, t_idx, :3].detach().abs().max(dim=0)[0].cpu().numpy()
                        hm_t = _normalize_map(sal_t)
                    heatmaps.append(hm_t)
                    raw_energy.append(float((g_t.abs() * a_t.abs()).sum().item()) + 1e-6)
            else:
                for t_idx in range(t_steps):
                    hm_t = _normalize_map(x[0, t_idx, 3].detach().cpu().numpy())
                    heatmaps.append(hm_t)
                    raw_energy.append(1.0)
        finally:
            for handle in handles:
                handle.remove()
            self.model.zero_grad(set_to_none=True)
            if was_training:
                self.model.train()

        energy_arr = np.asarray(raw_energy, dtype=np.float32)
        temporal_weights = (energy_arr / max(float(energy_arr.sum()), 1e-8)).astype(np.float32)

        overlays: List[np.ndarray] = []
        for t_idx in range(t_steps):
            if base_images is not None and t_idx < len(base_images):
                bg = base_images[t_idx]
            else:
                bg = (x[0, t_idx, 0].detach().cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
            overlays.append(heatmap_to_rgb_overlay(bg, heatmaps[t_idx], alpha=alpha))

        return {
            "spatial_heatmaps": np.stack(heatmaps, axis=0).astype(np.float32),
            "xai_overlays": overlays,
            "temporal_weights": temporal_weights,
            "outputs": {k: v.detach().cpu() for k, v in out.items()},
        }


def compute_seg_gradcam_and_attention(
    model: nn.Module,
    image_3ch: torch.Tensor,
    base_image: Optional[np.ndarray] = None,
    alpha: float = 0.45,
) -> Dict[str, Any]:
    """Convenience wrapper around SegmentationExplainer."""
    return SegmentationExplainer(model).explain(image_3ch, base_image=base_image, alpha=alpha)


def compute_growth_gradcam(
    model: nn.Module,
    seq_4ch: torch.Tensor,
    base_images: Optional[Sequence[np.ndarray]] = None,
    alpha: float = 0.45,
) -> Dict[str, Any]:
    """Convenience wrapper around GrowthExplainer."""
    return GrowthExplainer(model).explain(seq_4ch, base_images=base_images, alpha=alpha)
