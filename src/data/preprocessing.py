"""OpenCV-based MRI preprocessing pipeline for Brain Tumor Segmentation.

Supports 2D image formats (.tif, .tiff, .png, .jpg, .jpeg) and 3D NIfTI volumes
(.nii, .nii.gz). Performs brain ROI detection/cropping, bilateral denoising,
robust intensity normalization, CLAHE contrast enhancement, and local contrast
sharpening to produce a 3-channel float32 tensor in [0, 1]:
    channel 0: normalized_mri
    channel 1: clahe_enhanced
    channel 2: local_contrast_sharpened
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import cv2
import nibabel as nib
import numpy as np
from PIL import Image

ImageInput = Union[str, Path, np.ndarray, Image.Image]


def load_mri_image(
    img_or_path: ImageInput,
    slice_idx: Optional[int] = None,
    prefer_flair_channel: bool = True,
) -> np.ndarray:
    """Load an MRI slice from disk or memory into a 2D float32 array.

    Handles:
    - NIfTI files (``.nii``, ``.nii.gz``): extracts axial slice ``slice_idx``
      (defaults to the slice with highest brain signal near volume center).
    - Standard images (``.tif``, ``.tiff``, ``.png``, ``.jpg``): loads with
      OpenCV. For 3-channel TCGA-LGG TIF images ``[pre, FLAIR, post]``, uses
      the FLAIR channel (index 1) when ``prefer_flair_channel=True`` or
      luminance grayscale otherwise.
    - NumPy arrays or PIL Images.
    """
    if isinstance(img_or_path, (str, Path)):
        path = Path(img_or_path)
        if not path.exists():
            raise FileNotFoundError(f"MRI image not found: {path}")
        name_lower = path.name.lower()
        if name_lower.endswith(".nii") or name_lower.endswith(".nii.gz"):
            vol = nib.load(str(path)).get_fdata(dtype=np.float32)
            if vol.ndim == 4:
                vol = vol[..., 0]
            if vol.ndim != 3:
                raise ValueError(f"Expected 3D/4D NIfTI volume, got shape {vol.shape}")
            if slice_idx is None:
                # Pick informative middle axial slice
                z_scores = np.mean(vol > np.percentile(vol, 50), axis=(0, 1))
                mid = vol.shape[2] // 2
                lo = max(0, mid - vol.shape[2] // 6)
                hi = min(vol.shape[2], mid + vol.shape[2] // 6 + 1)
                slice_idx = int(lo + np.argmax(z_scores[lo:hi]))
            slice_2d = np.rot90(vol[:, :, int(slice_idx)]).astype(np.float32)
            return slice_2d

        arr = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if arr is None:
            raise ValueError(f"Failed to read image with OpenCV: {path}")
    elif isinstance(img_or_path, Image.Image):
        arr = np.array(img_or_path)
        if arr.ndim == 3 and arr.shape[2] >= 3:
            # PIL is RGB; convert to BGR for consistent channel handling below
            arr = cv2.cvtColor(arr[:, :, :3], cv2.COLOR_RGB2BGR)
    elif isinstance(img_or_path, np.ndarray):
        arr = img_or_path.copy()
    else:
        raise TypeError(f"Unsupported image input type: {type(img_or_path)}")

    if arr.ndim == 2:
        return arr.astype(np.float32)
    if arr.ndim == 3:
        if arr.shape[2] == 1:
            return arr[:, :, 0].astype(np.float32)
        if arr.shape[2] >= 3:
            # OpenCV loads BGR; in TCGA-LGG RGB TIFs (pre, FLAIR, post),
            # green/FLAIR is channel 1 in both RGB and BGR.
            if prefer_flair_channel:
                # Check if channels differ meaningfully (multi-sequence) vs grayscale RGB
                b, g, r = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
                if np.mean(np.abs(g.astype(np.float32) - r.astype(np.float32))) > 1.0:
                    return g.astype(np.float32)
            gray = cv2.cvtColor(arr[:, :, :3], cv2.COLOR_BGR2GRAY)
            return gray.astype(np.float32)

    raise ValueError(f"Unsupported MRI array shape: {arr.shape}")


def load_mask_image(
    mask_or_path: ImageInput,
    slice_idx: Optional[int] = None,
) -> np.ndarray:
    """Load a binary tumor mask into a 2D float32 array with values in {0.0, 1.0}."""
    if isinstance(mask_or_path, (str, Path)):
        path = Path(mask_or_path)
        if not path.exists():
            raise FileNotFoundError(f"Mask not found: {path}")
        name_lower = path.name.lower()
        if name_lower.endswith(".nii") or name_lower.endswith(".nii.gz"):
            vol = nib.load(str(path)).get_fdata(dtype=np.float32)
            if vol.ndim == 4:
                vol = vol[..., 0]
            if slice_idx is None:
                slice_idx = vol.shape[2] // 2
            arr = np.rot90(vol[:, :, int(slice_idx)])
        else:
            arr = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if arr is None:
                raise ValueError(f"Failed to read mask: {path}")
    elif isinstance(mask_or_path, Image.Image):
        arr = np.array(mask_or_path.convert("L"))
    elif isinstance(mask_or_path, np.ndarray):
        arr = mask_or_path
        if arr.ndim == 3:
            arr = arr[:, :, 0] if arr.shape[2] == 1 else cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
    else:
        raise TypeError(f"Unsupported mask input type: {type(mask_or_path)}")

    return (arr.astype(np.float32) > 0.5).astype(np.float32)


def normalize_to_uint8(img_2d: np.ndarray) -> np.ndarray:
    """Robustly normalize an arbitrary 2D MRI slice to uint8 [0, 255]."""
    arr = np.nan_to_num(img_2d.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    lo = float(np.min(arr))
    hi = float(np.max(arr))
    if hi - lo < 1e-6:
        return np.zeros(arr.shape, dtype=np.uint8)
    # Clip extreme top 0.2% hot pixels while keeping background zero
    fg = arr[arr > lo + 1e-6]
    if fg.size > 16:
        p_hi = float(np.percentile(fg, 99.8))
        hi = max(p_hi, lo + 1e-5)
    scaled = np.clip((arr - lo) / (hi - lo), 0.0, 1.0)
    return (scaled * 255.0).round().astype(np.uint8)


def compute_brain_roi_bbox(
    gray_uint8: np.ndarray,
    margin: int = 6,
    min_area_ratio: float = 0.05,
) -> Tuple[int, int, int, int]:
    """Compute tight brain ROI bounding box ``(x1, y1, x2, y2)`` via OpenCV.

    Uses Gaussian blur + Otsu thresholding + morphological closing/opening and
    retains the largest connected brain foreground component. Falls back to the
    full image if the scan has negligible foreground.
    """
    h, w = gray_uint8.shape[:2]
    if gray_uint8.max() <= 5:
        return (0, 0, w, h)

    blurred = cv2.GaussianBlur(gray_uint8, (5, 5), 0)
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Combine with a low intensity floor so dark background noise is excluded
    fg_mask = cv2.bitwise_and(thresh, (gray_uint8 > 8).astype(np.uint8) * 255)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel)
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(fg_mask, connectivity=8)
    if num_labels <= 1:
        return (0, 0, w, h)

    # Largest non-background component
    areas = stats[1:, cv2.CC_STAT_AREA]
    best_idx = 1 + int(np.argmax(areas))
    best_area = int(stats[best_idx, cv2.CC_STAT_AREA])
    if best_area < int(min_area_ratio * h * w):
        return (0, 0, w, h)

    x = int(stats[best_idx, cv2.CC_STAT_LEFT])
    y = int(stats[best_idx, cv2.CC_STAT_TOP])
    bw = int(stats[best_idx, cv2.CC_STAT_WIDTH])
    bh = int(stats[best_idx, cv2.CC_STAT_HEIGHT])

    x1 = max(0, x - margin)
    y1 = max(0, y - margin)
    x2 = min(w, x + bw + margin)
    y2 = min(h, y + bh + margin)

    if (x2 - x1) < 16 or (y2 - y1) < 16:
        return (0, 0, w, h)
    return (x1, y1, x2, y2)


def build_mri_channels(
    roi_resized: np.ndarray,
) -> Dict[str, Any]:
    """Construct denoised 3-channel MRI features from a resized 2D uint8 slice.

    Returns dict with ``image_3ch`` (float32 ``(3, H, W)`` in ``[0, 1]``),
    ``roi_crop`` (denoised uint8), ``clahe`` (uint8), and ``sharpened`` (uint8).
    """
    # 1. Edge-preserving noise reduction (bilateral filter)
    denoised = cv2.bilateralFilter(roi_resized, d=5, sigmaColor=25, sigmaSpace=25)

    # 2. Channel 0: Normalized MRI in [0, 1]
    norm_ch = denoised.astype(np.float32) / 255.0
    if norm_ch.max() > 0:
        fg_vals = norm_ch[norm_ch > 0.02]
        if fg_vals.size > 16:
            p_lo, p_hi = np.percentile(fg_vals, [0.5, 99.5])
            if p_hi - p_lo > 1e-4:
                norm_ch = np.clip((norm_ch - p_lo) / (p_hi - p_lo), 0.0, 1.0)
                norm_ch[denoised <= 3] = 0.0

    # 3. Channel 1: CLAHE contrast enhancement
    clahe_op = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    clahe_u8 = clahe_op.apply(denoised)
    clahe_u8[denoised <= 3] = 0
    clahe_ch = np.clip(clahe_u8.astype(np.float32) / 255.0, 0.0, 1.0)

    # 4. Channel 2: Local contrast sharpening (unsharp mask on CLAHE)
    gaussian_blur = cv2.GaussianBlur(clahe_u8, (0, 0), sigmaX=2.0)
    sharpened_u8 = cv2.addWeighted(clahe_u8, 1.5, gaussian_blur, -0.5, 0)
    sharpened_u8[denoised <= 3] = 0
    sharp_ch = np.clip(sharpened_u8.astype(np.float32) / 255.0, 0.0, 1.0)

    image_3ch = np.stack([norm_ch, clahe_ch, sharp_ch], axis=0).astype(np.float32)
    image_3ch = np.clip(image_3ch, 0.0, 1.0)
    return {
        "image_3ch": image_3ch,
        "roi_crop": denoised,
        "clahe": clahe_u8,
        "sharpened": sharpened_u8,
    }


def preprocess_mri_image(
    img_or_path: ImageInput,
    target_size: Tuple[int, int] = (256, 256),
    mask_or_path: Optional[ImageInput] = None,
    slice_idx: Optional[int] = None,
    crop_roi: bool = True,
) -> Dict[str, Any]:
    """Run full OpenCV preprocessing on an MRI image and optional mask.

    Args:
        img_or_path: Path to MRI file (``.tif/.png/.jpg/.nii/.nii.gz``), NumPy
            array, or PIL Image.
        target_size: Spatial output size ``(H, W)``, default ``(256, 256)``.
        mask_or_path: Optional paired ground-truth mask; receives the exact same
            ROI crop and resize so spatial alignment is preserved.
        slice_idx: Optional axial slice index for 3D NIfTI volumes.
        crop_roi: Whether to crop to the detected brain ROI bounding box.

    Returns:
        Dictionary containing:
            - ``image_3ch``: ``np.ndarray`` float32 ``(3, H, W)`` in ``[0, 1]``
              with channels ``[normalized_mri, clahe_enhanced, local_contrast_sharpened]``
            - ``raw``: ``np.ndarray`` uint8 ``(H, W)`` resized original slice
            - ``roi_crop``: ``np.ndarray`` uint8 ``(H, W)`` ROI-cropped & denoised
            - ``clahe``: ``np.ndarray`` uint8 ``(H, W)`` CLAHE-enhanced ROI
            - ``sharpened``: ``np.ndarray`` uint8 ``(H, W)`` locally sharpened ROI
            - ``roi_bbox``: ``(x1, y1, x2, y2)`` tuple in original pixel space
            - ``orig_shape``: ``(orig_h, orig_w)`` tuple
            - ``mask`` (if ``mask_or_path`` is provided): ``np.ndarray`` float32
              ``(1, H, W)`` binary mask in ``{0.0, 1.0}``
    """
    target_h, target_w = int(target_size[0]), int(target_size[1])
    raw_f32 = load_mri_image(img_or_path, slice_idx=slice_idx)
    orig_h, orig_w = raw_f32.shape[:2]
    raw_u8_orig = normalize_to_uint8(raw_f32)

    if crop_roi:
        x1, y1, x2, y2 = compute_brain_roi_bbox(raw_u8_orig)
    else:
        x1, y1, x2, y2 = (0, 0, orig_w, orig_h)

    roi_u8 = raw_u8_orig[y1:y2, x1:x2]
    if roi_u8.shape[0] != target_h or roi_u8.shape[1] != target_w:
        roi_resized = cv2.resize(roi_u8, (target_w, target_h), interpolation=cv2.INTER_CUBIC)
    else:
        roi_resized = roi_u8.copy()

    if raw_u8_orig.shape[0] != target_h or raw_u8_orig.shape[1] != target_w:
        raw_resized = cv2.resize(
            raw_u8_orig, (target_w, target_h), interpolation=cv2.INTER_LINEAR
        )
    else:
        raw_resized = raw_u8_orig.copy()

    channels = build_mri_channels(roi_resized)

    result: Dict[str, Any] = {
        "image_3ch": channels["image_3ch"],
        "raw": raw_resized,
        "roi_crop": channels["roi_crop"],
        "clahe": channels["clahe"],
        "sharpened": channels["sharpened"],
        "roi_bbox": (int(x1), int(y1), int(x2), int(y2)),
        "orig_shape": (int(orig_h), int(orig_w)),
    }

    if mask_or_path is not None:
        mask_arr = load_mask_image(mask_or_path, slice_idx=slice_idx)
        mask_roi = mask_arr[y1:y2, x1:x2]
        if mask_roi.shape[0] != target_h or mask_roi.shape[1] != target_w:
            mask_resized = cv2.resize(
                mask_roi, (target_w, target_h), interpolation=cv2.INTER_NEAREST
            )
        else:
            mask_resized = mask_roi
        mask_bin = (mask_resized > 0.5).astype(np.float32)[None, :, :]
        result["mask"] = mask_bin

    return result
