"""PyTorch Datasets and reproducible patient-level splits for Brain Tumor MRI.

Provides:
- ``create_patient_splits``: Builds ``data/splits.json`` with strict patient-level
  train/val/test separation (zero patient leakage).
- ``BrainTumorSegDataset``: Single-slice 2D segmentation dataset returning
  ``(image_3ch [3,H,W] float32, mask [1,H,W] float32, meta dict)``.
- ``LongitudinalTumorDataset``: Multi-timepoint longitudinal trajectory dataset
  returning ``(seq_images [T,3,H,W], seq_masks [T,1,H,W], target_image [3,H,W],
  target_mask [1,H,W], growth_label int, growth_rate float32)``.

Note on longitudinal trajectories:
    The TCGA-LGG dataset provides multi-slice FLAIR MRI studies from 110
    patients at a single diagnostic timepoint. ``LongitudinalTumorDataset``
    anchors every trajectory on a real patient MRI slice and ground-truth tumor
    mask from that split, then synthesizes physically plausible temporal
    progression, regression, and stability sequences via anisotropic signed-
    distance-field morphological deformation, tumor/peritumoral edema intensity
    synthesis, brain-boundary clamping, and inter-visit registration jitter.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
import torch
from scipy.ndimage import distance_transform_edt
from torch.utils.data import Dataset

from src.data.preprocessing import (
    build_mri_channels,
    compute_brain_roi_bbox,
    load_mask_image,
    load_mri_image,
    normalize_to_uint8,
    preprocess_mri_image,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RAW_DIR = PROJECT_ROOT / "data" / "raw" / "lgg-mri-segmentation"
DEFAULT_SPLITS_PATH = PROJECT_ROOT / "data" / "splits.json"

GROWTH_LABELS = {
    0: "Regressing",
    1: "Stable",
    2: "Progressing",
}


def _extract_patient_id(folder_name: str) -> str:
    """Extract canonical patient ID (e.g. ``TCGA_CS_4941``) from study folder."""
    parts = folder_name.split("_")
    if folder_name.startswith("TCGA_") and len(parts) >= 3:
        return "_".join(parts[:3])
    return folder_name


def _extract_slice_index(stem: str) -> int:
    """Parse trailing integer slice number from filename stem."""
    m = re.search(r"_(\d+)$", stem)
    return int(m.group(1)) if m else 0


def _resolve_path(path_str: str, project_root: Path) -> Path:
    p = Path(path_str)
    if p.is_absolute():
        return p
    return project_root / p


def create_patient_splits(
    raw_dir: Union[str, Path] = DEFAULT_RAW_DIR,
    splits_path: Union[str, Path] = DEFAULT_SPLITS_PATH,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
    project_root: Path = PROJECT_ROOT,
) -> Dict[str, Any]:
    """Scan ``raw_dir`` and create patient-disjoint train/val/test splits."""
    raw_root = Path(raw_dir)
    if not raw_root.exists():
        raise FileNotFoundError(
            f"Raw dataset directory not found: {raw_root}. "
            "Run `python scripts/download_dataset.py` first."
        )

    study_dirs = sorted(p for p in raw_root.iterdir() if p.is_dir())
    if not study_dirs:
        raise RuntimeError(f"No patient/study subdirectories found in {raw_root}")

    patient_records: Dict[str, List[Dict[str, Any]]] = {}
    for study_dir in study_dirs:
        patient_id = _extract_patient_id(study_dir.name)
        mask_files = {
            f.stem.replace("_mask", ""): f
            for f in study_dir.iterdir()
            if f.is_file()
            and f.suffix.lower() in {".tif", ".tiff", ".png", ".jpg", ".jpeg"}
            and f.stem.endswith("_mask")
        }
        img_files = [
            f
            for f in study_dir.iterdir()
            if f.is_file()
            and f.suffix.lower() in {".tif", ".tiff", ".png", ".jpg", ".jpeg"}
            and not f.stem.endswith("_mask")
        ]
        img_files.sort(key=lambda f: _extract_slice_index(f.stem))

        for img_path in img_files:
            mask_path = mask_files.get(img_path.stem)
            if mask_path is None:
                continue
            mask_arr = load_mask_image(mask_path)
            tumor_area_px = int(np.sum(mask_arr > 0.5))

            try:
                rel_img = str(img_path.relative_to(project_root))
                rel_mask = str(mask_path.relative_to(project_root))
            except ValueError:
                rel_img = str(img_path)
                rel_mask = str(mask_path)

            patient_records.setdefault(patient_id, []).append(
                {
                    "patient_id": patient_id,
                    "study_id": study_dir.name,
                    "slice_idx": _extract_slice_index(img_path.stem),
                    "image_path": rel_img,
                    "mask_path": rel_mask,
                    "has_tumor": bool(tumor_area_px > 0),
                    "tumor_area_px": tumor_area_px,
                }
            )

    all_patients = sorted(patient_records.keys())
    if len(all_patients) < 3:
        raise RuntimeError(f"Need at least 3 patients to split, found {len(all_patients)}")

    # Stratified-like ordering by patient tumor-slice count before round-robin / seeded split
    rng = np.random.RandomState(seed)
    patients_with_counts = [
        (pid, sum(1 for r in patient_records[pid] if r["has_tumor"]))
        for pid in all_patients
    ]
    patients_with_counts.sort(key=lambda x: (x[1], x[0]))

    # Shuffle within small strata of size ~7 so tumor burden is balanced across splits
    train_patients: List[str] = []
    val_patients: List[str] = []
    test_patients: List[str] = []

    stratum_size = 7
    for start in range(0, len(patients_with_counts), stratum_size):
        group = [p for p, _ in patients_with_counts[start : start + stratum_size]]
        rng.shuffle(group)
        n = len(group)
        n_train = max(1, int(round(n * train_ratio)))
        n_val = max(1 if n >= 3 else 0, int(round(n * val_ratio)))
        if n_train + n_val >= n and n >= 3:
            n_val = 1
            n_train = n - 2
        train_patients.extend(group[:n_train])
        val_patients.extend(group[n_train : n_train + n_val])
        test_patients.extend(group[n_train + n_val :])

    # Safety check: zero patient overlap
    s_tr, s_va, s_te = set(train_patients), set(val_patients), set(test_patients)
    assert not (s_tr & s_va), "Patient overlap between train and val!"
    assert not (s_tr & s_te), "Patient overlap between train and test!"
    assert not (s_va & s_te), "Patient overlap between val and test!"

    splits_dict = {
        "train": [r for pid in sorted(train_patients) for r in patient_records[pid]],
        "val": [r for pid in sorted(val_patients) for r in patient_records[pid]],
        "test": [r for pid in sorted(test_patients) for r in patient_records[pid]],
    }

    payload = {
        "dataset": "TCGA-LGG",
        "seed": seed,
        "is_native_longitudinal": False,
        "num_patients": len(all_patients),
        "patient_counts": {
            "train": len(train_patients),
            "val": len(val_patients),
            "test": len(test_patients),
        },
        "slice_counts": {k: len(v) for k, v in splits_dict.items()},
        "tumor_slice_counts": {
            k: sum(1 for r in v if r["has_tumor"]) for k, v in splits_dict.items()
        },
        "train_patients": sorted(train_patients),
        "val_patients": sorted(val_patients),
        "test_patients": sorted(test_patients),
        "splits": splits_dict,
    }

    out_path = Path(splits_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2))
    return payload


def load_or_create_splits(
    splits_path: Union[str, Path] = DEFAULT_SPLITS_PATH,
    raw_dir: Union[str, Path] = DEFAULT_RAW_DIR,
) -> Dict[str, Any]:
    """Load existing ``splits.json`` or generate it from ``raw_dir``."""
    p = Path(splits_path)
    if p.exists():
        return json.loads(p.read_text())
    return create_patient_splits(raw_dir=raw_dir, splits_path=p)


def _augment_pair(
    image_3ch: np.ndarray,
    mask: np.ndarray,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply synchronized geometric and mild intensity augmentation."""
    # Random horizontal / vertical flips
    if rng.random() < 0.5:
        image_3ch = image_3ch[:, :, ::-1].copy()
        mask = mask[:, :, ::-1].copy()
    if rng.random() < 0.3:
        image_3ch = image_3ch[:, ::-1, :].copy()
        mask = mask[:, ::-1, :].copy()

    # Random small affine rotation & scale
    if rng.random() < 0.7:
        _, h, w = image_3ch.shape
        angle = float(rng.uniform(-15.0, 15.0))
        scale = float(rng.uniform(0.92, 1.08))
        tx = float(rng.uniform(-0.05 * w, 0.05 * w))
        ty = float(rng.uniform(-0.05 * h, 0.05 * h))
        mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
        mat[0, 2] += tx
        mat[1, 2] += ty

        aug_chs = [
            cv2.warpAffine(
                image_3ch[c],
                mat,
                (w, h),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0.0,
            )
            for c in range(image_3ch.shape[0])
        ]
        image_3ch = np.stack(aug_chs, axis=0).astype(np.float32)
        mask_2d = cv2.warpAffine(
            mask[0],
            mat,
            (w, h),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0.0,
        )
        mask = (mask_2d > 0.5).astype(np.float32)[None, :, :]

    # Mild intensity gain/bias jitter on non-zero foreground
    if rng.random() < 0.5:
        gain = float(rng.uniform(0.92, 1.08))
        bias = float(rng.uniform(-0.03, 0.03))
        fg = image_3ch > 0.01
        image_3ch = np.where(fg, np.clip(image_3ch * gain + bias, 0.0, 1.0), 0.0).astype(
            np.float32
        )

    return np.clip(image_3ch, 0.0, 1.0).astype(np.float32), mask.astype(np.float32)


class BrainTumorSegDataset(Dataset):
    """2D Brain Tumor Segmentation dataset backed by ``data/splits.json``.

    Returns:
        ``(image_3ch, mask, meta)`` where:
            - ``image_3ch``: ``torch.FloatTensor`` of shape ``(3, H, W)`` in ``[0, 1]``
            - ``mask``: ``torch.FloatTensor`` of shape ``(1, H, W)`` in ``{0.0, 1.0}``
            - ``meta``: ``dict`` with patient/slice metadata and ROI info
    """

    def __init__(
        self,
        split: str = "train",
        img_size: int = 256,
        augment: Optional[bool] = None,
        data_root: Optional[Union[str, Path]] = None,
        splits_path: Optional[Union[str, Path]] = None,
        tumor_only: bool = False,
        crop_roi: bool = True,
        seed: int = 42,
    ) -> None:
        if split not in {"train", "val", "test"}:
            raise ValueError(f"Invalid split '{split}'; expected 'train', 'val', or 'test'.")

        self.split = split
        self.img_size = int(img_size)
        self.augment = (split == "train") if augment is None else bool(augment)
        self.crop_roi = bool(crop_roi)
        self.project_root = Path(data_root) if data_root is not None else PROJECT_ROOT
        self.splits_path = (
            Path(splits_path) if splits_path is not None else DEFAULT_SPLITS_PATH
        )

        splits_data = load_or_create_splits(splits_path=self.splits_path)
        records = list(splits_data["splits"][split])
        if tumor_only:
            records = [r for r in records if r.get("has_tumor", False)]

        self.records = records
        self.patients = sorted({r["patient_id"] for r in records})
        self._rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
        rec = self.records[idx]
        img_path = _resolve_path(rec["image_path"], self.project_root)
        mask_path = _resolve_path(rec["mask_path"], self.project_root)

        prep = preprocess_mri_image(
            img_path,
            target_size=(self.img_size, self.img_size),
            mask_or_path=mask_path,
            crop_roi=self.crop_roi,
        )
        image_3ch = prep["image_3ch"]
        mask = prep["mask"]

        if self.augment:
            image_3ch, mask = _augment_pair(image_3ch, mask, self._rng)

        meta = {
            "patient_id": rec["patient_id"],
            "study_id": rec["study_id"],
            "slice_idx": int(rec["slice_idx"]),
            "has_tumor": bool(mask.sum() > 0),
            "tumor_area_px": int(mask.sum()),
            "image_path": str(img_path),
            "mask_path": str(mask_path),
            "split": self.split,
        }

        return (
            torch.from_numpy(np.ascontiguousarray(image_3ch)).float(),
            torch.from_numpy(np.ascontiguousarray(mask)).float(),
            meta,
        )


def _warp_mask_anisotropic(
    base_mask: np.ndarray,
    brain_fg: np.ndarray,
    delta_px: float,
    theta: float,
    anisotropy: float,
    phase_x: float,
    phase_y: float,
) -> np.ndarray:
    """Deform a binary tumor mask organically along a signed distance field."""
    if abs(delta_px) < 1e-3:
        return base_mask.copy()

    h, w = base_mask.shape
    mask_bool = base_mask > 0.5
    if not np.any(mask_bool):
        return base_mask.copy()

    # Signed distance: positive outside tumor, negative inside tumor
    dist_out = distance_transform_edt(~mask_bool)
    dist_in = distance_transform_edt(mask_bool)
    sdf = dist_out - dist_in

    # Directional anisotropic modulation anchored around tumor centroid
    ys, xs = np.nonzero(mask_bool)
    cy, cx = float(np.mean(ys)), float(np.mean(xs))
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dy = yy - cy
    dx = xx - cx
    angles = np.arctan2(dy, dx)
    directional = 1.0 + anisotropy * np.cos(angles - theta)
    spatial_ripple = 1.0 + 0.18 * np.sin(0.08 * xx + phase_x) * np.cos(0.08 * yy + phase_y)
    local_shift = delta_px * np.clip(directional * spatial_ripple, 0.35, 1.85)

    # New mask: sdf <= local_shift, clamped within brain parenchyma
    warped = (sdf <= local_shift) & brain_fg
    warped_u8 = warped.astype(np.uint8)

    # Smooth boundary slightly to avoid jagged pixels
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    if delta_px > 0:
        warped_u8 = cv2.morphologyEx(warped_u8, cv2.MORPH_CLOSE, k)
    else:
        warped_u8 = cv2.morphologyEx(warped_u8, cv2.MORPH_OPEN, k)

    # Keep non-empty fallback if excessive erosion collapsed tiny lesions
    if warped_u8.sum() < 9:
        cy_i, cx_i = int(round(cy)), int(round(cx))
        cv2.circle(warped_u8, (cx_i, cy_i), 2, 1, -1)
        warped_u8 = warped_u8 & brain_fg.astype(np.uint8)

    return warped_u8.astype(np.float32)


def _synthesize_mri_for_mask(
    base_roi_u8: np.ndarray,
    base_mask: np.ndarray,
    target_mask: np.ndarray,
    brain_fg: np.ndarray,
    rng: np.random.Generator,
    apply_jitter: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Render realistic MRI intensity consistent with ``target_mask`` + jitter."""
    h, w = base_roi_u8.shape
    synth = base_roi_u8.astype(np.float32).copy()

    base_bool = base_mask > 0.5
    tgt_bool = target_mask > 0.5

    # Tumor & normal peritumoral intensity statistics from the real patient slice
    tumor_vals = synth[base_bool]
    tumor_mean = float(np.mean(tumor_vals)) if tumor_vals.size > 0 else 160.0
    tumor_std = float(max(np.std(tumor_vals), 10.0)) if tumor_vals.size > 0 else 18.0

    dilated_ring = cv2.dilate(
        base_bool.astype(np.uint8), np.ones((15, 15), np.uint8), iterations=1
    ).astype(bool)
    ring_bool = dilated_ring & (~base_bool) & brain_fg
    ring_vals = synth[ring_bool]
    if ring_vals.size < 16:
        ring_vals = synth[brain_fg & (~base_bool)]
    paren_mean = float(np.mean(ring_vals)) if ring_vals.size > 0 else 80.0
    paren_std = float(max(np.std(ring_vals), 8.0)) if ring_vals.size > 0 else 14.0

    # Expansion regions: previously normal parenchyma becomes hyperintense tumor/edema
    expand_region = tgt_bool & (~base_bool)
    if np.any(expand_region):
        soft_exp = cv2.GaussianBlur(expand_region.astype(np.float32), (7, 7), 1.8)
        tex = rng.normal(tumor_mean * 0.96, tumor_std * 0.65, size=(h, w)).astype(np.float32)
        tex = cv2.GaussianBlur(tex, (3, 3), 0.7)
        alpha = np.clip(soft_exp * 1.15, 0.0, 1.0)
        synth = np.where(expand_region, (1.0 - alpha) * synth + alpha * tex, synth)

        # Subtle peritumoral FLAIR edema rim right outside expanding margin
        outer_halo = (
            cv2.dilate(tgt_bool.astype(np.uint8), np.ones((7, 7), np.uint8), iterations=1).astype(
                bool
            )
            & (~tgt_bool)
            & brain_fg
        )
        if np.any(outer_halo):
            halo_boost = 0.14 * max(tumor_mean - paren_mean, 12.0)
            synth[outer_halo] = np.clip(synth[outer_halo] + halo_boost, 0.0, 255.0)

    # Regression regions: previously tumor becomes normal-appearing brain parenchyma
    regress_region = base_bool & (~tgt_bool)
    if np.any(regress_region):
        soft_reg = cv2.GaussianBlur(regress_region.astype(np.float32), (7, 7), 1.8)
        paren_tex = rng.normal(paren_mean, paren_std * 0.7, size=(h, w)).astype(np.float32)
        paren_tex = cv2.GaussianBlur(paren_tex, (3, 3), 0.8)
        alpha = np.clip(soft_reg * 1.15, 0.0, 1.0)
        synth = np.where(regress_region, (1.0 - alpha) * synth + alpha * paren_tex, synth)

    # Mild scanner gain + Rician-like measurement noise
    gain = float(rng.uniform(0.97, 1.03))
    noise = rng.normal(0.0, 2.2, size=(h, w)).astype(np.float32)
    synth = np.where(brain_fg, synth * gain + noise, 0.0)
    synth_u8 = np.clip(synth, 0.0, 255.0).round().astype(np.uint8)
    mask_f32 = tgt_bool.astype(np.float32)

    # Inter-visit registration jitter (small sub-pixel/pixel shift & rotation)
    if apply_jitter:
        angle = float(rng.uniform(-1.5, 1.5))
        tx = float(rng.uniform(-1.5, 1.5))
        ty = float(rng.uniform(-1.5, 1.5))
        mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
        mat[0, 2] += tx
        mat[1, 2] += ty
        synth_u8 = cv2.warpAffine(
            synth_u8, mat, (w, h), flags=cv2.INTER_LINEAR, borderValue=0
        )
        mask_f32 = (
            cv2.warpAffine(
                mask_f32, mat, (w, h), flags=cv2.INTER_NEAREST, borderValue=0.0
            )
            > 0.5
        ).astype(np.float32)

    return synth_u8, mask_f32


class LongitudinalTumorDataset(Dataset):
    """Multi-timepoint longitudinal brain tumor MRI + mask trajectory dataset.

    Each item returns:
        ``(seq_images, seq_masks, target_image, target_mask, growth_label, growth_rate)``
        - ``seq_images``: ``torch.FloatTensor`` ``(T, 3, H, W)`` in ``[0, 1]``
        - ``seq_masks``: ``torch.FloatTensor`` ``(T, 1, H, W)`` in ``{0.0, 1.0}``
        - ``target_image``: ``torch.FloatTensor`` ``(3, H, W)`` in ``[0, 1]``
        - ``target_mask``: ``torch.FloatTensor`` ``(1, H, W)`` in ``{0.0, 1.0}``
        - ``growth_label``: ``int`` (``0=Regressing``, ``1=Stable``, ``2=Progressing``)
        - ``growth_rate``: ``torch.FloatTensor`` scalar ``(area_target - area_last) / area_last``
    """

    def __init__(
        self,
        split: str = "train",
        seq_len: int = 3,
        img_size: int = 256,
        augment: Optional[bool] = None,
        data_root: Optional[Union[str, Path]] = None,
        splits_path: Optional[Union[str, Path]] = None,
        seed: int = 42,
        crop_roi: bool = True,
        min_tumor_area: int = 40,
    ) -> None:
        if split not in {"train", "val", "test"}:
            raise ValueError(f"Invalid split '{split}'; expected 'train', 'val', or 'test'.")
        if seq_len < 2:
            raise ValueError(f"seq_len must be >= 2, got {seq_len}")

        self.split = split
        self.seq_len = int(seq_len)
        self.img_size = int(img_size)
        self.augment = (split == "train") if augment is None else bool(augment)
        self.crop_roi = bool(crop_roi)
        self.seed = int(seed)
        self.project_root = Path(data_root) if data_root is not None else PROJECT_ROOT
        self.splits_path = (
            Path(splits_path) if splits_path is not None else DEFAULT_SPLITS_PATH
        )

        splits_data = load_or_create_splits(splits_path=self.splits_path)
        all_records = splits_data["splits"][split]
        self.records = [
            r
            for r in all_records
            if r.get("has_tumor", False) and r.get("tumor_area_px", 0) >= min_tumor_area
        ]
        if not self.records:
            self.records = [r for r in all_records if r.get("has_tumor", False)]

        self.patients = sorted({r["patient_id"] for r in self.records})

    def __len__(self) -> int:
        return len(self.records)

    def get_record_metadata(self, idx: int) -> Dict[str, Any]:
        """Return source patient/slice metadata for sample ``idx``."""
        rec = self.records[idx]
        return {
            "patient_id": rec["patient_id"],
            "study_id": rec["study_id"],
            "slice_idx": int(rec["slice_idx"]),
            "split": self.split,
            "is_native_longitudinal": False,
            "trajectory_mode": "physically_modeled_anchored_on_real_mri",
        }

    def __getitem__(
        self, idx: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, torch.Tensor]:
        rec = self.records[idx]
        img_path = _resolve_path(rec["image_path"], self.project_root)
        mask_path = _resolve_path(rec["mask_path"], self.project_root)

        # Deterministic per-index RNG for val/test; randomized epoch variation for train
        if self.split == "train" and self.augment:
            rng = np.random.default_rng()
            growth_label = int(rng.integers(0, 3))
        else:
            split_offset = {"train": 0, "val": 100_000, "test": 200_000}[self.split]
            rng = np.random.default_rng(self.seed + split_offset + idx * 97)
            growth_label = int(idx % 3)

        raw_f32 = load_mri_image(img_path)
        raw_u8_orig = normalize_to_uint8(raw_f32)
        orig_h, orig_w = raw_u8_orig.shape[:2]
        if self.crop_roi:
            x1, y1, x2, y2 = compute_brain_roi_bbox(raw_u8_orig)
        else:
            x1, y1, x2, y2 = (0, 0, orig_w, orig_h)

        roi_u8 = raw_u8_orig[y1:y2, x1:x2]
        mask_orig = load_mask_image(mask_path)
        mask_roi = mask_orig[y1:y2, x1:x2]

        target_wh = (self.img_size, self.img_size)
        if roi_u8.shape != target_wh:
            roi_u8 = cv2.resize(roi_u8, target_wh, interpolation=cv2.INTER_CUBIC)
            mask_roi = cv2.resize(mask_roi, target_wh, interpolation=cv2.INTER_NEAREST)

        base_roi_u8 = cv2.bilateralFilter(roi_u8, d=5, sigmaColor=25, sigmaSpace=25)
        base_mask = (mask_roi > 0.5).astype(np.float32)
        brain_fg = base_roi_u8 > 5

        # Estimate effective tumor radius to scale morphological shifts appropriately
        area_px = max(float(base_mask.sum()), 1.0)
        eff_radius = float(np.sqrt(area_px / np.pi))
        step_base = float(np.clip(eff_radius * rng.uniform(0.11, 0.17), 1.6, 5.5))

        theta = float(rng.uniform(0.0, 2.0 * np.pi))
        anisotropy = float(rng.uniform(0.25, 0.55))
        phase_x = float(rng.uniform(0.0, 2.0 * np.pi))
        phase_y = float(rng.uniform(0.0, 2.0 * np.pi))

        total_steps = self.seq_len + 1  # T history + 1 target future timepoint
        # Center trajectory around real anchor slice at t=1
        if growth_label == 2:  # Progressing
            offsets = [(-1.0 + k) * step_base for k in range(total_steps)]
        elif growth_label == 0:  # Regressing
            offsets = [(1.5 - k) * step_base for k in range(total_steps)]
            # Keep initial t=0 safely inside brain and final t=T non-collapsed
            offsets = [o - 0.3 * step_base for o in offsets]
        else:  # Stable
            offsets = [float(rng.uniform(-0.22, 0.22)) for _ in range(total_steps)]

        # Optional spatial flip/rotation shared across the whole longitudinal series
        do_hflip = self.augment and (rng.random() < 0.5)
        do_vflip = self.augment and (rng.random() < 0.25)

        imgs_list: List[np.ndarray] = []
        masks_list: List[np.ndarray] = []

        for t_idx, delta_px in enumerate(offsets):
            t_mask = _warp_mask_anisotropic(
                base_mask=base_mask,
                brain_fg=brain_fg,
                delta_px=delta_px,
                theta=theta,
                anisotropy=anisotropy,
                phase_x=phase_x + 0.15 * t_idx,
                phase_y=phase_y + 0.15 * t_idx,
            )
            synth_u8, jittered_mask = _synthesize_mri_for_mask(
                base_roi_u8=base_roi_u8,
                base_mask=base_mask,
                target_mask=t_mask,
                brain_fg=brain_fg,
                rng=rng,
                apply_jitter=True,
            )
            if do_hflip:
                synth_u8 = synth_u8[:, ::-1].copy()
                jittered_mask = jittered_mask[:, ::-1].copy()
            if do_vflip:
                synth_u8 = synth_u8[::-1, :].copy()
                jittered_mask = jittered_mask[::-1, :].copy()

            ch = build_mri_channels(synth_u8)
            imgs_list.append(ch["image_3ch"])
            masks_list.append(jittered_mask[None, :, :])

        seq_images = np.stack(imgs_list[: self.seq_len], axis=0).astype(np.float32)
        seq_masks = np.stack(masks_list[: self.seq_len], axis=0).astype(np.float32)
        target_image = imgs_list[-1].astype(np.float32)
        target_mask = masks_list[-1].astype(np.float32)

        area_last = max(float(seq_masks[-1].sum()), 1.0)
        area_target = float(target_mask.sum())
        growth_rate = float(np.clip((area_target - area_last) / area_last, -0.85, 1.50))

        # Guarantee strict label <-> growth_rate consistency despite tiny discretization
        if growth_rate <= -0.06:
            growth_label = 0
        elif growth_rate >= 0.06:
            growth_label = 2
        else:
            growth_label = 1

        return (
            torch.from_numpy(np.ascontiguousarray(seq_images)).float(),
            torch.from_numpy(np.ascontiguousarray(seq_masks)).float(),
            torch.from_numpy(np.ascontiguousarray(target_image)).float(),
            torch.from_numpy(np.ascontiguousarray(target_mask)).float(),
            int(growth_label),
            torch.tensor(growth_rate, dtype=torch.float32),
        )
