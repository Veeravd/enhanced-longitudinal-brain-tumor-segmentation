"""Data preprocessing, patient-level split integrity, and dataset tests."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from src.data import (
    GROWTH_LABELS,
    BrainTumorSegDataset,
    LongitudinalTumorDataset,
    preprocess_mri_image,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SPLITS_PATH = PROJECT_ROOT / "data" / "splits.json"


@pytest.fixture(scope="module")
def splits_payload() -> dict:
    assert SPLITS_PATH.exists(), f"Missing splits file at {SPLITS_PATH}"
    return json.loads(SPLITS_PATH.read_text())


def test_splits_zero_patient_leakage(splits_payload: dict) -> None:
    """Verify train/val/test splits are strictly patient-disjoint."""
    train_pts = set(splits_payload["train_patients"])
    val_pts = set(splits_payload["val_patients"])
    test_pts = set(splits_payload["test_patients"])

    assert len(train_pts) > 0
    assert len(val_pts) > 0
    assert len(test_pts) > 0

    assert train_pts.isdisjoint(val_pts), "Patient leakage between train and val!"
    assert train_pts.isdisjoint(test_pts), "Patient leakage between train and test!"
    assert val_pts.isdisjoint(test_pts), "Patient leakage between val and test!"

    # Also verify directly from slice records (not just summary lists)
    splits = splits_payload["splits"]
    rec_train_pts = {r["patient_id"] for r in splits["train"]}
    rec_val_pts = {r["patient_id"] for r in splits["val"]}
    rec_test_pts = {r["patient_id"] for r in splits["test"]}

    assert rec_train_pts == train_pts
    assert rec_val_pts == val_pts
    assert rec_test_pts == test_pts
    assert rec_train_pts.isdisjoint(rec_val_pts)
    assert rec_train_pts.isdisjoint(rec_test_pts)
    assert rec_val_pts.isdisjoint(rec_test_pts)

    # Verify study_id disjointness as well
    rec_train_studies = {r["study_id"] for r in splits["train"]}
    rec_val_studies = {r["study_id"] for r in splits["val"]}
    rec_test_studies = {r["study_id"] for r in splits["test"]}
    assert rec_train_studies.isdisjoint(rec_val_studies)
    assert rec_train_studies.isdisjoint(rec_test_studies)
    assert rec_val_studies.isdisjoint(rec_test_studies)


def test_opencv_preprocessing_synthetic_shapes_dtypes_ranges() -> None:
    """Verify preprocess_mri_image output shapes, dtypes, and [0, 1] value bounds."""
    h, w = 256, 256
    yy, xx = np.mgrid[0:h, 0:w]
    brain = (((yy - 128) ** 2) / (85**2) + ((xx - 128) ** 2) / (70**2)) <= 1.0
    mri = np.zeros((h, w), dtype=np.float32)
    mri[brain] = 120.0
    tumor = (((yy - 110) ** 2) + ((xx - 140) ** 2)) <= (16**2)
    mri[tumor] = 220.0
    mask = tumor.astype(np.uint8) * 255

    out = preprocess_mri_image(mri, target_size=(256, 256), mask_or_path=mask, crop_roi=True)

    img_3ch = out["image_3ch"]
    assert img_3ch.shape == (3, 256, 256)
    assert img_3ch.dtype == np.float32
    assert np.isfinite(img_3ch).all()
    assert float(img_3ch.min()) >= 0.0
    assert float(img_3ch.max()) <= 1.0
    assert float(img_3ch.max()) > 0.5

    for key in ("raw", "roi_crop", "clahe", "sharpened"):
        arr = out[key]
        assert arr.shape == (256, 256)
        assert arr.dtype == np.uint8

    out_mask = out["mask"]
    assert out_mask.shape == (1, 256, 256)
    assert out_mask.dtype == np.float32
    unique_vals = set(np.unique(out_mask).tolist())
    assert unique_vals.issubset({0.0, 1.0})
    assert out_mask.sum() > 0


def test_opencv_preprocessing_real_scan(splits_payload: dict) -> None:
    """Verify preprocessing on an actual TCGA-LGG tumor slice and mask."""
    tumor_rec = next(r for r in splits_payload["splits"]["test"] if r["has_tumor"])
    img_path = PROJECT_ROOT / tumor_rec["image_path"]
    mask_path = PROJECT_ROOT / tumor_rec["mask_path"]

    out = preprocess_mri_image(
        img_path, target_size=(256, 256), mask_or_path=mask_path, crop_roi=True
    )
    assert out["image_3ch"].shape == (3, 256, 256)
    assert out["image_3ch"].dtype == np.float32
    assert np.isfinite(out["image_3ch"]).all()
    assert 0.0 <= float(out["image_3ch"].min()) <= float(out["image_3ch"].max()) <= 1.0
    assert out["mask"].shape == (1, 256, 256)
    assert out["mask"].sum() > 0


def test_brain_tumor_seg_dataset_valid_tensors() -> None:
    """Verify BrainTumorSegDataset across splits returns valid non-NaN tensors and disjoint patients."""
    ds_train = BrainTumorSegDataset(split="train", img_size=256, augment=False)
    ds_val = BrainTumorSegDataset(split="val", img_size=256, augment=False)
    ds_test = BrainTumorSegDataset(split="test", img_size=256, augment=False)

    assert len(ds_train) > 0 and len(ds_val) > 0 and len(ds_test) > 0
    assert set(ds_train.patients).isdisjoint(set(ds_val.patients))
    assert set(ds_train.patients).isdisjoint(set(ds_test.patients))
    assert set(ds_val.patients).isdisjoint(set(ds_test.patients))

    for ds in (ds_train, ds_val, ds_test):
        img, mask, meta = ds[0]
        assert isinstance(img, torch.Tensor)
        assert isinstance(mask, torch.Tensor)
        assert img.shape == (3, 256, 256)
        assert mask.shape == (1, 256, 256)
        assert img.dtype == torch.float32
        assert mask.dtype == torch.float32
        assert torch.isfinite(img).all()
        assert torch.isfinite(mask).all()
        assert float(img.min()) >= 0.0 and float(img.max()) <= 1.0
        assert set(torch.unique(mask).tolist()).issubset({0.0, 1.0})
        assert "patient_id" in meta and "slice_idx" in meta


def test_longitudinal_tumor_dataset_valid_tensors() -> None:
    """Verify LongitudinalTumorDataset returns consistent non-NaN sequences and growth targets."""
    ds_train = LongitudinalTumorDataset(split="train", seq_len=3, img_size=256, augment=False)
    ds_test = LongitudinalTumorDataset(split="test", seq_len=3, img_size=256, augment=False)

    assert len(ds_train) > 0 and len(ds_test) > 0
    assert set(ds_train.patients).isdisjoint(set(ds_test.patients))

    # Sample multiple indices to cover Regressing, Stable, and Progressing trajectories
    seen_labels = set()
    for idx in range(min(6, len(ds_test))):
        seq_imgs, seq_masks, tgt_img, tgt_mask, growth_label, growth_rate = ds_test[idx]
        assert seq_imgs.shape == (3, 3, 256, 256)
        assert seq_masks.shape == (3, 1, 256, 256)
        assert tgt_img.shape == (3, 256, 256)
        assert tgt_mask.shape == (1, 256, 256)

        for tensor in (seq_imgs, seq_masks, tgt_img, tgt_mask, growth_rate):
            assert torch.isfinite(tensor).all()

        assert float(seq_imgs.min()) >= 0.0 and float(seq_imgs.max()) <= 1.0
        assert float(tgt_img.min()) >= 0.0 and float(tgt_img.max()) <= 1.0
        assert set(torch.unique(seq_masks).tolist()).issubset({0.0, 1.0})
        assert set(torch.unique(tgt_mask).tolist()).issubset({0.0, 1.0})
        assert growth_label in GROWTH_LABELS
        seen_labels.add(growth_label)

        meta = ds_test.get_record_metadata(idx)
        assert meta["split"] == "test"
        assert "patient_id" in meta

    assert len(seen_labels) >= 2
