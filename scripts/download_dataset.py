#!/usr/bin/env python3
"""Download and organize the Brain Tumor MRI Segmentation dataset (TCGA-LGG).

Uses ``kagglehub.dataset_download("mateuszbuda/lgg-mri-segmentation")`` (public
dataset, works without authentication in kagglehub; falls back to direct public
Kaggle API archive URL if needed). Creates a clean workspace-local directory
``data/raw/lgg-mri-segmentation`` and records dataset metadata in
``data/dataset_info.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import urllib.request
import zipfile
from pathlib import Path
from typing import Optional

DATASET_SLUG = "mateuszbuda/lgg-mri-segmentation"
PUBLIC_DOWNLOAD_URL = (
    "https://www.kaggle.com/api/v1/datasets/download/mateuszbuda/lgg-mri-segmentation"
)


def _find_kaggle_mri_root(search_root: Path) -> Optional[Path]:
    """Locate the directory containing ``kaggle_3m`` or ``TCGA_*`` patient folders."""
    if (search_root / "kaggle_3m").is_dir():
        return search_root / "kaggle_3m"
    if any(p.is_dir() and p.name.startswith("TCGA_") for p in search_root.iterdir()):
        return search_root
    for child in search_root.rglob("kaggle_3m"):
        if child.is_dir():
            return child
    return None


def download_via_kagglehub(slug: str = DATASET_SLUG) -> Path:
    """Download dataset using kagglehub and return local cache path."""
    import kagglehub

    downloaded_path = Path(kagglehub.dataset_download(slug))
    return downloaded_path


def download_via_public_url(target_dir: Path, url: str = PUBLIC_DOWNLOAD_URL) -> Path:
    """Fallback download via Kaggle's public dataset archive endpoint."""
    target_dir.mkdir(parents=True, exist_ok=True)
    zip_path = target_dir / "lgg-mri-segmentation.zip"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(zip_path, "wb") as out:
        shutil.copyfileobj(resp, out)
    extract_dir = target_dir / "extracted"
    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_dir)
    zip_path.unlink(missing_ok=True)
    return extract_dir


def prepare_workspace_data(
    project_root: Path, force: bool = False
) -> dict:
    """Ensure dataset is present under ``data/raw/lgg-mri-segmentation``."""
    data_dir = project_root / "data"
    raw_dir = data_dir / "raw"
    target_link = raw_dir / "lgg-mri-segmentation"
    info_path = data_dir / "dataset_info.json"

    raw_dir.mkdir(parents=True, exist_ok=True)

    existing_root = _find_kaggle_mri_root(target_link) if target_link.exists() else None
    if existing_root is not None and not force:
        patients = sorted(
            p.name for p in existing_root.iterdir() if p.is_dir() and p.name.startswith("TCGA_")
        )
        if len(patients) > 0:
            info = _collect_stats(existing_root, DATASET_SLUG, "existing")
            info_path.write_text(json.dumps(info, indent=2))
            return info

    source_method = "kagglehub"
    try:
        cache_path = download_via_kagglehub(DATASET_SLUG)
    except Exception as exc:
        print(f"kagglehub download failed ({exc}); trying public archive fallback...")
        source_method = "public_url"
        cache_path = download_via_public_url(raw_dir / "_tmp_download")

    mri_root = _find_kaggle_mri_root(cache_path)
    if mri_root is None:
        raise RuntimeError(
            f"Downloaded dataset at {cache_path}, but could not find TCGA_* patient folders."
        )

    if target_link.is_symlink() or target_link.exists():
        if target_link.is_symlink():
            target_link.unlink()
        elif force:
            shutil.rmtree(target_link)

    if not target_link.exists():
        # Copy into data/raw/lgg-mri-segmentation so data/ is self-contained
        # (and avoids fragile external cache symlinks if cache is cleaned).
        shutil.copytree(mri_root, target_link)

    tmp_dl = raw_dir / "_tmp_download"
    if tmp_dl.exists():
        shutil.rmtree(tmp_dl, ignore_errors=True)

    info = _collect_stats(target_link, DATASET_SLUG, source_method)
    info_path.write_text(json.dumps(info, indent=2))
    return info


def _collect_stats(dataset_root: Path, slug: str, source_method: str) -> dict:
    patient_dirs = sorted(
        p for p in dataset_root.iterdir() if p.is_dir() and p.name.startswith("TCGA_")
    )
    total_images = 0
    total_masks = 0
    for pdir in patient_dirs:
        tifs = [f for f in pdir.iterdir() if f.suffix.lower() in {".tif", ".tiff", ".png", ".jpg"}]
        masks = [f for f in tifs if "_mask" in f.stem]
        imgs = [f for f in tifs if "_mask" not in f.stem]
        total_images += len(imgs)
        total_masks += len(masks)

    return {
        "dataset_slug": slug,
        "dataset_name": "TCGA-LGG Brain MRI Segmentation",
        "source_method": source_method,
        "is_native_longitudinal": False,
        "longitudinal_note": (
            "TCGA-LGG provides multi-slice FLAIR MRI volumes per patient at a single "
            "diagnostic study timepoint. LongitudinalTumorDataset anchors trajectories "
            "on real patient MRI slices and masks with physically modeled progression, "
            "regression, and stability dynamics."
        ),
        "raw_root": str(dataset_root),
        "num_patients": len(patient_dirs),
        "num_slices": total_images,
        "num_masks": total_masks,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Download TCGA-LGG Brain MRI dataset.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download / overwrite local data/raw/lgg-mri-segmentation.",
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    info = prepare_workspace_data(project_root, force=args.force)
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
