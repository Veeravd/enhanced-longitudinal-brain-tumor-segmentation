#!/usr/bin/env python3
"""End-to-end CLI for Brain Tumor MRI Segmentation & Longitudinal Growth Prediction."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scripts.download_dataset import prepare_workspace_data
from src.data.dataset import create_patient_splits, load_or_create_splits
from src.evaluate import run_evaluation
from src.inference import (
    BrainTumorPipeline,
    load_test_longitudinal_sequence,
    load_test_patient_scan,
)
from src.report import (
    generate_longitudinal_pdf_report,
    generate_segmentation_pdf_report,
)
from src.train import load_config, set_seed, train_growth, train_segmentation

PROJECT_ROOT = Path(__file__).resolve().parent


def _save_single_seg_figure(
    res: Dict[str, Any],
    save_path: Path,
    title: str = "Single-Scan Hybrid CNN-Transformer Segmentation",
) -> None:
    has_gt = "gt_mask" in res
    ncols = 5 if has_gt else 4
    fig, axes = plt.subplots(1, ncols, figsize=(4.0 * ncols, 4.2))
    fig.suptitle(title, fontsize=12, fontweight="bold")

    axes[0].imshow(res["raw_image"], cmap="gray")
    axes[0].set_title("Original MRI")

    axes[1].imshow(res["clahe_image"], cmap="gray")
    axes[1].set_title("OpenCV CLAHE ROI")

    axes[2].imshow(res["mask_overlay"])
    axes[2].set_title(
        f"Mask Overlay ({res['tumor_area_px']} px / {res['tumor_area_mm2']:.1f} mm²)"
    )

    axes[3].imshow(res["contour_overlay"])
    axes[3].set_title(f"OpenCV Contours (Conf {res['mean_confidence']:.2f})")

    if has_gt:
        axes[4].imshow(res["agreement_overlay"])
        axes[4].set_title(
            f"GT Agreement (Dice={res['gt_dice']:.3f}, IoU={res['gt_iou']:.3f})"
        )

    for ax in axes:
        ax.axis("off")

    plt.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def _save_longitudinal_figure(
    res: Dict[str, Any],
    save_path: Path,
    title: str = "Longitudinal Spatio-Temporal Growth Prediction (ConvLSTM)",
) -> None:
    tps = res["timepoints"]
    n_tp = len(tps)
    ncols = n_tp + 2  # T0..Tn + Pred Future + Diff Overlay

    fig = plt.figure(figsize=(3.8 * ncols, 8.0))
    gs = fig.add_gridspec(2, ncols, height_ratios=[1.2, 1.0])
    fig.suptitle(title, fontsize=13, fontweight="bold")

    for i, tp in enumerate(tps):
        ax = fig.add_subplot(gs[0, i])
        ax.imshow(tp["contour_overlay"])
        ax.set_title(f"{tp['label']} ({tp['area_px']} px)")
        ax.axis("off")

    ax_pred = fig.add_subplot(gs[0, n_tp])
    ax_pred.imshow(res["pred_future_contour"])
    ax_pred.set_title(
        f"{res['next_label']} ({res['pred_future_area_px']} px)"
    )
    ax_pred.axis("off")

    ax_diff = fig.add_subplot(gs[0, n_tp + 1])
    ax_diff.imshow(res["diff_overlay"])
    ax_diff.set_title(
        f"Change: {res['progression_status']} ({res['growth_percentage']:+.1f}%)"
    )
    ax_diff.axis("off")

    # Bottom row: area trajectory plot + progression probability breakdown
    ax_traj = fig.add_subplot(gs[1, : max(2, ncols - 1)])
    labels = res["timepoint_labels"]
    areas = res["area_trajectory_px"]
    x_idx = list(range(len(labels)))
    ax_traj.plot(x_idx[:-1], areas[:-1], marker="o", linewidth=2.5, label="Observed Tumor Area (px)")
    ax_traj.plot(
        x_idx[-2:],
        areas[-2:],
        marker="D",
        linestyle="--",
        linewidth=2.5,
        color="#ff7043",
        label="Predicted Future Trajectory",
    )
    ax_traj.set_xticks(x_idx)
    ax_traj.set_xticklabels(labels)
    ax_traj.set_ylabel("Tumor Area (px)")
    ax_traj.set_title(
        f"Trajectory | Status: {res['progression_status']} | "
        f"Predicted Growth: {res['growth_percentage']:+.1f}% "
        f"(Expand: +{res['expansion_px']} px, Regress: -{res['regression_px']} px)"
    )
    ax_traj.grid(alpha=0.3)
    ax_traj.legend()

    ax_prob = fig.add_subplot(gs[1, -1])
    cls_names = list(res["progression_probabilities"].keys())
    cls_vals = [res["progression_probabilities"][k] for k in cls_names]
    colors = ["#42a5f5", "#66bb6a", "#ef5350"]
    ax_prob.barh(cls_names, cls_vals, color=colors)
    ax_prob.set_xlim(0.0, 1.0)
    ax_prob.set_xlabel("Probability")
    ax_prob.set_title("Progression Class Prob.")
    ax_prob.grid(axis="x", alpha=0.3)

    plt.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def run_preprocess(cfg: Dict[str, Any]) -> Dict[str, Any]:
    print("[Pipeline] Preparing dataset & patient-disjoint splits...")
    info = prepare_workspace_data(PROJECT_ROOT, force=False)
    splits_path = PROJECT_ROOT / cfg["data"]["splits_file"]
    if splits_path.exists():
        splits_payload = load_or_create_splits(splits_path=splits_path)
    else:
        splits_payload = create_patient_splits(splits_path=splits_path)

    tr_p = set(splits_payload["train_patients"])
    va_p = set(splits_payload["val_patients"])
    te_p = set(splits_payload["test_patients"])
    assert not (tr_p & va_p) and not (tr_p & te_p) and not (va_p & te_p), "Patient leakage detected!"

    summary = {
        "dataset": info.get("dataset_name", "TCGA-LGG"),
        "patient_counts": splits_payload["patient_counts"],
        "slice_counts": splits_payload["slice_counts"],
        "tumor_slice_counts": splits_payload["tumor_slice_counts"],
        "splits_file": str(splits_path),
    }
    print(json.dumps(summary, indent=2))
    return summary


def run_train(
    cfg: Dict[str, Any],
    stage: str = "all",
    epochs: Optional[int] = None,
    batch_size: Optional[int] = None,
) -> None:
    set_seed(int(cfg.get("seed", 42)))
    if stage in ("seg", "all"):
        train_segmentation(cfg, epochs_override=epochs, batch_size_override=batch_size)
    if stage in ("growth", "all"):
        train_growth(cfg, epochs_override=epochs, batch_size_override=batch_size)


def run_predict(
    cfg: Dict[str, Any],
    image_path: Optional[str] = None,
    mask_path: Optional[str] = None,
    scan_paths: Optional[List[str]] = None,
    patient_idx: int = 2,
    output_dir: str = "outputs/predictions",
    device: Optional[str] = None,
    export_pdf: bool = True,
) -> Dict[str, Any]:
    paths_cfg = cfg["paths"]
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pipeline = BrainTumorPipeline(
        seg_checkpoint=PROJECT_ROOT / paths_cfg["seg_checkpoint"],
        growth_checkpoint=PROJECT_ROOT / paths_cfg["growth_checkpoint"],
        config_path=PROJECT_ROOT / "configs" / "config.yaml",
        device=device,
    )

    summary: Dict[str, Any] = {
        "device": str(pipeline.device),
        "outputs_dir": str(out_dir),
    }

    if scan_paths:
        if len(scan_paths) < 2:
            raise ValueError("--scans requires at least 2 multi-timepoint image paths.")
        res_long = pipeline.predict_longitudinal_growth(scan_paths)
        long_fig_path = out_dir / "longitudinal_prediction.png"
        _save_longitudinal_figure(res_long, long_fig_path)
        summary["mode"] = "user_longitudinal"
        summary["longitudinal"] = {
            "input_scans": scan_paths,
            "timepoint_labels": res_long["timepoint_labels"],
            "area_trajectory_px": res_long["area_trajectory_px"],
            "area_trajectory_mm2": [round(x, 2) for x in res_long["area_trajectory_mm2"]],
            "growth_percentage": round(res_long["growth_percentage"], 2),
            "mask_area_growth_pct": round(res_long["mask_area_growth_pct"], 2),
            "progression_status": res_long["progression_status"],
            "progression_probabilities": res_long["progression_probabilities"],
            "temporal_weights": [round(float(w), 4) for w in res_long.get("temporal_weights", [])],
            "figure_path": str(long_fig_path),
        }
        if export_pdf:
            pdf_path = out_dir / "longitudinal_report.pdf"
            generate_longitudinal_pdf_report(
                res_long,
                patient_label="User Multi-Timepoint MRI Sequence",
                output_path=pdf_path,
            )
            summary["longitudinal"]["pdf_report_path"] = str(pdf_path)
    elif image_path:
        res_seg = pipeline.segment_scan(image_path, mask_or_path=mask_path)
        seg_fig_path = out_dir / "seg_prediction.png"
        _save_single_seg_figure(res_seg, seg_fig_path)
        summary["mode"] = "user_single_scan"
        summary["segmentation"] = {
            "image_path": image_path,
            "tumor_area_px": res_seg["tumor_area_px"],
            "tumor_area_mm2": round(res_seg["tumor_area_mm2"], 2),
            "bounding_box": res_seg["bounding_box"],
            "mean_confidence": round(res_seg["mean_confidence"], 4),
            "max_confidence": round(res_seg["max_confidence"], 4),
            "figure_path": str(seg_fig_path),
        }
        if "gt_dice" in res_seg:
            summary["segmentation"]["gt_dice"] = round(res_seg["gt_dice"], 4)
            summary["segmentation"]["gt_iou"] = round(res_seg["gt_iou"], 4)
        if export_pdf:
            pdf_path = out_dir / "seg_report.pdf"
            generate_segmentation_pdf_report(
                res_seg,
                patient_label=Path(image_path).name,
                output_path=pdf_path,
            )
            summary["segmentation"]["pdf_report_path"] = str(pdf_path)
    else:
        # Default demo mode on held-out test split: runs both single-scan & longitudinal inference
        test_records = load_test_patient_scan(
            index=patient_idx,
            splits_path=PROJECT_ROOT / cfg["data"]["splits_file"],
            tumor_only=True,
        )
        sample_rec = test_records
        res_seg = pipeline.segment_scan(
            sample_rec["image_path"], mask_or_path=sample_rec["mask_path"]
        )
        seg_fig_path = out_dir / "seg_prediction.png"
        _save_single_seg_figure(
            res_seg,
            seg_fig_path,
            title=f"Test Patient {sample_rec['patient_id']} (Slice {sample_rec['slice_idx']})",
        )

        seq_case = load_test_longitudinal_sequence(
            idx=patient_idx,
            split="test",
            seq_len=int(cfg["data"]["seq_len"]),
            img_size=int(cfg["data"]["img_size"]),
            splits_path=PROJECT_ROOT / cfg["data"]["splits_file"],
        )
        res_long = pipeline.predict_longitudinal_growth(
            seq_case["scan_list"],
            gt_future_mask=seq_case["target_mask"],
            gt_growth_label=seq_case["gt_growth_label"],
            gt_growth_rate=seq_case["gt_growth_rate"],
        )
        long_fig_path = out_dir / "longitudinal_prediction.png"
        meta = seq_case["metadata"]
        _save_longitudinal_figure(
            res_long,
            long_fig_path,
            title=(
                f"Test Trajectory: {meta['patient_id']} Slice {meta['slice_idx']} "
                f"(GT: {seq_case['gt_progression_status']})"
            ),
        )

        summary["mode"] = "test_split_sample"
        summary["single_scan"] = {
            "patient_id": sample_rec["patient_id"],
            "slice_idx": sample_rec["slice_idx"],
            "tumor_area_px": res_seg["tumor_area_px"],
            "tumor_area_mm2": round(res_seg["tumor_area_mm2"], 2),
            "bounding_box": res_seg["bounding_box"],
            "mean_confidence": round(res_seg["mean_confidence"], 4),
            "gt_dice": round(res_seg.get("gt_dice", 0.0), 4),
            "gt_iou": round(res_seg.get("gt_iou", 0.0), 4),
            "figure_path": str(seg_fig_path),
        }
        summary["longitudinal"] = {
            "patient_id": meta["patient_id"],
            "slice_idx": meta["slice_idx"],
            "timepoint_labels": res_long["timepoint_labels"],
            "area_trajectory_px": res_long["area_trajectory_px"],
            "area_trajectory_mm2": [round(x, 2) for x in res_long["area_trajectory_mm2"]],
            "growth_percentage": round(res_long["growth_percentage"], 2),
            "progression_status": res_long["progression_status"],
            "progression_probabilities": res_long["progression_probabilities"],
            "temporal_weights": [round(float(w), 4) for w in res_long.get("temporal_weights", [])],
            "gt_progression_status": res_long.get("gt_progression_status"),
            "gt_growth_percentage": round(res_long.get("gt_growth_percentage", 0.0), 2),
            "gt_future_dice": round(res_long.get("gt_future_dice", 0.0), 4),
            "figure_path": str(long_fig_path),
        }
        if export_pdf:
            seg_pdf = out_dir / "seg_report.pdf"
            long_pdf = out_dir / "longitudinal_report.pdf"
            generate_segmentation_pdf_report(
                res_seg,
                patient_label=f"{sample_rec['patient_id']} (Slice {sample_rec['slice_idx']})",
                output_path=seg_pdf,
            )
            generate_longitudinal_pdf_report(
                res_long,
                patient_label=f"{meta['patient_id']} (Slice {meta['slice_idx']})",
                output_path=long_pdf,
            )
            summary["single_scan"]["pdf_report_path"] = str(seg_pdf)
            summary["longitudinal"]["pdf_report_path"] = str(long_pdf)

    json_path = out_dir / "prediction_summary.json"
    json_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Enhanced Longitudinal Brain Tumor MRI Segmentation & Growth Prediction CLI"
    )
    parser.add_argument(
        "--mode",
        type=str,
        required=True,
        choices=["preprocess", "train", "evaluate", "predict", "all"],
        help="Pipeline stage to execute.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--stage",
        type=str,
        default="all",
        choices=["seg", "growth", "all"],
        help="Training stage when --mode train or all.",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Optional epoch override.")
    parser.add_argument("--batch-size", type=int, default=None, help="Optional batch size override.")
    parser.add_argument("--image", type=str, default=None, help="Single MRI image path for prediction.")
    parser.add_argument("--mask", type=str, default=None, help="Optional ground-truth mask path.")
    parser.add_argument(
        "--scans",
        type=str,
        nargs="+",
        default=None,
        help="2 or more sequential MRI paths [T0 T1 T2 ...] for longitudinal prediction.",
    )
    parser.add_argument(
        "--patient-idx",
        type=int,
        default=2,
        help="Test patient sample index when running --mode predict without --image/--scans.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/predictions",
        help="Directory for saving prediction PNGs and JSON.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        choices=["mps", "cuda", "cpu"],
        help="Compute device override.",
    )
    parser.add_argument(
        "--export-pdf",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Export clinical PDF report(s) alongside PNG/JSON predictions.",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    cfg = load_config(args.config)

    if args.mode == "preprocess":
        run_preprocess(cfg)
    elif args.mode == "train":
        run_train(cfg, stage=args.stage, epochs=args.epochs, batch_size=args.batch_size)
    elif args.mode == "evaluate":
        run_evaluation(args.config)
    elif args.mode == "predict":
        run_predict(
            cfg,
            image_path=args.image,
            mask_path=args.mask,
            scan_paths=args.scans,
            patient_idx=args.patient_idx,
            output_dir=args.output_dir,
            device=args.device,
            export_pdf=args.export_pdf,
        )
    elif args.mode == "all":
        run_preprocess(cfg)
        run_train(cfg, stage=args.stage, epochs=args.epochs, batch_size=args.batch_size)
        run_evaluation(args.config)
        run_predict(
            cfg,
            patient_idx=args.patient_idx,
            output_dir=args.output_dir,
            device=args.device,
            export_pdf=args.export_pdf,
        )


if __name__ == "__main__":
    main()
