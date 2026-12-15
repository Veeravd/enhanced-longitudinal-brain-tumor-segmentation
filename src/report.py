"""Clinical PDF report generation (fpdf2) for MRI segmentation and longitudinal growth."""

from __future__ import annotations

import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from fpdf import FPDF


def _safe_text(text: Any) -> str:
    """Convert arbitrary text to latin-1 safe string for built-in PDF core fonts."""
    s = str(text)
    s = s.replace("—", "-").replace("–", "-").replace("→", "->").replace("≥", ">=")
    return s.encode("latin-1", errors="replace").decode("latin-1")


def _save_panel_png(arr: np.ndarray, out_path: Path) -> None:
    """Save a 2D grayscale or 3D RGB uint8 numpy image as PNG."""
    img = np.asarray(arr)
    if img.dtype != np.uint8:
        if img.max() <= 1.0:
            img = (np.clip(img, 0.0, 1.0) * 255.0).round().astype(np.uint8)
        else:
            img = np.clip(img, 0, 255).round().astype(np.uint8)
    if img.ndim == 2:
        bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.ndim == 3 and img.shape[2] == 3:
        bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    else:
        raise ValueError(f"Unsupported image shape for PDF embedding: {img.shape}")
    cv2.imwrite(str(out_path), bgr)


def _save_trajectory_chart_png(growth_result: Dict[str, Any], out_path: Path) -> None:
    labels = growth_result["timepoint_labels"]
    areas_px = growth_result["area_trajectory_px"]
    areas_mm2 = growth_result["area_trajectory_mm2"]
    x = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(7.2, 3.0), dpi=150)
    ax.plot(
        x[:-1],
        areas_mm2[:-1],
        marker="o",
        linewidth=2.2,
        color="#1d4ed8",
        label="Observed Tumor Area (mm^2)",
    )
    ax.plot(
        x[-2:],
        areas_mm2[-2:],
        marker="D",
        linewidth=2.2,
        linestyle="--",
        color="#dc2626",
        label="Predicted Future Area (mm^2)",
    )
    ax.fill_between(x, areas_mm2, alpha=0.10, color="#3b82f6")

    for xi, mm2, px in zip(x, areas_mm2, areas_px):
        ax.annotate(
            f"{mm2:.1f} mm^2\n({px} px)",
            (xi, mm2),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=8,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Estimated Area (mm^2)", fontsize=9)
    ax.set_ylim(0, max(areas_mm2) * 1.30 + 5.0)
    ax.set_title(
        f"Tumor Burden Trajectory | Status: {growth_result['progression_status']} "
        f"({growth_result['growth_percentage']:+.1f}%)",
        fontsize=10,
        fontweight="bold",
    )
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


class _ClinicalPDF(FPDF):
    def __init__(self, report_title: str) -> None:
        super().__init__(orientation="P", unit="mm", format="A4")
        self.report_title = report_title
        self.set_auto_page_break(auto=True, margin=16)

    def header(self) -> None:
        self.set_fill_color(15, 29, 48)
        self.rect(0, 0, 210, 20, style="F")
        self.set_xy(12, 5)
        self.set_font("Helvetica", "B", 13)
        self.set_text_color(240, 246, 252)
        self.cell(0, 6, _safe_text(self.report_title), new_x="LMARGIN", new_y="NEXT")
        self.set_x(12)
        self.set_font("Helvetica", "", 8.5)
        self.set_text_color(160, 190, 220)
        self.cell(
            0,
            4.5,
            _safe_text(
                "NeuroTrack AI | OpenCV + Hybrid CNN-Transformer + ConvLSTM Longitudinal Analysis"
            ),
        )
        self.set_y(24)

    def footer(self) -> None:
        self.set_y(-13)
        self.set_font("Helvetica", "I", 7.5)
        self.set_text_color(110, 120, 135)
        self.cell(
            0,
            5,
            _safe_text(
                f"Research Decision-Support Prototype - Not for Standalone Clinical Diagnosis | Page {self.page_no()}"
            ),
            align="C",
        )


def _add_section_title(pdf: FPDF, title: str) -> None:
    pdf.set_font("Helvetica", "B", 11)
    pdf.set_text_color(20, 45, 78)
    pdf.cell(0, 7, _safe_text(title), new_x="LMARGIN", new_y="NEXT")
    pdf.set_draw_color(190, 205, 225)
    pdf.line(12, pdf.get_y(), 198, pdf.get_y())
    pdf.ln(2.5)


def _add_kv_table(pdf: FPDF, rows: List[Tuple[str, str]]) -> None:
    pdf.set_font("Helvetica", "", 9)
    col_w1 = 68
    col_w2 = 118
    for idx, (k, v) in enumerate(rows):
        if idx % 2 == 0:
            pdf.set_fill_color(242, 246, 252)
        else:
            pdf.set_fill_color(255, 255, 255)
        pdf.set_text_color(45, 55, 72)
        pdf.set_font("Helvetica", "B", 9)
        pdf.cell(col_w1, 6.5, _safe_text(f"  {k}"), border=1, fill=True)
        pdf.set_font("Helvetica", "", 9)
        pdf.set_text_color(15, 23, 42)
        pdf.cell(col_w2, 6.5, _safe_text(f"  {v}"), border=1, fill=True, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)


def _add_image_grid(
    pdf: FPDF,
    items: List[Tuple[str, Path]],
    cols: int = 3,
    panel_w: float = 58.0,
    panel_h: float = 52.0,
    gap: float = 5.0,
) -> None:
    start_x = 12.0
    for idx in range(0, len(items), cols):
        chunk = items[idx : idx + cols]
        if pdf.get_y() + panel_h + 12 > 275:
            pdf.add_page()
        y0 = pdf.get_y()
        for c_i, (caption, img_path) in enumerate(chunk):
            x = start_x + c_i * (panel_w + gap)
            pdf.image(str(img_path), x=x, y=y0, w=panel_w, h=panel_h)
            pdf.set_xy(x, y0 + panel_h + 1.0)
            pdf.set_font("Helvetica", "B", 8)
            pdf.set_text_color(50, 65, 85)
            pdf.cell(panel_w, 4.5, _safe_text(caption), align="C")
        pdf.set_y(y0 + panel_h + 8.0)


def _add_disclaimer_box(pdf: FPDF) -> None:
    if pdf.get_y() > 250:
        pdf.add_page()
    pdf.ln(2)
    pdf.set_fill_color(254, 243, 199)
    pdf.set_draw_color(217, 119, 6)
    pdf.set_text_color(120, 53, 15)
    pdf.set_font("Helvetica", "B", 8.5)
    y0 = pdf.get_y()
    pdf.rect(12, y0, 186, 17, style="DF")
    pdf.set_xy(15, y0 + 2)
    pdf.cell(0, 4.5, _safe_text("CLINICAL & RESEARCH DISCLAIMER"), new_x="LMARGIN", new_y="NEXT")
    pdf.set_x(15)
    pdf.set_font("Helvetica", "", 8)
    pdf.multi_cell(
        180,
        3.8,
        _safe_text(
            "This report is generated by a research deep-learning prototype trained on TCGA-LGG MRI data. "
            "Physical mm^2 areas are estimated from 2D pixel spacing assumptions. Outputs are for academic "
            "and research evaluation only and must not be used for standalone clinical diagnosis or treatment decisions."
        ),
    )


def generate_segmentation_pdf_report(
    seg_result: Dict[str, Any],
    patient_label: str = "Held-Out Test Scan",
    output_path: Optional[Union[str, Path]] = None,
) -> bytes:
    """Generate a clinical PDF report for single-scan MRI tumor segmentation + XAI."""
    pdf = _ClinicalPDF("NeuroTrack AI - Single-Scan MRI Segmentation Report")
    pdf.set_margins(12, 24, 12)
    pdf.add_page()

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    _add_section_title(pdf, "1. Scan Metadata & Quantitative Segmentation Summary")

    bbox_str = str(seg_result.get("bounding_box")) if seg_result.get("bounding_box") else "None"
    rows: List[Tuple[str, str]] = [
        ("Patient / Scan ID", patient_label),
        ("Report Generated", timestamp),
        ("Detection Status", "Tumor Detected" if seg_result.get("has_tumor") else "No Tumor Detected"),
        (
            "Segmented Tumor Area",
            f"{seg_result.get('tumor_area_px', 0)} px  ({seg_result.get('tumor_area_mm2', 0.0):.2f} mm^2 est.)",
        ),
        ("Tumor Bounding Box (x1,y1,x2,y2)", bbox_str),
        ("Brain ROI BBox (orig px)", str(seg_result.get("roi_bbox", "N/A"))),
        (
            "Model Confidence (Mean / Max)",
            f"{seg_result.get('mean_confidence', 0.0) * 100:.1f}% / {seg_result.get('max_confidence', 0.0) * 100:.1f}%",
        ),
        ("Segmentation Threshold", f"{seg_result.get('threshold', 0.5):.2f}"),
    ]

    if "gt_dice" in seg_result:
        rows.extend(
            [
                ("Ground-Truth Tumor Area", f"{seg_result.get('gt_area_px', 0)} px"),
                ("Live Ground-Truth Dice", f"{seg_result['gt_dice']:.4f}"),
                ("Live Ground-Truth IoU", f"{seg_result['gt_iou']:.4f}"),
                ("Live Pixel Accuracy", f"{seg_result['gt_pixel_accuracy'] * 100:.2f}%"),
            ]
        )

    _add_kv_table(pdf, rows)

    _add_section_title(pdf, "2. Visual Diagnostics & Explainability (OpenCV + Grad-CAM + Attention)")
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp = Path(tmp_dir)
        panels: List[Tuple[str, Path]] = []
        panel_specs = [
            ("Original MRI", "raw_image"),
            ("OpenCV CLAHE ROI", "clahe_image"),
            ("Predicted Mask Overlay", "mask_overlay"),
            ("OpenCV Contour & BBox", "contour_overlay"),
            ("Grad-CAM Saliency", "gradcam_overlay"),
            ("Attention Gate Map", "attention_overlay"),
        ]
        if "agreement_overlay" in seg_result:
            panel_specs.append(("GT Agreement (G=TP,R=FP,B=FN)", "agreement_overlay"))

        for title, key in panel_specs:
            if key in seg_result and seg_result[key] is not None:
                p = tmp / f"{key}.png"
                _save_panel_png(seg_result[key], p)
                panels.append((title, p))

        _add_image_grid(pdf, panels, cols=3, panel_w=58.0, panel_h=52.0)

    _add_disclaimer_box(pdf)
    pdf_bytes = bytes(pdf.output())

    if output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_bytes(pdf_bytes)

    return pdf_bytes


def generate_longitudinal_pdf_report(
    growth_result: Dict[str, Any],
    patient_label: str = "Longitudinal Patient Trajectory",
    output_path: Optional[Union[str, Path]] = None,
) -> bytes:
    """Generate a clinical PDF report for multi-timepoint ConvLSTM growth prediction + XAI."""
    pdf = _ClinicalPDF("NeuroTrack AI - Longitudinal Tumor Growth & Prognosis Report")
    pdf.set_margins(12, 24, 12)
    pdf.add_page()

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    _add_section_title(pdf, "1. Patient Trajectory & ConvLSTM Forecast Summary")

    probs = growth_result.get("progression_probabilities", {})
    prob_str = ", ".join(f"{k}: {v * 100:.1f}%" for k, v in probs.items())
    labels = growth_result.get("timepoint_labels", [])
    areas_px = growth_result.get("area_trajectory_px", [])
    areas_mm2 = growth_result.get("area_trajectory_mm2", [])
    traj_str = " -> ".join(
        f"{lbl}: {px}px ({mm2:.1f}mm^2)" for lbl, px, mm2 in zip(labels, areas_px, areas_mm2)
    )

    rows: List[Tuple[str, str]] = [
        ("Patient / Sequence ID", patient_label),
        ("Report Generated", timestamp),
        ("Predicted Progression Status", str(growth_result.get("progression_status", "N/A"))),
        (
            "Predicted Growth Rate",
            f"{growth_result.get('growth_percentage', 0.0):+.2f}% "
            f"(Mask Delta: {growth_result.get('mask_area_growth_pct', 0.0):+.2f}%)",
        ),
        ("Progression Probabilities", prob_str),
        ("Tumor Area Trajectory", traj_str),
        (
            "Spatial Dynamics (T_last -> T_next)",
            f"Persistent: {growth_result.get('stable_px', 0)} px | "
            f"New Growth: +{growth_result.get('expansion_px', 0)} px | "
            f"Regression: -{growth_result.get('regression_px', 0)} px",
        ),
    ]

    if "temporal_weights" in growth_result and growth_result["temporal_weights"] is not None:
        tw = growth_result["temporal_weights"]
        tp_names = [tp["label"] for tp in growth_result.get("timepoints", [])]
        tw_str = ", ".join(f"{n}: {float(w) * 100:.1f}%" for n, w in zip(tp_names, tw))
        rows.append(("ConvLSTM Temporal Attention Weights", tw_str))

    if "gt_future_dice" in growth_result:
        rows.extend(
            [
                (
                    "Ground-Truth Future Comparison",
                    f"GT Status: {growth_result.get('gt_progression_status', 'N/A')} | "
                    f"GT Growth: {growth_result.get('gt_growth_percentage', 0.0):+.2f}%",
                ),
                (
                    "Future Mask Dice / IoU",
                    f"Dice: {growth_result['gt_future_dice']:.4f} | IoU: {growth_result['gt_future_iou']:.4f}",
                ),
            ]
        )

    _add_kv_table(pdf, rows)

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp = Path(tmp_dir)

        _add_section_title(pdf, "2. Multi-Timepoint Timeline, Future Forecast & Growth Diff Map")
        timeline_panels: List[Tuple[str, Path]] = []
        for idx, tp in enumerate(growth_result.get("timepoints", [])):
            p = tmp / f"tp_{idx}.png"
            _save_panel_png(tp["contour_overlay"], p)
            timeline_panels.append((f"{tp['label']} ({tp['area_px']} px)", p))

        pred_p = tmp / "pred_future.png"
        _save_panel_png(growth_result["pred_future_contour"], pred_p)
        timeline_panels.append(
            (f"{growth_result['next_label']} ({growth_result['pred_future_area_px']} px)", pred_p)
        )

        diff_p = tmp / "diff_overlay.png"
        _save_panel_png(growth_result["diff_overlay"], diff_p)
        timeline_panels.append(("Diff (G=Stay, R=Grow, B=Shrink)", diff_p))

        _add_image_grid(pdf, timeline_panels, cols=3, panel_w=58.0, panel_h=50.0)

        chart_p = tmp / "trajectory_chart.png"
        _save_trajectory_chart_png(growth_result, chart_p)
        if pdf.get_y() + 72 > 275:
            pdf.add_page()
        pdf.image(str(chart_p), x=14, y=pdf.get_y(), w=182, h=72)
        pdf.set_y(pdf.get_y() + 75)

        if "xai_overlays" in growth_result and growth_result["xai_overlays"]:
            _add_section_title(pdf, "3. Spatio-Temporal ConvLSTM Grad-CAM Saliency Across Visits")
            xai_panels: List[Tuple[str, Path]] = []
            tw = growth_result.get("temporal_weights")
            for idx, (tp, overlay) in enumerate(
                zip(growth_result["timepoints"], growth_result["xai_overlays"])
            ):
                p = tmp / f"xai_tp_{idx}.png"
                _save_panel_png(overlay, p)
                w_txt = f" (Wt {float(tw[idx]) * 100:.0f}%)" if tw is not None and idx < len(tw) else ""
                xai_panels.append((f"ConvLSTM Grad-CAM {tp['label']}{w_txt}", p))
            _add_image_grid(pdf, xai_panels, cols=3, panel_w=58.0, panel_h=50.0)

    _add_disclaimer_box(pdf)
    pdf_bytes = bytes(pdf.output())

    if output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_bytes(pdf_bytes)

    return pdf_bytes
