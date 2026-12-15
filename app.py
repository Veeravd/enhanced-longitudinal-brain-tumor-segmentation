"""Streamlit Clinical & Research Dashboard for Brain Tumor Segmentation & Longitudinal Growth."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from PIL import Image

from src.inference import (
    BrainTumorPipeline,
    list_test_longitudinal_cases,
    list_test_patient_slices,
    load_test_longitudinal_sequence,
)
from src.report import (
    generate_longitudinal_pdf_report,
    generate_segmentation_pdf_report,
)

PROJECT_ROOT = Path(__file__).resolve().parent
CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"
SPLITS_PATH = PROJECT_ROOT / "data" / "splits.json"
SEG_CKPT_PATH = PROJECT_ROOT / "checkpoints" / "best_seg_model.pt"
GROWTH_CKPT_PATH = PROJECT_ROOT / "checkpoints" / "best_growth_model.pt"
METRICS_PATH = PROJECT_ROOT / "outputs" / "metrics_summary.json"
CURVES_PATH = PROJECT_ROOT / "outputs" / "training_curves.png"
QUAL_PATH = PROJECT_ROOT / "outputs" / "qualitative_predictions.png"
ABLATION_PLOT_PATH = PROJECT_ROOT / "outputs" / "ablation_comparison.png"
CONFUSION_ROC_PATH = PROJECT_ROOT / "outputs" / "confusion_matrix_and_roc.png"
PATIENT_DICE_PATH = PROJECT_ROOT / "outputs" / "patient_dice_distribution.png"
XAI_GRID_PATH = PROJECT_ROOT / "outputs" / "xai_gradcam_examples.png"

st.set_page_config(
    page_title="NeuroTrack AI | Longitudinal Brain Tumor MRI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

CLINICAL_CSS = """
<style>
    .stApp {
        background-color: #0b111b;
        color: #e6edf3;
    }
    .clinical-header {
        background: linear-gradient(135deg, #101b2d 0%, #13293d 100%);
        border: 1px solid #1f3b5c;
        border-radius: 12px;
        padding: 18px 24px;
        margin-bottom: 18px;
    }
    .clinical-title {
        font-size: 1.75rem;
        font-weight: 700;
        color: #f0f6fc;
        margin: 0;
        letter-spacing: -0.02em;
    }
    .clinical-subtitle {
        font-size: 0.95rem;
        color: #9cb3c9;
        margin-top: 4px;
    }
    .kpi-card {
        background-color: #111b2b;
        border: 1px solid #1e2f47;
        border-radius: 10px;
        padding: 14px 16px;
        margin-bottom: 8px;
    }
    .kpi-label {
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #8ba3bd;
        margin-bottom: 4px;
    }
    .kpi-value {
        font-size: 1.45rem;
        font-weight: 700;
        color: #f0f6fc;
    }
    .kpi-sub {
        font-size: 0.8rem;
        color: #79c0ff;
        margin-top: 2px;
    }
    .status-badge {
        display: inline-block;
        padding: 6px 14px;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.92rem;
    }
    .status-progressing {
        background-color: rgba(248, 81, 73, 0.16);
        border: 1px solid #f85149;
        color: #ff7b72;
    }
    .status-stable {
        background-color: rgba(63, 185, 80, 0.16);
        border: 1px solid #3fb950;
        color: #56d364;
    }
    .status-regressing {
        background-color: rgba(56, 139, 253, 0.18);
        border: 1px solid #388bfd;
        color: #79c0ff;
    }
    .legend-pill {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 6px;
        font-size: 0.8rem;
        margin-right: 8px;
        background-color: #162235;
        border: 1px solid #263954;
    }
</style>
"""
st.markdown(CLINICAL_CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading Hybrid CNN-Transformer & ConvLSTM models...")
def load_pipeline(pixel_spacing_mm: float = 0.85) -> BrainTumorPipeline:
    return BrainTumorPipeline(
        seg_checkpoint=SEG_CKPT_PATH,
        growth_checkpoint=GROWTH_CKPT_PATH,
        config_path=CONFIG_PATH,
        pixel_spacing_mm=pixel_spacing_mm,
    )


def _load_uploaded_input(uploaded_file: Any) -> tuple[Any, Optional[Path]]:
    """Convert Streamlit UploadedFile into an Image or temp file path (for NIfTI/TIF)."""
    name_lower = uploaded_file.name.lower()
    if name_lower.endswith(".nii.gz"):
        suffix = ".nii.gz"
    else:
        suffix = Path(uploaded_file.name).suffix or ".png"

    if suffix in {".nii", ".nii.gz", ".tif", ".tiff"}:
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
        tmp.write(uploaded_file.getvalue())
        tmp.flush()
        tmp.close()
        return tmp.name, Path(tmp.name)

    img = Image.open(uploaded_file)
    return img, None


def _kpi_card(label: str, value: str, sub: str = "") -> str:
    sub_html = f'<div class="kpi-sub">{sub}</div>' if sub else ""
    return (
        f'<div class="kpi-card">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f"{sub_html}</div>"
    )


def _plot_area_trajectory(res: Dict[str, Any]) -> plt.Figure:
    labels = res["timepoint_labels"]
    areas_px = res["area_trajectory_px"]
    areas_mm2 = res["area_trajectory_mm2"]
    x = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(6.8, 3.6), facecolor="#111b2b")
    ax.set_facecolor("#0d1522")

    ax.plot(
        x[:-1],
        areas_mm2[:-1],
        marker="o",
        markersize=8,
        linewidth=2.6,
        color="#38bdf8",
        label="Observed Tumor Area (mm²)",
    )
    ax.plot(
        x[-2:],
        areas_mm2[-2:],
        marker="D",
        markersize=8,
        linewidth=2.6,
        linestyle="--",
        color="#fb7185",
        label="ConvLSTM Forecast (mm²)",
    )
    ax.fill_between(x, areas_mm2, alpha=0.12, color="#38bdf8")

    for xi, mm2, px in zip(x, areas_mm2, areas_px):
        ax.annotate(
            f"{mm2:.1f} mm²\n({px} px)",
            (xi, mm2),
            textcoords="offset points",
            xytext=(0, 10),
            ha="center",
            fontsize=8.2,
            color="#e6edf3",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, color="#cbd5e1", fontsize=9.5)
    ax.tick_params(axis="y", colors="#94a3b8")
    ax.set_ylabel("Estimated Area (mm²)", color="#cbd5e1", fontsize=9.5)
    ax.set_ylim(0, max(areas_mm2) * 1.28 + 5.0)
    ax.set_title(
        f"Longitudinal Tumor Burden Trajectory ({res['growth_percentage']:+.1f}% Predicted)",
        color="#f8fafc",
        fontsize=10.5,
        fontweight="bold",
        pad=10,
    )
    ax.grid(color="#1e293b", linestyle="-", linewidth=0.8)
    for spine in ax.spines.values():
        spine.set_color("#263954")
    ax.legend(
        facecolor="#111b2b",
        edgecolor="#263954",
        labelcolor="#e2e8f0",
        fontsize=8.5,
        loc="upper left",
    )
    fig.tight_layout()
    return fig


def _render_header() -> None:
    st.markdown(
        """
        <div class="clinical-header">
            <div class="clinical-title">🧠 NeuroTrack AI — Longitudinal Brain Tumor MRI Workbench</div>
            <div class="clinical-subtitle">
                OpenCV Preprocessing • Hybrid CNN-Transformer Segmentation • ConvLSTM Spatio-Temporal Growth Prediction
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_sidebar(pipeline: Optional[BrainTumorPipeline]) -> Dict[str, Any]:
    with st.sidebar:
        st.header("Clinical Controls")
        pixel_spacing = st.slider(
            "Estimated Pixel Spacing (mm/px)",
            min_value=0.50,
            max_value=1.20,
            value=0.85,
            step=0.05,
            help=(
                "2D TCGA-LGG TIF slices lack DICOM PixelSpacing metadata; "
                "used to estimate physical tumor area in mm²."
            ),
        )
        default_seg_th = pipeline.seg_threshold if pipeline else 0.50
        default_growth_th = pipeline.growth_threshold if pipeline else 0.50
        seg_threshold = st.slider(
            "Segmentation Mask Threshold",
            min_value=0.20,
            max_value=0.80,
            value=float(round(default_seg_th, 2)),
            step=0.05,
        )
        growth_threshold = st.slider(
            "Future Growth Mask Threshold",
            min_value=0.20,
            max_value=0.80,
            value=float(round(default_growth_th, 2)),
            step=0.05,
        )
        crop_roi = st.checkbox("Auto OpenCV Brain ROI Crop", value=True)

        st.divider()
        st.subheader("System Diagnostics")
        if pipeline is not None:
            st.success(f"Compute Device: `{pipeline.device}`")
            st.caption(
                f"Seg Checkpoint: `{SEG_CKPT_PATH.name}` (epoch {pipeline.seg_meta.get('epoch', '?')})\n\n"
                f"Growth Checkpoint: `{GROWTH_CKPT_PATH.name}` (epoch {pipeline.growth_meta.get('epoch', '?')})"
            )
        else:
            st.warning("Model checkpoints not found yet. Run training first.")

        st.divider()
        st.caption(
            "Research decision-support prototype anchored on held-out TCGA-LGG MRI scans. "
            "Not intended for standalone clinical diagnosis."
        )

    return {
        "pixel_spacing": pixel_spacing,
        "seg_threshold": seg_threshold,
        "growth_threshold": growth_threshold,
        "crop_roi": crop_roi,
    }


def _render_tab1_segmentation(pipeline: BrainTumorPipeline, opts: Dict[str, Any]) -> None:
    st.subheader("Single-Scan Hybrid CNN-Transformer Segmentation")

    col_src, col_cfg = st.columns([1.2, 2.8])
    with col_src:
        source_mode = st.radio(
            "Scan Source",
            ["Held-Out Test Patient (TCGA-LGG)", "Upload MRI Scan"],
            key="tab1_source",
        )

    tmp_paths: List[Path] = []
    scan_input: Any = None
    gt_input: Any = None
    scan_label = ""

    if source_mode == "Held-Out Test Patient (TCGA-LGG)":
        if not SPLITS_PATH.exists():
            st.error("`data/splits.json` not found. Run `python run_pipeline.py --mode preprocess`.")
            return
        with col_cfg:
            c1, c2, c3 = st.columns([1.5, 1.8, 1.0])
            tumor_only = c3.checkbox("Tumor slices only", value=True, key="tab1_tumor_only")
            records = list_test_patient_slices(splits_path=SPLITS_PATH, tumor_only=tumor_only)
            if not records:
                st.warning("No matching slices found in test split.")
                return
            patients = sorted({r["patient_id"] for r in records})
            sel_patient = c1.selectbox("Test Patient ID", patients, key="tab1_patient")
            p_slices = [r for r in records if r["patient_id"] == sel_patient]
            slice_opts = [
                f"Slice {r['slice_idx']} (GT area: {r['tumor_area_px']} px)"
                for r in p_slices
            ]
            default_slice_pos = int(
                np.argmax([r["tumor_area_px"] for r in p_slices])
            )
            sel_idx = c2.selectbox(
                "Axial Slice",
                range(len(p_slices)),
                index=default_slice_pos,
                format_func=lambda i: slice_opts[i],
                key="tab1_slice",
            )
            chosen = p_slices[sel_idx]
            scan_input = chosen["image_path"]
            gt_input = chosen["mask_path"]
            scan_label = f"{chosen['patient_id']} • Slice {chosen['slice_idx']}"
    else:
        with col_cfg:
            u1, u2 = st.columns(2)
            up_img = u1.file_uploader(
                "Upload Brain MRI (.tif, .png, .jpg, .nii, .nii.gz)",
                type=["tif", "tiff", "png", "jpg", "jpeg", "nii", "gz"],
                key="tab1_up_img",
            )
            up_mask = u2.file_uploader(
                "Optional Ground Truth Mask (for live Dice & IoU)",
                type=["tif", "tiff", "png", "jpg", "jpeg", "nii", "gz"],
                key="tab1_up_mask",
            )
            if up_img is None:
                st.info("Upload an MRI slice above, or switch to **Held-Out Test Patient**.")
                return
            scan_input, tmp_i = _load_uploaded_input(up_img)
            if tmp_i is not None:
                tmp_paths.append(tmp_i)
            scan_label = up_img.name
            if up_mask is not None:
                gt_input, tmp_m = _load_uploaded_input(up_mask)
                if tmp_m is not None:
                    tmp_paths.append(tmp_m)

    try:
        res = pipeline.segment_scan(
            scan_input,
            mask_or_path=gt_input,
            crop_roi=opts["crop_roi"],
            threshold=opts["seg_threshold"],
            pixel_spacing_mm=opts["pixel_spacing"],
        )
    finally:
        for tp in tmp_paths:
            tp.unlink(missing_ok=True)

    st.caption(f"Active Scan: **{scan_label}** | Threshold: `{res['threshold']:.2f}`")

    v1, v2, v3, v4 = st.columns(4)
    v1.image(res["raw_image"], caption="1. Original MRI Slice", width="stretch")
    v2.image(res["clahe_image"], caption="2. OpenCV CLAHE Enhanced ROI", width="stretch")
    v3.image(res["mask_overlay"], caption="3. Predicted Tumor Mask Overlay", width="stretch")
    v4.image(res["contour_overlay"], caption="4. OpenCV Contour & BBox", width="stretch")

    k1, k2, k3, k4 = st.columns(4)
    det_text = "Tumor Detected" if res["has_tumor"] else "No Tumor"
    k1.markdown(
        _kpi_card(
            "Detection & Confidence",
            det_text,
            f"Mean conf: {res['mean_confidence'] * 100:.1f}% • Max: {res['max_confidence'] * 100:.1f}%",
        ),
        unsafe_allow_html=True,
    )
    k2.markdown(
        _kpi_card(
            "Segmented Tumor Area",
            f"{res['tumor_area_mm2']:.1f} mm²",
            f"{res['tumor_area_px']} px (@ {opts['pixel_spacing']:.2f} mm/px)",
        ),
        unsafe_allow_html=True,
    )
    bbox_str = str(res["bounding_box"]) if res["bounding_box"] is not None else "None"
    k3.markdown(
        _kpi_card(
            "Tumor Bounding Box",
            bbox_str,
            f"Brain ROI: {res['roi_bbox']}",
        ),
        unsafe_allow_html=True,
    )
    if "gt_dice" in res:
        k4.markdown(
            _kpi_card(
                "Live Ground-Truth Match",
                f"Dice {res['gt_dice']:.3f}",
                f"IoU {res['gt_iou']:.3f} • Pixel Acc {res['gt_pixel_accuracy'] * 100:.1f}%",
            ),
            unsafe_allow_html=True,
        )
        with st.expander("Ground-Truth vs. Prediction Agreement Map (Green=TP, Red=FP, Blue=FN)", expanded=False):
            g1, g2, g3 = st.columns([1, 1, 1.4])
            g1.image(
                (res["gt_mask"] * 255).astype(np.uint8),
                caption=f"Ground Truth Mask ({res['gt_area_px']} px)",
                width="stretch",
            )
            g2.image(res["agreement_overlay"], caption="TP / FP / FN Agreement", width="stretch")
            g3.markdown(
                f"- **Dice Coefficient:** `{res['gt_dice']:.4f}`\n"
                f"- **IoU (Jaccard):** `{res['gt_iou']:.4f}`\n"
                f"- **Pixel Accuracy:** `{res['gt_pixel_accuracy'] * 100:.2f}%`\n"
                f"- **GT Area:** `{res['gt_area_px']} px` vs **Predicted:** `{res['tumor_area_px']} px`"
            )
    else:
        k4.markdown(
            _kpi_card(
                "Ground Truth",
                "Not Provided",
                "Upload optional GT mask for live Dice/IoU",
            ),
            unsafe_allow_html=True,
        )

    if "gradcam_overlay" in res and "attention_overlay" in res:
        st.markdown("#### Explainable AI (XAI): Grad-CAM & Attention Gate Saliency")
        x1, x2, x3 = st.columns([1.0, 1.0, 1.2])
        x1.image(
            res["gradcam_overlay"],
            caption="Decoder Grad-CAM Saliency (JET)",
            width="stretch",
        )
        x2.image(
            res["attention_overlay"],
            caption="Attention Gate Spatial Focus (INFERNO)",
            width="stretch",
        )
        with x3:
            st.markdown(
                """
                **Interpretability Notes:**
                - **Grad-CAM** highlights the spatial activations in `HybridCNNTransformerUNet`'s decoder that most strongly drive the foreground tumor prediction.
                - **Attention Gate Map** aggregates multi-scale skip-connection gating weights (`dec1–dec3`), confirming suppression of background cortex/skull artifacts.
                """
            )
            seg_pdf_bytes = generate_segmentation_pdf_report(res, patient_label=scan_label)
            safe_stem = scan_label.replace(" ", "_").replace("•", "").replace("/", "_")
            st.download_button(
                label="📄 Download Clinical Segmentation PDF Report",
                data=seg_pdf_bytes,
                file_name=f"segmentation_report_{safe_stem}.pdf",
                mime="application/pdf",
                key="tab1_pdf_dl",
            )


def _render_tab2_longitudinal(pipeline: BrainTumorPipeline, opts: Dict[str, Any]) -> None:
    st.subheader("Longitudinal Spatio-Temporal Growth Prediction (ConvLSTM)")

    col_src, col_cfg = st.columns([1.2, 2.8])
    with col_src:
        source_mode = st.radio(
            "Trajectory Source",
            ["Held-Out Test Patient Trajectory", "Upload Multi-Timepoint Scans (T0, T1, T2+)"],
            key="tab2_source",
        )

    tmp_paths: List[Path] = []
    res: Optional[Dict[str, Any]] = None
    case_meta: Optional[Dict[str, Any]] = None

    if source_mode == "Held-Out Test Patient Trajectory":
        if not SPLITS_PATH.exists():
            st.error("`data/splits.json` not found.")
            return
        cases = list_test_longitudinal_cases(
            split="test", seq_len=pipeline.seq_len, splits_path=SPLITS_PATH
        )
        if not cases:
            st.warning("No longitudinal test cases available.")
            return
        with col_cfg:
            default_case_idx = 2 if len(cases) > 2 else 0
            sel_case_idx = st.selectbox(
                "Select Held-Out Test Patient Sequence",
                range(len(cases)),
                index=default_case_idx,
                format_func=lambda i: (
                    f"Case #{cases[i]['index']:03d} | {cases[i]['patient_id']} "
                    f"(Slice {cases[i]['slice_idx']}) — Ref Trajectory: {cases[i]['expected_trajectory']}"
                ),
                key="tab2_case",
            )
        seq_case = load_test_longitudinal_sequence(
            idx=sel_case_idx,
            split="test",
            seq_len=pipeline.seq_len,
            img_size=pipeline.img_size,
            splits_path=SPLITS_PATH,
        )
        case_meta = seq_case
        res = pipeline.predict_longitudinal_growth(
            seq_case["scan_list"],
            crop_roi=opts["crop_roi"],
            seg_threshold=opts["seg_threshold"],
            growth_threshold=opts["growth_threshold"],
            pixel_spacing_mm=opts["pixel_spacing"],
            gt_future_mask=seq_case["target_mask"],
            gt_growth_label=seq_case["gt_growth_label"],
            gt_growth_rate=seq_case["gt_growth_rate"],
        )
        st.caption(
            f"Patient: **{seq_case['metadata']['patient_id']}** • "
            f"Slice `{seq_case['metadata']['slice_idx']}` • "
            "Note: Multi-timepoint sequence physically modeled from held-out TCGA-LGG patient slice."
        )
    else:
        with col_cfg:
            uploads = st.file_uploader(
                "Upload 2 or more chronological MRI scans (T0, T1, T2, ...)",
                type=["tif", "tiff", "png", "jpg", "jpeg", "nii", "gz"],
                accept_multiple_files=True,
                key="tab2_uploads",
            )
        if not uploads or len(uploads) < 2:
            st.info(
                "Upload **at least 2** sequential MRI scans (e.g., T0, T1, T2) in chronological order, "
                "or select **Held-Out Test Patient Trajectory**."
            )
            return

        scan_inputs = []
        tp_labels = []
        try:
            for i, up in enumerate(uploads):
                inp, tmp_p = _load_uploaded_input(up)
                if tmp_p is not None:
                    tmp_paths.append(tmp_p)
                scan_inputs.append(inp)
                tp_labels.append(f"T{i} ({up.name[:16]})")
            res = pipeline.predict_longitudinal_growth(
                scan_inputs,
                timepoint_labels=tp_labels,
                crop_roi=opts["crop_roi"],
                seg_threshold=opts["seg_threshold"],
                growth_threshold=opts["growth_threshold"],
                pixel_spacing_mm=opts["pixel_spacing"],
            )
        finally:
            for tp in tmp_paths:
                tp.unlink(missing_ok=True)

    assert res is not None

    # Progression Alert & Top KPIs
    status = res["progression_status"]
    badge_cls = {
        "Progressing": "status-progressing",
        "Stable": "status-stable",
        "Regressing": "status-regressing",
    }.get(status, "status-stable")

    if status == "Progressing":
        st.error(
            f"**Progression Alert:** ConvLSTM predicts **PROGRESSING** tumor trajectory "
            f"({res['growth_percentage']:+.1f}% predicted change, +{res['expansion_px']} px new expansion zone)."
        )
    elif status == "Regressing":
        st.info(
            f"**Treatment Response / Regression:** ConvLSTM predicts **REGRESSING** trajectory "
            f"({res['growth_percentage']:+.1f}% predicted change, -{res['regression_px']} px regression zone)."
        )
    else:
        st.success(
            f"**Stable Disease:** ConvLSTM predicts **STABLE** tumor burden "
            f"({res['growth_percentage']:+.1f}% predicted change)."
        )

    st.markdown("#### Observed Multi-Timepoint Timeline & Future Prediction")
    tps = res["timepoints"]
    strip_cols = st.columns(len(tps) + 2)
    for i, tp in enumerate(tps):
        strip_cols[i].image(
            tp["contour_overlay"],
            caption=f"{tp['label']} • {tp['area_mm2']:.1f} mm² ({tp['area_px']} px)",
            width="stretch",
        )
    strip_cols[len(tps)].image(
        res["pred_future_contour"],
        caption=f"{res['next_label']} • {res['pred_future_area_mm2']:.1f} mm² ({res['pred_future_area_px']} px)",
        width="stretch",
    )
    strip_cols[len(tps) + 1].image(
        res["diff_overlay"],
        caption="Expansion / Regression Diff Map",
        width="stretch",
    )

    st.markdown(
        '<span class="legend-pill">🟢 Green: Stable / Persistent</span>'
        '<span class="legend-pill">🔴 Red: New Growth / Expansion</span>'
        '<span class="legend-pill">🔵 Blue: Regression / Shrinkage</span>',
        unsafe_allow_html=True,
    )
    st.write("")

    chart_col, stats_col = st.columns([1.45, 1.0])
    with chart_col:
        fig = _plot_area_trajectory(res)
        st.pyplot(fig, width="stretch")
        plt.close(fig)

    with stats_col:
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-label">Predicted Progression Status</div>'
            f'<span class="status-badge {badge_cls}">{status}</span>'
            f'<div class="kpi-sub" style="margin-top:8px;">'
            f'Predicted Rate: {res["growth_percentage"]:+.1f}% • '
            f'Mask Area Change: {res["mask_area_growth_pct"]:+.1f}%</div></div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            _kpi_card(
                "Spatial Dynamics Breakdown",
                f"+{res['expansion_px']} / -{res['regression_px']} px",
                f"Persistent core: {res['stable_px']} px",
            ),
            unsafe_allow_html=True,
        )
        st.markdown("**Progression Class Probabilities**")
        for cls_name, prob in res["progression_probabilities"].items():
            st.progress(min(max(float(prob), 0.0), 1.0), text=f"{cls_name}: {prob * 100:.1f}%")

    if case_meta is not None and "gt_future_dice" in res:
        with st.expander("Held-Out Ground-Truth Future Comparison", expanded=True):
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("GT Future Mask Dice", f"{res['gt_future_dice']:.4f}")
            c2.metric("GT Future Mask IoU", f"{res['gt_future_iou']:.4f}")
            c3.metric("GT Trajectory Status", str(res.get("gt_progression_status", "N/A")))
            c4.metric("GT Growth Rate", f"{res.get('gt_growth_percentage', 0.0):+.1f}%")

    if "xai_overlays" in res and res["xai_overlays"]:
        st.markdown("#### Temporal ConvLSTM Grad-CAM Saliency & Visit Contribution Weights")
        tw = res.get("temporal_weights")
        xai_cols = st.columns(len(res["xai_overlays"]) + 1)
        for i, (tp, overlay) in enumerate(zip(tps, res["xai_overlays"])):
            wt_txt = f" (Contribution: {float(tw[i]) * 100:.1f}%)" if tw is not None and i < len(tw) else ""
            xai_cols[i].image(
                overlay,
                caption=f"ConvLSTM Grad-CAM {tp['label']}{wt_txt}",
                width="stretch",
            )
        with xai_cols[-1]:
            st.markdown("**Temporal Saliency Weights**")
            if tw is not None:
                for tp, w in zip(tps, tw):
                    st.progress(
                        min(max(float(w), 0.0), 1.0),
                        text=f"{tp['label']}: {float(w) * 100:.1f}%",
                    )
            pt_label = (
                f"{case_meta['metadata']['patient_id']} Slice {case_meta['metadata']['slice_idx']}"
                if case_meta is not None
                else "Uploaded Multi-Timepoint Sequence"
            )
            long_pdf_bytes = generate_longitudinal_pdf_report(res, patient_label=pt_label)
            st.download_button(
                label="📄 Download Longitudinal Prognosis PDF Report",
                data=long_pdf_bytes,
                file_name="longitudinal_growth_report.pdf",
                mime="application/pdf",
                key="tab2_pdf_dl",
            )


def _render_tab3_evaluation() -> None:
    st.subheader("Model Evaluation & Architecture Overview")

    if METRICS_PATH.exists():
        metrics = json.loads(METRICS_PATH.read_text())
        seg = metrics.get("segmentation", {})
        overall = seg.get("overall_slices", {})
        tumor = seg.get("tumor_slices", {})
        growth = metrics.get("longitudinal_growth", {})

        st.markdown("#### 1. Held-Out Test Set KPIs — Hybrid CNN-Transformer Segmentation")
        s1, s2, s3, s4, s5 = st.columns(5)
        s1.markdown(
            _kpi_card(
                "Overall Global Dice",
                f"{overall.get('dice', 0.0) * 100:.2f}%",
                f"Target ≥ 80% ({seg.get('test_total_slices', 0)} slices)",
            ),
            unsafe_allow_html=True,
        )
        s2.markdown(
            _kpi_card(
                "Tumor-Slice Dice",
                f"{tumor.get('dice', 0.0) * 100:.2f}%",
                f"Mean slice: {tumor.get('mean_slice_dice', 0.0) * 100:.2f}%",
            ),
            unsafe_allow_html=True,
        )
        s3.markdown(
            _kpi_card(
                "Test IoU (Jaccard)",
                f"{overall.get('iou', 0.0) * 100:.2f}%",
                f"Tumor slices: {tumor.get('iou', 0.0) * 100:.2f}%",
            ),
            unsafe_allow_html=True,
        )
        s4.markdown(
            _kpi_card(
                "Pixel Accuracy",
                f"{overall.get('pixel_accuracy', 0.0) * 100:.2f}%",
                f"Empty specificity: {overall.get('empty_slice_specificity', 0.0) * 100:.1f}%",
            ),
            unsafe_allow_html=True,
        )
        s5.markdown(
            _kpi_card(
                "Boundary F1 / HD95",
                f"{overall.get('boundary_f1', 0.0) * 100:.1f}%",
                f"HD95: {overall.get('hd95', 0.0):.2f} px • {seg.get('num_params', 0) / 1e6:.2f}M params",
            ),
            unsafe_allow_html=True,
        )

        st.markdown("#### 2. Held-Out Test Set KPIs — Spatio-Temporal ConvLSTM GrowthNet")
        g1, g2, g3, g4, g5 = st.columns(5)
        g1.markdown(
            _kpi_card(
                "Future Mask Dice",
                f"{growth.get('future_mask_dice', 0.0) * 100:.2f}%",
                f"{growth.get('test_sequences', 0)} test trajectories",
            ),
            unsafe_allow_html=True,
        )
        g2.markdown(
            _kpi_card(
                "Future Mask IoU",
                f"{growth.get('future_mask_iou', 0.0) * 100:.2f}%",
                f"Boundary F1: {growth.get('future_mask_boundary_f1', 0.0) * 100:.1f}%",
            ),
            unsafe_allow_html=True,
        )
        g3.markdown(
            _kpi_card(
                "Progression Accuracy",
                f"{growth.get('progression_accuracy', 0.0) * 100:.2f}%",
                "Regressing / Stable / Progressing",
            ),
            unsafe_allow_html=True,
        )
        g4.markdown(
            _kpi_card(
                "Growth Rate MAE",
                f"{growth.get('volume_mae', 0.0) * 100:.2f}%",
                "Mean absolute relative area error",
            ),
            unsafe_allow_html=True,
        )
        g5.markdown(
            _kpi_card(
                "Future Pixel Accuracy",
                f"{growth.get('future_mask_pixel_accuracy', 0.0) * 100:.2f}%",
                f"{growth.get('num_params', 0) / 1e6:.2f}M params",
            ),
            unsafe_allow_html=True,
        )

        ablation = metrics.get("ablation_baseline_unet")
        diagnostics = metrics.get("diagnostics")
        if ablation or diagnostics:
            st.markdown("#### 3. Ablation Study (Baseline CNN U-Net vs. Hybrid CNN-Transformer) & Diagnostics")
            ab_col, diag_col = st.columns([1.25, 1.0])
            with ab_col:
                if ablation:
                    ab_overall = ablation.get("overall_slices", ablation)
                    ab_tumor = ablation.get("tumor_slices", {})
                    st.table(
                        [
                            {
                                "Model": "BaselineCNNUNet (No Transformer / SE / AttGate)",
                                "Params": f"{ablation.get('num_params', 0) / 1e6:.2f}M",
                                "Overall Dice": f"{ab_overall.get('dice', 0.0):.4f}",
                                "Tumor Dice": f"{ab_tumor.get('dice', 0.0):.4f}" if ab_tumor else "N/A",
                                "Overall IoU": f"{ab_overall.get('iou', 0.0):.4f}",
                                "Boundary F1": f"{ab_overall.get('boundary_f1', 0.0):.4f}",
                            },
                            {
                                "Model": "HybridCNNTransformerUNet (Ours)",
                                "Params": f"{seg.get('num_params', 0) / 1e6:.2f}M",
                                "Overall Dice": f"{overall.get('dice', 0.0):.4f}",
                                "Tumor Dice": f"{tumor.get('dice', 0.0):.4f}",
                                "Overall IoU": f"{overall.get('iou', 0.0):.4f}",
                                "Boundary F1": f"{overall.get('boundary_f1', 0.0):.4f}",
                            },
                        ]
                    )
            with diag_col:
                if diagnostics:
                    d_lines = []
                    if "segmentation_roc_auc" in diagnostics:
                        d_lines.append(f"- **Segmentation ROC-AUC:** `{diagnostics['segmentation_roc_auc']:.4f}`")
                    if "segmentation_pr_auc" in diagnostics:
                        d_lines.append(f"- **Segmentation PR-AUC:** `{diagnostics['segmentation_pr_auc']:.4f}`")
                    roc_auc_g = diagnostics.get("roc_auc", {})
                    if isinstance(roc_auc_g, dict) and "macro" in roc_auc_g:
                        d_lines.append(f"- **Progression Macro ROC-AUC:** `{roc_auc_g['macro']:.4f}`")
                    elif isinstance(roc_auc_g, (int, float)):
                        d_lines.append(f"- **Progression Macro ROC-AUC:** `{roc_auc_g:.4f}`")
                    p_stats = diagnostics.get("patient_dice_summary") or diagnostics.get("per_patient_dice_summary")
                    if isinstance(p_stats, dict):
                        d_lines.append(
                            f"- **16 Test Patients Dice:** mean `{p_stats.get('mean', 0.0):.4f}` "
                            f"(min `{p_stats.get('min', 0.0):.4f}`, max `{p_stats.get('max', 0.0):.4f}`)"
                        )
                    if d_lines:
                        st.markdown("\n".join(d_lines))
    else:
        st.info("`outputs/metrics_summary.json` not generated yet. Run `python run_pipeline.py --mode evaluate`.")

    st.markdown("#### 4. Training Curves, Ablation & Diagnostic Plots")
    img_col1, img_col2 = st.columns(2)
    if CURVES_PATH.exists():
        img_col1.image(str(CURVES_PATH), caption="Training & Validation Curves", width="stretch")
    else:
        img_col1.info("`outputs/training_curves.png` not available yet.")

    if QUAL_PATH.exists():
        img_col2.image(str(QUAL_PATH), caption="Held-Out Qualitative Predictions", width="stretch")
    else:
        img_col2.info("`outputs/qualitative_predictions.png` not available yet.")

    diag_c1, diag_c2 = st.columns(2)
    if ABLATION_PLOT_PATH.exists():
        diag_c1.image(str(ABLATION_PLOT_PATH), caption="Ablation: Baseline CNN U-Net vs. Hybrid CNN-Transformer", width="stretch")
    if CONFUSION_ROC_PATH.exists():
        diag_c2.image(str(CONFUSION_ROC_PATH), caption="Progression Confusion Matrix & ROC/PR Curves", width="stretch")

    diag_c3, diag_c4 = st.columns(2)
    if PATIENT_DICE_PATH.exists():
        diag_c3.image(str(PATIENT_DICE_PATH), caption="Per-Patient Held-Out Test Dice Distribution (16 Patients)", width="stretch")
    if XAI_GRID_PATH.exists():
        diag_c4.image(str(XAI_GRID_PATH), caption="Held-Out Test Explainability (Grad-CAM & Attention Gates)", width="stretch")

    st.markdown("#### 5. End-to-End Pipeline Architecture")
    st.markdown(
        """
        1. **OpenCV MRI Preprocessing (`src/data/preprocessing.py`):**
           - Loads 2D MRI slices (`.tif/.png/.jpg`) or 3D NIfTI volumes (`.nii/.nii.gz`) extracting the FLAIR channel.
           - Performs Otsu + connected-components brain ROI cropping, bilateral edge-preserving denoising, percentile intensity normalization, CLAHE contrast enhancement, and local unsharp-masking into a 3-channel `[3, 256, 256]` float32 tensor.
        2. **Hybrid CNN-Transformer Segmentation (`HybridCNNTransformerUNet`, ~4.58M params):**
           - 4-stage multi-scale residual CNN encoder (`24 → 48 → 96 → 192`) with Squeeze-and-Excitation (SE) channel attention captures local lesion texture.
           - 3-layer Spatial Transformer bottleneck (`dim=192, heads=6`) with learnable 2D positional embeddings models global brain anatomy and long-range symmetry.
           - Attention-gated U-Net decoder sharpens tumor boundaries using Dice + IoU + BCE + Focal + Boundary supervision.
        3. **Spatio-Temporal Growth Prediction (`SpatioTemporalGrowthNet`, ~2.26M params):**
           - Encodes `[T, 4, 256, 256]` sequences (3 MRI channels + predicted tumor probability map per timepoint).
           - Multi-layer `ConvLSTM2d` (`[96, 96]`) propagates spatial tumor dynamics across visits `T0 → T1 → T2`, predicting the future `T3` tumor mask, relative growth rate `%`, and progression class (`Regressing`, `Stable`, `Progressing`).
        4. **Patient-Disjoint Splits (`data/splits.json`):**
           - Strict patient-level separation across `train` / `val` / `test` on TCGA-LGG (`110` patients, `3,929` slices) guaranteeing zero patient leakage.
        """
    )


def main() -> None:
    _render_header()

    pipeline: Optional[BrainTumorPipeline] = None
    load_error: Optional[str] = None
    if SEG_CKPT_PATH.exists() and GROWTH_CKPT_PATH.exists():
        try:
            pipeline = load_pipeline(pixel_spacing_mm=0.85)
        except Exception as exc:
            load_error = str(exc)

    opts = _render_sidebar(pipeline)

    tab1, tab2, tab3 = st.tabs(
        [
            "🔬 Single-Scan Segmentation",
            "📈 Longitudinal Growth Prediction",
            "📊 Evaluation & Architecture",
        ]
    )

    with tab1:
        if pipeline is None:
            st.warning(
                load_error
                or "Segmentation & growth checkpoints are not ready yet. Run `python run_pipeline.py --mode train`."
            )
        else:
            _render_tab1_segmentation(pipeline, opts)

    with tab2:
        if pipeline is None:
            st.warning(
                load_error
                or "Segmentation & growth checkpoints are not ready yet. Run `python run_pipeline.py --mode train`."
            )
        else:
            _render_tab2_longitudinal(pipeline, opts)

    with tab3:
        _render_tab3_evaluation()


if __name__ == "__main__":
    main()
