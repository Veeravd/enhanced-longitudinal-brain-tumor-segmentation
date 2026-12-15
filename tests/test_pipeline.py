"""End-to-end inference pipeline, CLI, and Streamlit dashboard verification tests."""

from __future__ import annotations

import json
import os
import subprocess
import time
import urllib.request
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from src.inference import (
    BrainTumorPipeline,
    load_test_longitudinal_sequence,
    load_test_patient_scan,
)
from src.report import (
    generate_longitudinal_pdf_report,
    generate_segmentation_pdf_report,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PY_BIN = PROJECT_ROOT / ".venv" / "bin" / "python"
STREAMLIT_BIN = PROJECT_ROOT / ".venv" / "bin" / "streamlit"


@pytest.fixture(scope="module")
def pipeline() -> BrainTumorPipeline:
    return BrainTumorPipeline(
        seg_checkpoint=PROJECT_ROOT / "checkpoints" / "best_seg_model.pt",
        growth_checkpoint=PROJECT_ROOT / "checkpoints" / "best_growth_model.pt",
        config_path=PROJECT_ROOT / "configs" / "config.yaml",
    )


def test_pipeline_single_scan_and_longitudinal(pipeline: BrainTumorPipeline) -> None:
    """Verify BrainTumorPipeline single-scan segmentation and longitudinal ConvLSTM forecasting."""
    rec = load_test_patient_scan(index=2, tumor_only=True)
    seg_res = pipeline.segment_scan(rec["image_path"], mask_or_path=rec["mask_path"])

    assert seg_res["raw_image"].shape == (256, 256)
    assert seg_res["clahe_image"].shape == (256, 256)
    assert seg_res["prob_map"].shape == (256, 256)
    assert seg_res["binary_mask"].shape == (256, 256)
    assert seg_res["mask_overlay"].shape == (256, 256, 3)
    assert seg_res["contour_overlay"].shape == (256, 256, 3)
    assert seg_res["tumor_area_px"] > 0
    assert seg_res["tumor_area_mm2"] > 0.0
    assert 0.0 <= seg_res["gt_dice"] <= 1.0
    assert seg_res["gt_dice"] >= 0.80
    assert seg_res["gradcam_map"].shape == (256, 256)
    assert seg_res["gradcam_overlay"].shape == (256, 256, 3)
    assert seg_res["attention_map"].shape == (256, 256)
    assert seg_res["attention_overlay"].shape == (256, 256, 3)

    seg_pdf = generate_segmentation_pdf_report(seg_res, patient_label=rec["patient_id"])
    assert seg_pdf.startswith(b"%PDF-")
    assert len(seg_pdf) > 1024

    seq_case = load_test_longitudinal_sequence(idx=2, split="test", seq_len=3, img_size=256)
    long_res = pipeline.predict_longitudinal_growth(
        seq_case["scan_list"],
        gt_future_mask=seq_case["target_mask"],
        gt_growth_label=seq_case["gt_growth_label"],
        gt_growth_rate=seq_case["gt_growth_rate"],
    )

    assert len(long_res["timepoints"]) == 3
    assert len(long_res["area_trajectory_px"]) == 4
    assert long_res["pred_future_mask"].shape == (256, 256)
    assert long_res["diff_overlay"].shape == (256, 256, 3)
    assert long_res["progression_status"] in {"Regressing", "Stable", "Progressing"}
    assert sum(long_res["progression_probabilities"].values()) == pytest.approx(1.0, abs=1e-4)
    assert long_res["gt_future_dice"] >= 0.80
    assert len(long_res["xai_overlays"]) == 3
    assert long_res["temporal_weights"].shape == (3,)

    long_pdf = generate_longitudinal_pdf_report(long_res, patient_label=seq_case["metadata"]["patient_id"])
    assert long_pdf.startswith(b"%PDF-")
    assert len(long_pdf) > 1024


def test_cli_run_pipeline_predict(tmp_path: Path) -> None:
    """Verify end-to-end CLI `run_pipeline.py --mode predict` generates valid PNGs & JSON."""
    out_dir = tmp_path / "cli_preds"
    cmd = [
        str(PY_BIN),
        str(PROJECT_ROOT / "run_pipeline.py"),
        "--mode",
        "predict",
        "--patient-idx",
        "2",
        "--output-dir",
        str(out_dir),
    ]
    proc = subprocess.run(cmd, cwd=str(PROJECT_ROOT), capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, f"CLI failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    summary_path = out_dir / "prediction_summary.json"
    seg_png = out_dir / "seg_prediction.png"
    long_png = out_dir / "longitudinal_prediction.png"
    assert summary_path.exists()
    assert seg_png.exists() and seg_png.stat().st_size > 1000
    assert long_png.exists() and long_png.stat().st_size > 1000

    summary = json.loads(summary_path.read_text())
    assert summary["mode"] == "test_split_sample"
    assert summary["single_scan"]["gt_dice"] >= 0.80
    assert summary["longitudinal"]["progression_status"] in {"Regressing", "Stable", "Progressing"}
    assert summary["longitudinal"]["gt_future_dice"] >= 0.80

    seg_pdf_path = out_dir / "seg_report.pdf"
    long_pdf_path = out_dir / "longitudinal_report.pdf"
    assert seg_pdf_path.exists() and seg_pdf_path.stat().st_size > 1024
    assert long_pdf_path.exists() and long_pdf_path.stat().st_size > 1024
    assert seg_pdf_path.read_bytes().startswith(b"%PDF-")
    assert long_pdf_path.read_bytes().startswith(b"%PDF-")


def test_cli_run_pipeline_user_scans(tmp_path: Path) -> None:
    """Verify CLI `--image/--mask` and `--scans` flags execute cleanly."""
    rec = load_test_patient_scan(index=2, tumor_only=True)
    out_single = tmp_path / "single"
    proc1 = subprocess.run(
        [
            str(PY_BIN),
            str(PROJECT_ROOT / "run_pipeline.py"),
            "--mode",
            "predict",
            "--image",
            rec["image_path"],
            "--mask",
            rec["mask_path"],
            "--output-dir",
            str(out_single),
        ],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc1.returncode == 0, proc1.stderr
    assert (out_single / "seg_prediction.png").exists()

    out_multi = tmp_path / "multi"
    proc2 = subprocess.run(
        [
            str(PY_BIN),
            str(PROJECT_ROOT / "run_pipeline.py"),
            "--mode",
            "predict",
            "--scans",
            rec["image_path"],
            rec["image_path"],
            rec["image_path"],
            "--output-dir",
            str(out_multi),
        ],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc2.returncode == 0, proc2.stderr
    assert (out_multi / "longitudinal_prediction.png").exists()


def test_streamlit_apptest_all_tabs() -> None:
    """Verify app.py runs cleanly via Streamlit AppTest and renders all 3 tabs including XAI, Ablation, and PDFs."""
    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=60)
    at.run()
    assert not at.exception, f"Streamlit AppTest raised exceptions: {at.exception}"
    assert len(at.tabs) == 3
    assert len(at.markdown) > 0
    assert len(at.get("image")) >= 18
    assert len(at.metric) >= 4
    assert len(at.get("download_button")) == 2

    # Exercise longitudinal trajectory selection interaction on Tab 2
    case_box = next(sb for sb in at.selectbox if sb.key == "tab2_case")
    case_box.select_index(1).run()
    assert not at.exception, f"Tab 2 interaction raised exceptions: {at.exception}"


def test_viva_guide_consistency() -> None:
    """Verify docs/VIVA_AND_REPORT_GUIDE.md exists and matches verified model/metric figures."""
    guide_path = PROJECT_ROOT / "docs" / "VIVA_AND_REPORT_GUIDE.md"
    assert guide_path.exists(), f"Missing Viva guide: {guide_path}"
    text = guide_path.read_text()
    for token in (
        "HybridCNNTransformerUNet",
        "SpatioTemporalGrowthNet",
        "BaselineCNNUNet",
        "0.8470",
        "0.9485",
        "0.8301",
        "is_native_longitudinal: false",
    ):
        assert token in text, f"Expected '{token}' in VIVA_AND_REPORT_GUIDE.md"


def test_streamlit_headless_http_server() -> None:
    """Verify `streamlit run app.py --server.headless true` starts and serves HTTP 200."""
    port = 8599
    cmd = [
        str(STREAMLIT_BIN),
        "run",
        str(PROJECT_ROOT / "app.py"),
        "--server.headless",
        "true",
        "--server.port",
        str(port),
        "--browser.gatherUsageStats",
        "false",
    ]
    env = os.environ.copy()
    env["STREAMLIT_SERVER_HEADLESS"] = "true"
    proc = subprocess.Popen(
        cmd,
        cwd=str(PROJECT_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        url = f"http://127.0.0.1:{port}/_stcore/health"
        deadline = time.time() + 25.0
        healthy = False
        while time.time() < deadline:
            if proc.poll() is not None:
                out, err = proc.communicate(timeout=5)
                pytest.fail(f"Streamlit exited early ({proc.returncode}):\n{out}\n{err}")
            try:
                with urllib.request.urlopen(url, timeout=2) as resp:
                    if resp.status == 200:
                        healthy = True
                        break
            except Exception:
                time.sleep(0.5)
        assert healthy, f"Streamlit server failed to respond HTTP 200 on {url}"

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5) as page_resp:
            assert page_resp.status == 200
            html = page_resp.read().decode("utf-8", errors="ignore")
            assert "Streamlit" in html or "<html" in html.lower()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
