"""Model architecture, loss, metric, and held-out test-set checkpoint verification tests."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from src.data import BrainTumorSegDataset, LongitudinalTumorDataset
from src.models import (
    BaselineCNNUNet,
    BoundaryLoss,
    CombinedSegmentationLoss,
    ConvLSTM2d,
    ConvLSTMCell,
    DiceLoss,
    FocalLoss,
    GrowthExplainer,
    HybridCNNTransformerUNet,
    IoULoss,
    SegmentationExplainer,
    SpatioTemporalGrowthLoss,
    SpatioTemporalGrowthNet,
    dice_coefficient,
    hausdorff_or_boundary_f1,
    iou_score,
    pixel_accuracy,
    precision_recall_f1,
    progression_accuracy,
    volume_mae,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SEG_CKPT_PATH = PROJECT_ROOT / "checkpoints" / "best_seg_model.pt"
GROWTH_CKPT_PATH = PROJECT_ROOT / "checkpoints" / "best_growth_model.pt"
BASELINE_CKPT_PATH = PROJECT_ROOT / "checkpoints" / "baseline_unet.pt"
METRICS_SUMMARY_PATH = PROJECT_ROOT / "outputs" / "metrics_summary.json"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"


def _eval_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def test_hybrid_cnn_transformer_forward_backward() -> None:
    """Verify HybridCNNTransformerUNet forward/backward shapes and positional interpolation."""
    model = HybridCNNTransformerUNet(
        in_channels=3,
        out_channels=1,
        base_channels=16,
        transformer_dim=64,
        transformer_heads=4,
        transformer_layers=2,
    )
    x = torch.randn(2, 3, 256, 256, requires_grad=True)
    logits = model(x)
    assert logits.shape == (2, 1, 256, 256)
    assert torch.isfinite(logits).all()

    loss = logits.pow(2).mean()
    loss.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    for name, p in model.named_parameters():
        if p.requires_grad:
            assert p.grad is not None, f"Missing gradient for {name}"
            assert torch.isfinite(p.grad).all(), f"Non-finite gradient for {name}"

    # Verify non-default resolution triggers positional embedding interpolation cleanly
    x_small = torch.randn(1, 3, 128, 128)
    out_small = model(x_small)
    assert out_small.shape == (1, 1, 128, 128)


def test_convlstm_cell_and_layer_forward_backward() -> None:
    """Verify ConvLSTMCell and ConvLSTM2d shapes (batch_first True/False) and gradients."""
    cell = ConvLSTMCell(input_dim=8, hidden_dim=16, kernel_size=3)
    h0, c0 = cell.init_hidden(2, (16, 16), torch.device("cpu"), torch.float32)
    h1, c1 = cell(torch.randn(2, 8, 16, 16), (h0, c0))
    assert h1.shape == (2, 16, 16, 16)
    assert c1.shape == (2, 16, 16, 16)

    lstm = ConvLSTM2d(input_dim=8, hidden_dims=[16, 24], kernel_size=3, batch_first=True)
    seq = torch.randn(2, 3, 8, 16, 16, requires_grad=True)
    out_seq, states = lstm(seq)
    assert out_seq.shape == (2, 3, 24, 16, 16)
    assert len(states) == 2
    assert states[0][0].shape == (2, 16, 16, 16)
    assert states[1][0].shape == (2, 24, 16, 16)
    out_seq.mean().backward()
    assert seq.grad is not None and torch.isfinite(seq.grad).all()

    lstm_tf = ConvLSTM2d(input_dim=8, hidden_dims=12, num_layers=2, batch_first=False)
    seq_tf = torch.randn(3, 2, 8, 16, 16)
    out_tf, _ = lstm_tf(seq_tf)
    assert out_tf.shape == (3, 2, 12, 16, 16)


def test_spatiotemporal_growth_net_forward_backward() -> None:
    """Verify SpatioTemporalGrowthNet multi-task output shapes and gradient flow."""
    model = SpatioTemporalGrowthNet(
        in_channels=4,
        base_channels=16,
        convlstm_hidden_dims=(32, 32),
        num_classes=3,
    )
    x = torch.randn(2, 3, 4, 128, 128, requires_grad=True)
    out = model(x)
    assert out["pred_mask_logits"].shape == (2, 1, 128, 128)
    assert out["growth_rate"].shape == (2, 1)
    assert out["progression_logits"].shape == (2, 3)

    total = (
        out["pred_mask_logits"].mean()
        + out["growth_rate"].mean()
        + out["progression_logits"].mean()
    )
    total.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_losses_and_gradients() -> None:
    """Verify all segmentation and spatio-temporal losses return finite scalars and backprop."""
    logits = torch.randn(2, 1, 64, 64, requires_grad=True)
    targets = (torch.rand(2, 1, 64, 64) > 0.7).float()

    for loss_fn in (
        DiceLoss(),
        IoULoss(),
        FocalLoss(),
        BoundaryLoss(),
        CombinedSegmentationLoss(),
    ):
        val = loss_fn(logits, targets)
        assert val.ndim == 0
        assert torch.isfinite(val)
        val.backward(retain_graph=True)

    # Perfect logits should produce lower loss than inverted logits
    comb = CombinedSegmentationLoss()
    good_logits = torch.where(targets > 0.5, 6.0, -6.0)
    bad_logits = torch.where(targets > 0.5, -6.0, 6.0)
    assert comb(good_logits, targets) < comb(bad_logits, targets)

    st_loss = SpatioTemporalGrowthLoss()
    outputs = {
        "pred_mask_logits": torch.randn(2, 1, 64, 64, requires_grad=True),
        "growth_rate": torch.randn(2, 1, requires_grad=True),
        "progression_logits": torch.randn(2, 3, requires_grad=True),
    }
    total, breakdown = st_loss(
        outputs,
        target_mask=targets,
        target_growth_rate=torch.tensor([0.1, -0.2]),
        target_prog_label=torch.tensor([2, 0]),
    )
    assert torch.isfinite(total)
    assert set(breakdown.keys()) == {"total", "mask", "growth", "progression"}
    total.backward()


def test_metrics_exact_values() -> None:
    """Verify exact behavior of all segmentation and longitudinal growth metrics."""
    target = torch.zeros(2, 1, 16, 16)
    target[:, :, 4:12, 4:12] = 1.0

    # Perfect prediction (probs)
    perfect = target.clone()
    assert dice_coefficient(perfect, target, from_logits=False) == pytest.approx(1.0, abs=1e-5)
    assert iou_score(perfect, target, from_logits=False) == pytest.approx(1.0, abs=1e-5)
    assert pixel_accuracy(perfect, target, from_logits=False) == pytest.approx(1.0, abs=1e-6)
    prf = precision_recall_f1(perfect, target, from_logits=False)
    assert prf["precision"] == pytest.approx(1.0, abs=1e-5)
    assert prf["recall"] == pytest.approx(1.0, abs=1e-5)
    assert prf["f1"] == pytest.approx(1.0, abs=1e-5)
    bf1 = hausdorff_or_boundary_f1(perfect, target, from_logits=False)
    assert bf1["boundary_f1"] == pytest.approx(1.0, abs=1e-5)
    assert bf1["hd95"] == pytest.approx(0.0, abs=1e-5)

    # Disjoint prediction
    disjoint = 1.0 - target
    assert dice_coefficient(disjoint, target, from_logits=False) < 1e-4
    assert iou_score(disjoint, target, from_logits=False) < 1e-4
    assert pixel_accuracy(disjoint, target, from_logits=False) == pytest.approx(0.0, abs=1e-6)

    # Growth metrics
    pred_gr = torch.tensor([[0.10], [-0.20]])
    targ_gr = torch.tensor([0.15, -0.10])
    assert volume_mae(pred_gr, targ_gr) == pytest.approx(0.075, abs=1e-6)

    pred_cls = torch.tensor([[0.1, 0.2, 5.0], [5.0, 0.1, 0.2]])
    targ_cls = torch.tensor([2, 1])
    assert progression_accuracy(pred_cls, targ_cls) == pytest.approx(0.5, abs=1e-6)


def test_checkpoints_and_test_set_verification() -> None:
    """Independently load trained checkpoints and verify >= 0.80 metrics on held-out test split."""
    assert SEG_CKPT_PATH.exists(), f"Missing segmentation checkpoint: {SEG_CKPT_PATH}"
    assert GROWTH_CKPT_PATH.exists(), f"Missing growth checkpoint: {GROWTH_CKPT_PATH}"
    assert METRICS_SUMMARY_PATH.exists(), f"Missing metrics summary: {METRICS_SUMMARY_PATH}"

    summary = json.loads(METRICS_SUMMARY_PATH.read_text())
    device = _eval_device()

    # 1. Segmentation independent held-out test verification
    seg_ckpt = torch.load(SEG_CKPT_PATH, map_location="cpu", weights_only=False)
    s_cfg = seg_ckpt["model_config"]
    seg_model = HybridCNNTransformerUNet(
        in_channels=int(s_cfg["in_channels"]),
        out_channels=int(s_cfg["out_channels"]),
        base_channels=int(s_cfg["base_channels"]),
        transformer_dim=int(s_cfg["transformer_dim"]),
        transformer_heads=int(s_cfg["transformer_heads"]),
        transformer_layers=int(s_cfg["transformer_layers"]),
        mlp_ratio=float(s_cfg.get("mlp_ratio", 4.0)),
        dropout=float(s_cfg.get("dropout", 0.1)),
    ).to(device)
    seg_model.load_state_dict(seg_ckpt["model_state_dict"])
    seg_model.eval()

    seg_th = float(seg_ckpt.get("threshold", 0.5))
    img_size = int(seg_ckpt.get("img_size", 256))
    seg_test_ds = BrainTumorSegDataset(split="test", img_size=img_size, augment=False)
    seg_train_ds = BrainTumorSegDataset(split="train", img_size=img_size, augment=False)
    assert set(seg_test_ds.patients).isdisjoint(set(seg_train_ds.patients))

    seg_loader = DataLoader(seg_test_ds, batch_size=16, shuffle=False)
    seg_probs, seg_targs = [], []
    with torch.no_grad():
        for images, masks, _ in seg_loader:
            logits = seg_model(images.to(device))
            seg_probs.append(torch.sigmoid(logits).cpu())
            seg_targs.append(masks.cpu())

    probs_all = torch.cat(seg_probs, dim=0)
    targs_all = torch.cat(seg_targs, dim=0)

    overall_dice = dice_coefficient(probs_all, targs_all, threshold=seg_th, from_logits=False)
    overall_acc = pixel_accuracy(probs_all, targs_all, threshold=seg_th, from_logits=False)
    tumor_idx = [i for i in range(len(targs_all)) if targs_all[i].sum().item() > 0]
    tumor_dice = dice_coefficient(
        probs_all[tumor_idx], targs_all[tumor_idx], threshold=seg_th, from_logits=False
    )

    assert overall_dice >= 0.80, f"Test overall Dice {overall_dice:.4f} < 0.80"
    assert tumor_dice >= 0.80, f"Test tumor-slice Dice {tumor_dice:.4f} < 0.80"
    assert overall_acc >= 0.80, f"Test pixel accuracy {overall_acc:.4f} < 0.80"

    # Honest reporting check against outputs/metrics_summary.json
    reported_seg = summary["segmentation"]["overall_slices"]
    assert overall_dice == pytest.approx(reported_seg["dice"], abs=1e-4)
    assert overall_acc == pytest.approx(reported_seg["pixel_accuracy"], abs=1e-4)

    # 2. Longitudinal growth independent held-out test verification
    g_ckpt = torch.load(GROWTH_CKPT_PATH, map_location="cpu", weights_only=False)
    g_cfg = g_ckpt["model_config"]
    g_model = SpatioTemporalGrowthNet(
        in_channels=int(g_cfg["in_channels"]),
        base_channels=int(g_cfg["base_channels"]),
        convlstm_hidden_dims=list(g_cfg["convlstm_hidden_dims"]),
        num_classes=int(g_cfg["num_classes"]),
        dropout=float(g_cfg.get("dropout", 0.15)),
    ).to(device)
    g_model.load_state_dict(g_ckpt["model_state_dict"])
    g_model.eval()

    g_th = float(g_ckpt.get("threshold", 0.5))
    seq_len = int(g_ckpt.get("seq_len", 3))
    g_img_size = int(g_ckpt.get("img_size", 256))
    g_test_ds = LongitudinalTumorDataset(split="test", seq_len=seq_len, img_size=g_img_size)
    g_loader = DataLoader(g_test_ds, batch_size=8, shuffle=False)

    g_probs, g_targs, g_pred_cls, g_targ_cls = [], [], [], []
    with torch.no_grad():
        for seq_imgs, seq_masks, _, tgt_mask, growth_label, _ in g_loader:
            x_seq = torch.cat([seq_imgs, seq_masks], dim=2).to(device)
            out = g_model(x_seq)
            g_probs.append(torch.sigmoid(out["pred_mask_logits"]).cpu())
            g_targs.append(tgt_mask.cpu())
            g_pred_cls.append(out["progression_logits"].cpu())
            g_targ_cls.append(growth_label.cpu())

    gp_all = torch.cat(g_probs, dim=0)
    gt_all = torch.cat(g_targs, dim=0)
    gpc_all = torch.cat(g_pred_cls, dim=0)
    gtc_all = torch.cat(g_targ_cls, dim=0)

    future_dice = dice_coefficient(gp_all, gt_all, threshold=g_th, from_logits=False)
    future_acc = pixel_accuracy(gp_all, gt_all, threshold=g_th, from_logits=False)
    prog_acc = progression_accuracy(gpc_all, gtc_all)

    assert future_dice >= 0.80, f"Test future mask Dice {future_dice:.4f} < 0.80"
    assert future_acc >= 0.80, f"Test future mask pixel accuracy {future_acc:.4f} < 0.80"
    assert prog_acc >= 0.80, f"Test progression accuracy {prog_acc:.4f} < 0.80"

    reported_g = summary["longitudinal_growth"]
    assert future_dice == pytest.approx(reported_g["future_mask_dice"], abs=1e-4)
    assert prog_acc == pytest.approx(reported_g["progression_accuracy"], abs=1e-4)

    # 3. Genuine BaselineCNNUNet ablation held-out test verification
    assert BASELINE_CKPT_PATH.exists(), f"Missing baseline ablation checkpoint: {BASELINE_CKPT_PATH}"
    b_ckpt = torch.load(BASELINE_CKPT_PATH, map_location="cpu", weights_only=False)
    b_cfg = b_ckpt["model_config"]
    b_model = BaselineCNNUNet(
        in_channels=int(b_cfg["in_channels"]),
        out_channels=int(b_cfg["out_channels"]),
        base_channels=int(b_cfg["base_channels"]),
        dropout=float(b_cfg.get("dropout", 0.2)),
    ).to(device)
    b_model.load_state_dict(b_ckpt["model_state_dict"])
    b_model.eval()

    b_th = float(b_ckpt.get("threshold", 0.4))
    b_probs = []
    with torch.no_grad():
        for images, _, _ in seg_loader:
            b_probs.append(torch.sigmoid(b_model(images.to(device))).cpu())
    b_probs_all = torch.cat(b_probs, dim=0)

    b_overall_dice = dice_coefficient(b_probs_all, targs_all, threshold=b_th, from_logits=False)
    b_overall_iou = iou_score(b_probs_all, targs_all, threshold=b_th, from_logits=False)
    b_overall_acc = pixel_accuracy(b_probs_all, targs_all, threshold=b_th, from_logits=False)

    assert "ablation_baseline_unet" in summary
    rep_ab = summary["ablation_baseline_unet"]["overall_slices"]
    assert b_overall_dice == pytest.approx(rep_ab["dice"], abs=1e-4)
    assert b_overall_iou == pytest.approx(rep_ab["iou"], abs=1e-4)
    assert b_overall_acc == pytest.approx(rep_ab["pixel_accuracy"], abs=1e-4)
    assert overall_dice > b_overall_dice

    # 4. Extended diagnostics & Phase 2 visualization outputs
    assert "diagnostics" in summary
    cm = summary["diagnostics"]["confusion_matrix"]
    assert len(cm) == 3 and all(len(row) == 3 for row in cm)
    assert sum(sum(row) for row in cm) == len(g_test_ds)
    assert summary["diagnostics"]["patient_dice_summary"]["num_patients"] == len(seg_test_ds.patients)

    for png_name in (
        "training_curves.png",
        "qualitative_predictions.png",
        "ablation_comparison.png",
        "confusion_matrix_and_roc.png",
        "patient_dice_distribution.png",
        "xai_gradcam_examples.png",
    ):
        p = OUTPUTS_DIR / png_name
        assert p.exists() and p.stat().st_size > 1000, f"Missing or empty plot: {p}"


def test_baseline_unet_forward_backward() -> None:
    """Verify BaselineCNNUNet ablation architecture shapes and gradient flow."""
    model = BaselineCNNUNet(in_channels=3, out_channels=1, base_channels=16, dropout=0.1)
    x = torch.randn(2, 3, 128, 128, requires_grad=True)
    logits = model(x)
    assert logits.shape == (2, 1, 128, 128)
    assert torch.isfinite(logits).all()
    logits.pow(2).mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_explainability_gradcam_and_attention() -> None:
    """Verify Grad-CAM & Attention overlays for segmentation and longitudinal models."""
    device = _eval_device()

    # Segmentation XAI using trained HybridCNNTransformerUNet on a held-out tumor slice
    seg_ckpt = torch.load(SEG_CKPT_PATH, map_location="cpu", weights_only=False)
    s_cfg = seg_ckpt["model_config"]
    seg_model = HybridCNNTransformerUNet(
        in_channels=int(s_cfg["in_channels"]),
        out_channels=int(s_cfg["out_channels"]),
        base_channels=int(s_cfg["base_channels"]),
        transformer_dim=int(s_cfg["transformer_dim"]),
        transformer_heads=int(s_cfg["transformer_heads"]),
        transformer_layers=int(s_cfg["transformer_layers"]),
        mlp_ratio=float(s_cfg.get("mlp_ratio", 4.0)),
        dropout=float(s_cfg.get("dropout", 0.1)),
    ).to(device)
    seg_model.load_state_dict(seg_ckpt["model_state_dict"])
    seg_model.eval()

    seg_ds = BrainTumorSegDataset(split="test", img_size=256, augment=False, tumor_only=True)
    img_3ch, _, _ = seg_ds[2]
    seg_xai = SegmentationExplainer(seg_model).explain(img_3ch)

    for key in ("gradcam_map", "attention_map"):
        hm = seg_xai[key]
        assert hm.shape == (256, 256)
        assert hm.dtype == np.float32
        assert np.isfinite(hm).all()
        assert float(hm.min()) >= 0.0 and float(hm.max()) <= 1.0
        assert float(hm.max()) > 0.1 and float(hm.std()) > 1e-3, f"Trivial {key}"

    for key in ("gradcam_overlay", "attention_overlay"):
        ov = seg_xai[key]
        assert ov.shape == (256, 256, 3)
        assert ov.dtype == np.uint8

    # Longitudinal XAI using trained SpatioTemporalGrowthNet
    g_ckpt = torch.load(GROWTH_CKPT_PATH, map_location="cpu", weights_only=False)
    g_cfg = g_ckpt["model_config"]
    g_model = SpatioTemporalGrowthNet(
        in_channels=int(g_cfg["in_channels"]),
        base_channels=int(g_cfg["base_channels"]),
        convlstm_hidden_dims=list(g_cfg["convlstm_hidden_dims"]),
        num_classes=int(g_cfg["num_classes"]),
        dropout=float(g_cfg.get("dropout", 0.15)),
    ).to(device)
    g_model.load_state_dict(g_ckpt["model_state_dict"])
    g_model.eval()

    g_ds = LongitudinalTumorDataset(split="test", seq_len=3, img_size=256)
    seq_imgs, seq_masks, _, _, _, _ = g_ds[2]
    seq_4ch = torch.cat([seq_imgs, seq_masks], dim=1)  # [T, 4, H, W]
    g_xai = GrowthExplainer(g_model).explain(seq_4ch)

    hms = g_xai["spatial_heatmaps"]
    assert hms.shape == (3, 256, 256)
    assert hms.dtype == np.float32
    assert np.isfinite(hms).all()
    assert float(hms.min()) >= 0.0 and float(hms.max()) <= 1.0
    assert float(hms.max()) > 0.1 and float(hms.std()) > 1e-3

    overlays = g_xai["xai_overlays"]
    assert len(overlays) == 3
    for ov in overlays:
        assert ov.shape == (256, 256, 3)
        assert ov.dtype == np.uint8

    tw = g_xai["temporal_weights"]
    assert tw.shape == (3,)
    assert np.isfinite(tw).all()
    assert float(tw.sum()) == pytest.approx(1.0, abs=1e-4)
    assert (tw > 0.0).all()
