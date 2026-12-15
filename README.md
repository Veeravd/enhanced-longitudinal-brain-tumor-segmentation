# Enhanced Longitudinal Brain Tumor MRI Segmentation & Growth Prediction

An end-to-end medical imaging pipeline combining **OpenCV MRI preprocessing**, a **Hybrid CNN-Transformer U-Net (`HybridCNNTransformerUNet`)** for tumor segmentation, and a **ConvLSTM Spatio-Temporal Growth Network (`SpatioTemporalGrowthNet`)** for multi-timepoint tumor trajectory forecasting, packaged with a unified CLI (`run_pipeline.py`) and an interactive **Streamlit** clinical & research workbench (`app.py`).

---

## 1. Problem Statement

Accurate delineation of low-grade glioma (LGG) boundaries and longitudinal tracking of tumor burden across follow-up MRI visits are critical for treatment response assessment (progression vs. stability vs. regression). Purely convolutional segmentation networks struggle with global anatomical context across brain hemispheres, while single-scan analysis cannot anticipate near-term tumor expansion or shrinkage.

This project addresses both challenges in a unified, Apple Silicon (MPS)-accelerated pipeline:
1. **Spatial Segmentation:** Enhances raw FLAIR MRI slices with OpenCV ROI cropping, denoising, and CLAHE contrast normalization, then segments tumor regions using a Hybrid CNN-Transformer U-Net with Squeeze-and-Excitation (SE) attention and attention-gated skip connections.
2. **Longitudinal Forecasting:** Takes sequential MRI scans + predicted tumor probability maps `[T0, T1, T2]` and models spatio-temporal lesion dynamics with a multi-layer **ConvLSTM2d** network to predict the next-timepoint tumor mask (`T3`), relative growth rate (`%`), and clinical trajectory class (`Regressing`, `Stable`, `Progressing`).

---

## 2. System Architecture

```text
Raw MRI (.tif/.png/.jpg/.nii/.nii.gz)
   │
   ▼
[1. OpenCV Preprocessing]  (src/data/preprocessing.py)
   ├─ Otsu + Connected-Components Brain ROI Cropping
   ├─ Bilateral Edge-Preserving Denoising
   └─ 3-Channel Tensor [3, 256, 256]: [Normalized MRI, CLAHE, Unsharp-Sharpened]
   │
   ▼
[2. HybridCNNTransformerUNet]  (src/models/cnn_transformer.py, 4.58M params)
   ├─ 4-Stage Residual CNN Encoder (24 → 48 → 96 → 192) + SE Attention
   ├─ 3-Layer Spatial Transformer Bottleneck (dim=192, heads=6, 2D PosEmbed)
   └─ Attention-Gated U-Net Decoder → Tumor Probability Map & Binary Mask
   │
   ▼
[3. SpatioTemporalGrowthNet]  (src/models/spatiotemporal_net.py, 2.26M params)
   ├─ Per-Timepoint 4-Ch Encoder ([3 MRI + 1 Prob Map] × T)
   ├─ 2-Layer ConvLSTM2d ([96, 96]) Temporal Dynamics Propagation
   └─ Multi-Task Heads:
        ├─ Future Tumor Mask (T_next) + Expansion/Regression Diff Overlay
        ├─ Relative Growth Rate (%)
        └─ Progression Class (Regressing / Stable / Progressing)
```

---

## 3. Dataset & Patient-Disjoint Splits

- **Source Dataset:** TCGA-LGG Brain MRI Segmentation (`mateuszbuda/lgg-mri-segmentation`), downloaded automatically via `scripts/download_dataset.py` (`kagglehub`) into `data/raw/lgg-mri-segmentation`.
- **Scale:** **110 patients**, **3,929 axial FLAIR MRI slices** and paired ground-truth masks.
- **Zero Patient Leakage (`data/splits.json`):** Split strictly at the **patient level** (`seed=42`):
  - **Train:** 78 patients (2,770 slices / 965 tumor-containing)
  - **Validation:** 16 patients (591 slices / 200 tumor-containing)
  - **Test (Held-Out):** 16 patients (568 slices / 208 tumor-containing)
- **Longitudinal Trajectories (`LongitudinalTumorDataset`):** Because TCGA-LGG provides single-study diagnostic MRI slices per patient (`is_native_longitudinal: false`), `LongitudinalTumorDataset` anchors every sequence on a real patient MRI slice and ground-truth mask from its respective split, and generates physically modeled progression, stability, and regression trajectories via anisotropic signed-distance-field (SDF) deformation, peritumoral FLAIR edema synthesis, brain-boundary clamping, and inter-visit registration jitter (train=959, val=197, test=208 sequences).

---

## 4. Setup & Environment

Tested on macOS (Apple Silicon M4, Python 3.13.5, PyTorch with Apple MPS acceleration):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Verify PyTorch MPS availability:

```bash
.venv/bin/python -c "import torch; print('MPS available:', torch.backends.mps.is_available())"
```

---

## 5. Training & Evaluation

All hyperparameters and paths are configured in `configs/config.yaml`.

### Full Pipeline or Individual Stages via CLI (`run_pipeline.py`)

```bash
# 1. Download dataset and verify patient-disjoint splits
.venv/bin/python run_pipeline.py --mode preprocess

# 2. Train both HybridCNNTransformerUNet and SpatioTemporalGrowthNet
.venv/bin/python run_pipeline.py --mode train --stage all

# 3. Evaluate on held-out test split and generate curves/qualitative grids
.venv/bin/python run_pipeline.py --mode evaluate

# 4. Run end-to-end prediction on a held-out test patient (saves PNGs, JSON & PDF reports)
.venv/bin/python run_pipeline.py --mode predict
```

You can also toggle PDF export explicitly with `--export-pdf` / `--no-export-pdf`.

You can also run the entire pipeline sequentially with `--mode all`:

```bash
.venv/bin/python run_pipeline.py --mode all
```

### Inference on User-Supplied Scans

```bash
# Single-scan segmentation (with optional ground-truth mask for Dice/IoU)
.venv/bin/python run_pipeline.py --mode predict \
  --image path/to/mri_slice.tif \
  --mask path/to/mri_mask.tif \
  --output-dir outputs/predictions

# Multi-timepoint longitudinal growth prediction (2 or more scans in chronological order)
.venv/bin/python run_pipeline.py --mode predict \
  --scans path/to/t0.tif path/to/t1.tif path/to/t2.tif \
  --output-dir outputs/predictions
```

---

## 6. Streamlit Clinical & Research Dashboard

Launch the interactive dashboard:

```bash
.venv/bin/streamlit run app.py
```

The dashboard includes three tabs:
1. **Single-Scan Segmentation:** Select a held-out TCGA-LGG test patient or upload an MRI scan (`.tif`, `.png`, `.jpg`, `.nii`, `.nii.gz`). Visualizes Original MRI, OpenCV CLAHE ROI, Predicted Mask Overlay, OpenCV Boundary Contour + Bounding Box, **Grad-CAM & Attention Gate XAI heatmaps**, tumor area (`px` & estimated `mm²`), live Dice/IoU (if GT mask provided), and **one-click Clinical PDF Report download**.
2. **Longitudinal Growth Prediction:** Select a held-out test patient trajectory or upload 2+ chronological MRI scans (`T0, T1, T2...`). Displays a segmented timeline strip, predicted `T_next` tumor mask, color-coded Expansion/Regression Diff Map (**Green = Persistent**, **Red = New Growth**, **Blue = Regression**), tumor area trajectory chart, **Temporal ConvLSTM Grad-CAM saliency strip & visit contribution weights**, predicted growth rate `%`, progression risk alert, and **Longitudinal PDF Report download**.
3. **Evaluation & Architecture:** Displays held-out test KPIs from `outputs/metrics_summary.json`, **Baseline CNN U-Net vs. Hybrid CNN-Transformer ablation table**, ROC/PR/Confusion Matrix diagnostics, `outputs/training_curves.png`, `outputs/qualitative_predictions.png`, `outputs/ablation_comparison.png`, `outputs/confusion_matrix_and_roc.png`, `outputs/patient_dice_distribution.png`, `outputs/xai_gradcam_examples.png`, and architecture details.

---

## 7. Verified Held-Out Test Results

Measured on the patient-disjoint held-out test split (`outputs/metrics_summary.json`):

### A. Single-Scan Segmentation & Ablation (`568` test slices / `208` tumor slices, th=`0.40`)
| Model | Params | Overall Dice | Mean Slice Dice | Overall IoU | Tumor Dice | Boundary F1 (Overall/Tumor) | HD95 (px) | Empty Spec. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `BaselineCNNUNet` (Ablation) | 4.86M | 0.8301 | 0.8714 | 0.7095 | 0.8511 | 0.6992 / 0.7274 | 54.43 / 29.23 | 0.9278 |
| **`HybridCNNTransformerUNet` (Ours)** | **4.58M** | **0.8470** | **0.8983** | **0.7347** | **0.8582** | **0.7360 / 0.7536** | **39.44 / 22.78** | **0.9556** |

- Segmentation Pixel ROC-AUC: **0.9939** | PR-AUC: **0.9080** (vs. Baseline PR-AUC `0.8693`)
- Per-Patient Test Dice (16 patients): Mean **0.8243**, Median **0.8389**, Max **0.9483** (`checkpoints/best_seg_model.pt`, epoch 15)

### B. Longitudinal Growth Prediction (`SpatioTemporalGrowthNet`, 2.26M params)
Evaluated on **208** held-out test trajectories (`checkpoints/best_growth_model.pt`, epoch 12):

| Metric | Score |
| :--- | :---: |
| **Future Mask Dice** | **0.9485** |
| **Future Mask IoU** | **0.9021** |
| **Future Mask Pixel Accuracy** | **0.9946** |
| **Future Mask Boundary F1 / HD95** | **0.9395** / **3.31 px** |
| **Progression Classification Accuracy** | **0.9952** (Regressing: `0.9859`, Stable: `1.0000`, Progressing: `1.0000`) |
| **Progression Macro ROC-AUC** | **0.9997** |
| **Relative Growth Rate MAE** | **0.0231** (2.31%) |

---

## 8. Explainability & PDF Reporting

- **Explainable AI (`src/models/explainability.py`):** `SegmentationExplainer` (Grad-CAM + multi-scale Attention Gate overlays) and `GrowthExplainer` (ConvLSTM per-visit spatial Grad-CAM + temporal contribution weights).
- **Clinical PDF Export (`src/report.py`):** `fpdf2`-powered `generate_segmentation_pdf_report()` and `generate_longitudinal_pdf_report()` embedding quantitative KPIs, OpenCV/XAI visuals, trajectory plots, and research disclaimers.

### Results Overview

- **Training & Validation Convergence:** [`images/training_curves.png`](images/training_curves.png)
- **Held-Out Qualitative Segmentation & Growth Predictions:** [`images/qualitative_predictions.png`](images/qualitative_predictions.png)
- **Baseline CNN U-Net vs. Hybrid CNN-Transformer Ablation:** [`images/ablation_comparison.png`](images/ablation_comparison.png)

---

## 9. Project Structure

```text
├── configs/
│   └── config.yaml                    # Model, training, and path configuration
├── images/
│   ├── training_curves.png            # Loss, Dice, IoU, and Progression Acc curves
│   ├── qualitative_predictions.png    # Held-out segmentation & growth visual grid
│   └── ablation_comparison.png        # Baseline CNN U-Net vs Hybrid CNN-Transformer
├── scripts/
│   └── download_dataset.py            # TCGA-LGG Kaggle dataset downloader
├── src/
│   ├── data/
│   │   ├── preprocessing.py           # OpenCV ROI crop, denoising, CLAHE, 3-ch builder
│   │   └── dataset.py                 # BrainTumorSegDataset & LongitudinalTumorDataset
│   ├── models/
│   │   ├── cnn_transformer.py         # HybridCNNTransformerUNet
│   │   ├── baseline_unet.py           # BaselineCNNUNet (ablation)
│   │   ├── convlstm.py                # ConvLSTMCell & ConvLSTM2d
│   │   ├── spatiotemporal_net.py      # SpatioTemporalGrowthNet
│   │   ├── explainability.py          # Grad-CAM, Attention Gate & Temporal Saliency
│   │   ├── losses.py                  # CombinedSegmentationLoss & SpatioTemporalGrowthLoss
│   │   └── metrics.py                 # Dice, IoU, Accuracy, Boundary F1, HD95, MAE
│   ├── train.py                       # MPS/CPU training pipeline
│   ├── evaluate.py                    # Held-out test evaluation & diagnostic plots
│   ├── inference.py                   # BrainTumorPipeline, XAI & test patient helpers
│   └── report.py                      # Clinical PDF report generator (fpdf2)
├── tests/                             # Pytest verification suite
├── app.py                             # Streamlit clinical & research dashboard
├── run_pipeline.py                    # Unified CLI entry point
├── requirements.txt                   # Pinned Python dependencies
└── README.md                          # Project documentation
```
