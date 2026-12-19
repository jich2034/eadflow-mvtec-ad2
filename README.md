# Multi-Scale EADFlow for High-Resolution Anomaly Detection (MVTec AD 2)

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![Lightning](https://shields.io/badge/PyTorch%20Lightning-2.x-792EE5?logo=lightning&logoColor=white)
![GPU](https://shields.io/badge/GPU-GTX%201050%20Ti%20(4GB)-76B900?logo=nvidia&logoColor=white)

**This is a lightweight anomaly detection pipeline for ultra-high-resolution industrial images (`4224 × 1056 px`) based on **Edge-Enhanced and Dual-Attention Normalizing Flow (EADFlow)**.
It is designed to run even on entry-level GPUs (**4 GB VRAM**) and achieves detection of extremely fine scratches on **MVTec AD 2 (`sheet_metal`)** while maintaining robustness against environmental variations (such as changes in lighting and positional shifts).

---

## Key Features

* **Lightweight Backbone (`VGG16_GAP`)**: By eliminating fully connected layers and freezing them (fixing `eval`), VRAM consumption is reduced to approximately `0.4–0.6 GB`.
* **Training Stabilization (`EADFlowNeck` + Bounded `FlowHead`)**: Prevents mode collapse (z → 0 contraction) characteristic of normalized flow networks by utilizing Frequency Edge Detection and Amplification (FDEAM), dual attention (FLGAttention), `BatchNorm2d`, and a bounded scale transformation (`exp(2.0 * tanh(s))`).
* **Boundary Noise Removal Inference (`trim=32`)**: After mirror padding segmentation, the outer `32 px` derived from convolution padding is discarded, and only the central `192 × 192 px` is combined using overlapping average.
* **Multiscale Hybrid Fusion**: `Stage 2 (128ch)`, which is strong at detecting fine line locations, and `Stage 3 (256ch)`, which excels at suppressing wide-area background noise, are fused via addition and multiplication, and the result is evaluated based on the integral of abnormal energy within the dynamic ROI.

---

## Architecture Overview

![Pipeline Diagram](docs/pipeline_diagram.png)

---

## Benchmark Results on MVTec AD 2 `sheet_metal`

These are evaluation results for `test_public` (114 images total: including standard conditions `regular`, overexposure, underexposure, and positional shifts `shift_1–3`).

| Evaluation Conditions | Image AUROC | Image F1 (Operational Threshold) | Image F1-max | Precision / Recall | Pixel AUROC | Pixel F1-max |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Standard Conditions (only `regular`)** | **0.9417** | **0.9655** | **0.9655** | **1.0000 / 0.9333** | — | **0.4147** |
| **All conditions (including variation and positional shifts)** | **0.8574** | **0.8623** | **0.9180** | **0.9351 / 0.8000** | **0.8049** | **0.3326** |

> **Note**: The operational thresholds (`pixel_th`, `image_th`) are automatically calibrated from the normal data (`good_regular`) in `test_public`.

---

## Qualitative Detection Result (Visualization)

Below is a detection example on `bad_003_regular.png` (`test_public`). Despite severe surface textures and boundary edges, the multi-scale pipeline isolates the micro-scratch cleanly in a single bounding box (`Regions: 1`).

![Detection Result on bad_003_regular](docs/sample_bad_003_regular.png)

## Directory Structure

```text
eadflow/
├── README.md                      # Project overview and usage instructions
├── .gitignore                     # Settings to exclude large files (.ckpt, .npy, data/)
├── requirements.txt               # List of required libraries
│
├── src/
│   ├── __init__.py
│   ├── model.py                   # Model structure definitions (VGG16_GAP, EADFlowNeck, FlowHead, ThermalGuard)
│   │
│   ├── train/
│   │   ├── __init__.py
│   │   ├── train_stage2_robust.py # Stage 2 (128ch) Robust Training (Best: epoch=01)
│   │   └── train_stage3_robust.py # Stage 3 (256ch) Robust Training (Best: epoch=02)
│   │
│   └── infer/
│       ├── __init__.py
│       ├── select_best_ckpt.py    # Comparison and selection of checkpoints by epoch
│       ├── predict.py             # Single-stage high-resolution patch inference (outputs .npy files)
│       ├── fuse_and_evaluate.py   # Multiscale fusion & AUROC/AU-PRO calculation
│       ├── eval_f1_metrics.py     # Image / Pixel F1-score & F1-max evaluation
│       └── predict_test_private.py # Batch inference on unknown data (test_private); outputs CSV, masks, and red boxes
│
├── tools/                         # Scripts for generating figures and charts for slides and papers
│   ├── make_pipeline_diagram.py   # Generate an overall system flowchart
│   └── make_auroc_chart.py        # Generate a graph showing accuracy trends at each stage
│
└── docs/                          # Images for documentation and raw data for draw.io
    ├── pipeline_diagram.png
    ├── auroc_progression.png
    ├── sample_bad_003_regular.png
    ├── eadflow_architecture.drawio
    └── eadflow_modules_detail.drawio
```

---

## Quick Start (Usage)

Please **run all commands from the project root (`eadflow-mvtec-ad2/`) with the `-m` option**.

### 1. Setting Up the Environment (Installation)
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Dataset Setup
Set up the MVTec AD 2 `sheet_metal` dataset with the following structure:
```text
data/mvtec_ad_2/sheet_metal/
├── train/good/
├── test_public/
└── test_private/
```

### 3. Training
```bash
# Training for Stage 2 (fine-line scratch detection)
python -m src.train.train_stage2_robust.py

# Training for Stage 3 (wide-area background suppression)
python -m src.train.train_stage3_robust.py
```

### 4. Inference, Multiscale Fusion, and Evaluation
```bash
# 1. Select the best model by epoch (optional)
python -m src.infer.select_best_ckpt.py

# 2. Individual inference for each stage (outputs .npy files)
python -m src.infer.predict.py

# 3. Multiscale fusion and AUROC / AU-PRO / F1 evaluation
python -m src.infer.fuse_and_evaluate.py
python -m src.infer.eval_f1_metrics.py

# 4. Batch inference on unknown data (test_private) with CSV, masking, and red-box visualization output
python -m src.infer.predict_test_private.py

Translated with DeepL.com (free version)
```

---

## References

1. L. Heckler-Kram et al., *"The MVTec AD 2 Dataset: Advanced Scenarios for Unsupervised Anomaly Detection,"* arXiv:2503.21622, 2025.
2. J. Yu et al., *"FastFlow: Unsupervised Anomaly Detection and Localization via 2D Normalizing Flows,"* arXiv:2111.07677, 2021.
