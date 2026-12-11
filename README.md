# AquaSentinel: An AI-Based Underwater Metallic Infrastructure Defect Detection and Condition Monitoring System

## 1. Problem Statement & Scope

Underwater metallic structures such as submerged pipelines, steel supports, and offshore platforms are difficult to inspect visually. Poor underwater visibility, colour attenuation, backscatter, uneven illumination, blur, and image noise can obscure or distort corrosion, cracks, and protective coating damage.

**AquaSentinel** is a **software-only, local CPU-compatible Python/Streamlit application** that:
1. Enhances underwater inspection images while preserving defect details.
2. Detects and segments visible metallic infrastructure defects using a PyTorch U-Net.
3. Monitors condition changes across stored inspections using local SQLite persistence.
4. Generates downloadable PDF inspection reports.

### Strict Project Scope
- **Domain:** Underwater metallic infrastructure only (pipelines, steel supports, submerged metal surfaces).
- **Execution:** Software-only, local execution on Windows 11 CPU (8 GB RAM compatible).
- **Excluded:** Physical hardware/AUV construction, marine-life or general underwater object detection, paid cloud APIs or external inference keys.

---

## 2. Project Objectives Implemented

1. **Objective 1 — Underwater Image Enhancement (`modules/enhancement.py`)**
   - Controlled gray-world colour correction, gamma correction, multi-scale LAB CLAHE, edge-preserving bilateral denoising, and unsharp-mask detail sharpening.
   - Before-and-after visual comparison, zoom inspection (`1.0x–4.0x` with X/Y panning), Laplacian blur & contrast quality assessment with warnings, structural edge overlay, preliminary HSV rust-colour candidate preview, and PNG exports.
2. **Objective 2 — AI-Based Metallic Infrastructure Defect Detection (`models/Unet_model.py`, `modules/inference.py`, `modules/evaluation.py`, `train.py`)**
   - Lightweight CPU-friendly PyTorch U-Net (`base_channels=16`, ~1.94M parameters) predicting 4 semantic classes:
     - `0`: Background / Normal surface
     - `1`: Corrosion
     - `2`: Crack
     - `3`: Protective coating damage
   - Colour-coded defect overlay, pixel area & percentage calculation, un-calibrated softmax confidence indicator, and held-out test split evaluation (Pixel Accuracy, Precision, Recall, F1-score, Dice coefficient, IoU).
3. **Objective 3 — Condition Monitoring (`modules/database.py`, `modules/monitoring.py`)**
   - Local SQLite storage (`database/aquasentinel.db`) saving inspection metadata, original/enhanced/mask/overlay images, defect areas, and image quality warnings.
   - Inspection history browser, side-by-side comparison of baseline vs. current inspections, comparability checks (`Directly Comparable`, `Approximate Comparison`, `Not Directly Comparable`), and chronological defect-area trends.
4. **Objective 4 — Integrated Application & PDF Reporting (`app.py`, `modules/reporting.py`)**
   - Unified 8-section Streamlit interface (`Dashboard`, `Image Enhancement`, `AI Defect Detection`, `Condition Monitoring`, `Inspection History`, `Inspection Comparison`, `Evaluation Metrics`, `Inspection Reports`).
   - Downloadable ReportLab PDF inspection reports with embedded visuals, measurements, quality warnings, comparisons, follow-up precautions, and engineering disclaimers.

---

## 3. Directory Structure

```text
AquaSentinel/
├── app.py                        # Integrated 8-section Streamlit application
├── train.py                      # CPU U-Net training & held-out test evaluation script
├── verify_processed_dataset.py   # Validates train/val/test splits & cross-split uniqueness
├── requirements.txt              # Python dependencies
├── README.md                     # Project documentation
├── models/
│   ├── __init__.py
│   └── Unet_model.py             # Lightweight 4-class PyTorch U-Net
├── modules/
│   ├── __init__.py
│   ├── enhancement.py            # Objective 1 underwater enhancement & quality metrics
│   ├── dataset.py                # PyTorch Dataset loader for 256x256 image-mask pairs
│   ├── evaluation.py             # Confusion-matrix Precision, Recall, F1, Dice, IoU, Accuracy
│   ├── inference.py              # Checkpoint loading, 4-class inference, overlay & stats
│   ├── database.py               # SQLite persistence layer
│   ├── monitoring.py             # Inspection storage, comparability checks & trend builder
│   └── reporting.py              # ReportLab PDF inspection report generator
├── scripts/
│   ├── verify_dataset.py         # Verifies raw synthetic image-mask pairs
│   └── prepare_dataset.py        # Splits 500 pairs into 350 train / 75 val / 75 test
├── custom_dataset/
│   ├── raw/                      # synthetic_images/ (500), real_images/
│   ├── annotations/              # synthetic_masks/ (500), real_masks/
│   ├── processed/                # train/, validation/, test/ + dataset_manifest.csv
│   └── dataset_info/
├── saved_models/
│   ├── aquasentinel_unet.pth     # Trained U-Net checkpoint
│   ├── training_history.json     # Per-epoch training/validation loss & Dice history
│   └── evaluation_metrics.json   # Held-out synthetic test split metrics
├── output/
│   ├── originals/
│   ├── enhanced_images/
│   ├── predictions/
│   └── reports/
└── database/
    └── aquasentinel.db           # Local SQLite database
```

---

## 4. Installation & Setup (Windows 11 / CPU)

```powershell
python -m pip install -r requirements.txt
```

> **Windows Controlled Folder Access Note:** If Windows Ransomware Protection (Controlled Folder Access) is enabled, avoid placing the project inside protected folders such as `OneDrive\Documents\Desktop` unless `python.exe` is explicitly allowed; otherwise Windows blocks Python from writing processed dataset files, `.pth` checkpoints, and SQLite records.

---

## 5. Dataset Preparation, Training & Application Execution

1. **Verify raw pairs & build `train` / `validation` / `test` splits (350 / 75 / 75):**
   ```powershell
   python scripts\verify_dataset.py
   python scripts\prepare_dataset.py
   python verify_processed_dataset.py
   ```
2. **Verify dataset loader & model:**
   ```powershell
   python modules\dataset.py
   python models\Unet_model.py
   python modules\evaluation.py
   ```
3. **Train the 4-class CPU U-Net and evaluate on the 75-image test split:**
   ```powershell
   python train.py --epochs 8
   ```
4. **Launch the integrated Streamlit application:**
   ```powershell
   streamlit run app.py
   ```

---

## 6. Dataset Provenance, Limitations & Disclaimer

- **Synthetic Dataset Limitation:** The 500 image-mask pairs in `custom_dataset/raw/synthetic_images/` are procedurally generated synthetic illustrations, **not** genuine underwater inspection photographs. Test metrics reported in `Evaluation Metrics` reflect performance on the 75 held-out synthetic test images only and do not establish real-world accuracy without annotated real-world inspection data.
- **Condition Monitoring Limitation:** Pixel-area changes across inspections depend on camera standoff, viewing angle, lighting, and segmentation consistency. AquaSentinel **does not** compute physical corrosion rates, remaining structural life, or failure dates.
- **Advisory Use Only:** Outputs are intended for preliminary visual inspection and college demonstration purposes and must be reviewed by a qualified engineer before maintenance decisions.
