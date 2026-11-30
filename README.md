# BoneScan PACS · Primary Bone Tumor & Bone Cancer Detection, Segmentation & XAI

> **Disclaimer:** Educational and research prototype only. This software is **not** a medical device and must not be used for clinical cancer diagnosis or oncology treatment decisions.

An end-to-end **FastAPI PACS Oncology Web Dashboard** powered by **4 PyTorch & YOLOv8 bone tumor models trained by `paula_samy`** on **BTXRD (*Nature Scientific Data*, 2025)**, complete with **Google Colab GPU training notebooks (`notebooks/`)**, **training reference code & metadata (`training_reference/`)**, a **held-out test evaluation suite (`reports/`)**, and a **technical PDF report**.

---

## Architecture: Unified Single-Path 4-Model Pipeline (`unified_btxrd_consensus`)

Every X-ray automatically runs through one unified two-stage pipeline (no manual model switching required):

1. **Radiograph Plausibility Gate (`app/crop.py`):** Flags high-saturation non-radiograph images before inference.
2. **Stage 1 — Tumor Localization & Auto-ROI Crop (`YOLOv8-Seg`):** Segments tumor contours/boxes on `640×640` radiographs (`YOLOv8.pt`), recovers subtle low-confidence lesion ROI candidates (`conf=0.001`), and crops `384×384` lesion ROIs.
3. **Stage 2 — 4-Model Consensus & Spatial `Grad-CAM++` (`app/inference.py`):**
   - **`YOLOv8-Seg`** (`models/btxrd_yolov8/YOLOv8.pt`) — Pixel segmentation & lesion probability
   - **`EfficientNet-B3 Multimodal`** (`models/btxrd_effnet_b3/EfficientNet-B3.pt`) — `640×640` LAB-CLAHE + `5D` clinical context (`age`, `gender`, `view`) + **`Grad-CAM++`** heatmap & mask spatial-overlap check
   - **`EfficientNet-V2-S Focal Loss (E2)`** (`models/btxrd_effnet_v2s/e2_focal_loss.pth`) — `384×384` lesion ROI 3-class grading (`Normal`, `Benign`, `Malignant`)
   - **`EfficientNet-V2-S + 27D Metadata (E3)`** (`models/btxrd_effnet_v2s/e3_roi_metadata.pth`) — Fuses `384×384` lesion ROI features with 27 patient/anatomical features (`age`, `gender`, `center`, `bone`, `joint`, `region`, `view`)

---

## Dataset, Colab Notebooks & Technical Report

- **Dataset:** **BTXRD** (*A Radiograph Dataset for the Classification, Localization, and Segmentation of Primary Bone Tumors*, Yao et al., *Nature Scientific Data*, 2025, DOI `10.1038/s41597-025-04642-w` · Figshare `10.6084/m9.figshare.27865398`) — `3,746` clinical radiographs (`1,867 Normal`, `1,525 Benign`, `354 Malignant`) split into `train_ids.txt` (`2,622`), `val_ids.txt` (`374`), and held-out `test_ids.txt` (`750`).
- **Google Colab Training Notebooks:** [`notebooks/`](notebooks/README.md) (`01_YOLOv8_Seg_Bone_Tumor_Training.ipynb`, `02_EfficientNetB3_Multimodal_XAI_Training.ipynb`, `03_EfficientNetV2S_FocalLoss_E2_Training.ipynb`, `04_EfficientNetV2S_Metadata27D_E3_Training.ipynb`)
- **Training Reference & Metadata:** [`training_reference/`](docs/MODELS_AND_DATASETS.md) and [`docs/MODELS_AND_DATASETS.md`](docs/MODELS_AND_DATASETS.md)
- **Evaluation Report & PDF:** [`reports/EVALUATION_REPORT.md`](reports/EVALUATION_REPORT.md) and [`reports/BoneScan_PACS_Technical_Report.pdf`](reports/BoneScan_PACS_Technical_Report.pdf)

---

## Quick Start

### Option A — 1-Click Launch on Windows
Double-click **[Start_BoneCancer_App.bat](Start_BoneCancer_App.bat)** (or run `python run_app.py`).
- All 4 `paula_samy` trained checkpoints (`~230 MB`, tracked via Git LFS in [`paula785/bone_cancer`](https://github.com/paula785/bone_cancer)) are verified by `scripts/download_models.py` and downloaded automatically if missing on disk.
- Starts FastAPI + the Web PACS UI and opens **[http://127.0.0.1:8000](http://127.0.0.1:8000)**.
- Closing the terminal window (or pressing `Ctrl+C`) shuts down the server cleanly and unloads all 4 models from memory.

### Option B — Manual Terminal Commands
```powershell
pip install -r requirements.txt
python scripts/download_models.py
python run_app.py
```

---

## Evaluation, Benchmarking & Automated Tests

```powershell
# Run held-out BTXRD evaluation (N = 60 from test_ids.txt) & generate charts
python scripts/evaluate_models.py

# Regenerate the 8-page PDF technical & benchmark report
python scripts/generate_pdf_report.py

# Run unit, API, 6-sample accuracy, benchmark & clean shutdown tests
python -m unittest discover -s tests -v
```
