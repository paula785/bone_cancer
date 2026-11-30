# BoneScan PACS · Primary Bone Tumor & Bone Cancer Detection, Segmentation & XAI

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-PACS%20API-009688?logo=fastapi&logoColor=white)
![YOLOv8-Seg](https://img.shields.io/badge/YOLOv8--Seg-Tumor%20Segmentation-0284C7)
![Dataset](https://img.shields.io/badge/Dataset-BTXRD%20(Nature%20Sci%20Data%202025)-1D4ED8)
![Trained By](https://img.shields.io/badge/Trained%20By-paula__samy-047857)

> **Medical Disclaimer:** Educational and research prototype only. This software is **not** a medical device and must not be used for clinical cancer diagnosis or oncology treatment decisions.

**BoneScan PACS** is an end-to-end **FastAPI PACS Oncology Web Dashboard** powered by **4 PyTorch & YOLOv8 bone tumor models trained by [`paula_samy`](https://github.com/paula785/bone_cancer)** on the multi-center **BTXRD** dataset (*Nature Scientific Data*, 2025). It performs automatic **3-class primary bone lesion triage** (`Normal`, `Benign Bone Tumor`, `Malignant Bone Cancer` — including **Osteosarcoma**, **Chondrosarcoma**, and **Ewing's Sarcoma**), pixel-level tumor segmentation, subtle-lesion ROI recovery, clinical metadata fusion, and spatial `Grad-CAM++` verification.

---

## Live Web PACS Dashboard

![BoneScan PACS Live Web UI](reports/ui_screenshot_live.png)

---

## System Architecture: Unified 4-Model Pipeline (`unified_btxrd_consensus`)

![BoneScan PACS Architecture](reports/system_architecture.png)

Every radiograph runs automatically through a single unified two-stage pipeline in [`app/inference.py`](app/inference.py) (no manual model switching required):

1. **Radiograph Plausibility Gate ([`app/crop.py`](app/crop.py)):** Checks RGB channel variance and saturation before inference to warn on non-radiograph images.
2. **Stage 1 — Tumor Localization & Subtle-ROI Recovery (`YOLOv8-Seg`):** Segments tumor masks and bounding boxes on `640×640` radiographs (`YOLOv8.pt`), recovers subtle low-confidence lesion candidates (`conf=0.001`), and crops `384×384` lesion ROIs with a 20% context margin.
3. **Stage 2 — 4-Model Consensus & Spatial `Grad-CAM++`:**
   - **`YOLOv8-Seg`** (`models/btxrd_yolov8/YOLOv8.pt`) — Pixel segmentation mask, bounding box, and lesion probabilities (`Benign` / `Malignant`)
   - **`EfficientNet-B3 Multimodal`** (`models/btxrd_effnet_b3/EfficientNet-B3.pt`) — `640×640` LAB-CLAHE radiograph + `5D` clinical context (`age`, `gender`, `frontal/lateral/oblique` view) + **`Grad-CAM++`** heatmap & mask spatial-overlap check (`CAM >= 0.45` overlapping `YOLOv8` mask)
   - **`EfficientNet-V2-S Focal Loss (E2)`** (`models/btxrd_effnet_v2s/e2_focal_loss.pth`) — `384×384` lesion ROI 3-class grading trained with Focal Loss to counter the 9.5% Malignant class imbalance
   - **`EfficientNet-V2-S + 27D Metadata (E3)`** (`models/btxrd_effnet_v2s/e3_roi_metadata.pth`) — Fuses `384×384` lesion ROI features with 27 patient/anatomical features (`age`, `gender`, `center`, `bone`, `joint`, `region`, `view`)

---

## Models Trained by `paula_samy` (`models/` via Git LFS)

| Model | Checkpoint Path | Size | Architecture & Input | System Role |
|---|---|---:|---|---|
| **YOLOv8-Seg** | [`models/btxrd_yolov8/YOLOv8.pt`](models/btxrd_yolov8/YOLOv8.pt) | 23.8 MB | YOLOv8s-Seg (`640×640` RGB) | Tumor localization, pixel mask & ROI cropping |
| **EfficientNet-B3 Multimodal** | [`models/btxrd_effnet_b3/EfficientNet-B3.pt`](models/btxrd_effnet_b3/EfficientNet-B3.pt) | 41.5 MB | `timm` `efficientnet_b3` + 5D Context MLP (`640×640` LAB-CLAHE) | Global tumor screening & spatial `Grad-CAM++` |
| **EfficientNet-V2-S Focal (E2)** | [`models/btxrd_effnet_v2s/e2_focal_loss.pth`](models/btxrd_effnet_v2s/e2_focal_loss.pth) | 81.6 MB | `torchvision` `efficientnet_v2_s` (`384×384` Lesion ROI) | Image-only 3-class ROI grading |
| **EfficientNet-V2-S 27D Metadata (E3)** | [`models/btxrd_effnet_v2s/e3_roi_metadata.pth`](models/btxrd_effnet_v2s/e3_roi_metadata.pth) + [`metadata_config.json`](models/btxrd_effnet_v2s/metadata_config.json) | 82.9 MB | `efficientnet_v2_s` + 27D Metadata MLP (`384×384` ROI + 27D) | Metadata-aware 3-class oncology grading |

Detailed model specifications and training artifacts are documented in [`docs/MODELS_AND_DATASETS.md`](docs/MODELS_AND_DATASETS.md) and [`training_reference/`](training_reference/).

---

## Held-Out Benchmark Results (`BTXRD test_ids.txt`, N = 60, 0% Leakage)

Evaluated strictly on `60` balanced held-out clinical radiographs (`20 Normal · 20 Benign · 20 Malignant`) from [`training_reference/btxrd_metadata/test_ids.txt`](training_reference/btxrd_metadata/test_ids.txt):

| Pipeline | 3-Class Acc | Macro F1 | Macro ROC-AUC | Binary Tumor Acc | Binary Specificity | Malignant Recall |
|---|---:|---:|---:|---:|---:|---:|
| Model 1: `YOLOv8-Seg` | 83.33% | 0.8309 | 0.9112 | 93.33% | 95.00% | 65.00% |
| Model 1+2: `Dual-Model` (`YOLOv8` + `EffNet-B3`) | 78.33% | 0.7888 | 0.9092 | 90.00% | 75.00% | 65.00% |
| Model 3A: `EfficientNet-V2-S` Focal (`E2 + ROI`) | 70.00% | 0.6946 | 0.8692 | 93.33% | 95.00% | 60.00% |
| Model 3B: `EfficientNet-V2-S` 27D Metadata (`E3 + ROI`) | 76.67% | 0.7630 | 0.8717 | 93.33% | 95.00% | 65.00% |
| **Unified 4-Model Pipeline (`unified_btxrd_consensus`)** | **88.33%** | **0.8810** | **0.9517** | **96.67%** | **100.00%** | **90.00%** |

| Benchmark Comparison | ROC Curves |
|---|---|
| ![Benchmark Comparison](reports/benchmark_comparison.png) | ![ROC Curves](reports/roc_curves.png) |

Full metrics, confusion matrices, and the 8-page technical report are available in [`reports/EVALUATION_REPORT.md`](reports/EVALUATION_REPORT.md) and [`reports/BoneScan_PACS_Technical_Report.pdf`](reports/BoneScan_PACS_Technical_Report.pdf).

---

## Quick Start

### 1. Clone with Git LFS (includes all 4 `paula_samy` checkpoints)
```powershell
git lfs install
git clone https://github.com/paula785/bone_cancer.git
cd bone_cancer
git lfs pull
```

### 2. Option A — 1-Click Launch on Windows
Double-click **[`Start_BoneCancer_App.bat`](Start_BoneCancer_App.bat)** (or run `python run_app.py`).
- Verifies all 4 `paula_samy` trained checkpoints (`~230 MB`, tracked via Git LFS) via [`scripts/download_models.py`](scripts/download_models.py) and downloads any missing file automatically.
- Starts FastAPI + the Web PACS UI and opens **[http://127.0.0.1:8000](http://127.0.0.1:8000)**.
- Closing the terminal window (or pressing `Ctrl+C`) shuts down the server cleanly and unloads all 4 models from memory.

### 3. Option B — Manual Terminal Commands
```powershell
pip install -r requirements.txt
python scripts/download_models.py
python run_app.py
```

---

## FastAPI Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Serves the BoneScan PACS Web UI ([`static/index.html`](static/index.html)) |
| `GET` | `/api/health` | Health check (`{"status": "ok"}`) |
| `GET` | `/api/status` | Loaded model status, errors, and quick-sample count |
| `GET` | `/api/models` | Catalog metadata for `unified_btxrd_consensus` |
| `GET` | `/api/samples` | Lists the 6 held-out BTXRD quick samples in [`static/samples/`](static/samples/) |
| `POST` | `/api/analyze` | Runs the unified 4-model pipeline + `Grad-CAM++` on an uploaded X-ray or `sample_id` |
| `POST` | `/api/reload-model` | Reloads all 4 checkpoints from `models/` |

---

## Training Notebooks, Evaluation, PDF Report & Tests

Reference training notebooks and code are tracked in [`training_reference/`](training_reference/), and reproducible Google Colab (`T4 GPU`) training notebooks can be generated locally into `notebooks/` (`gitignored`):

```powershell
# Generate the 4 Google Colab training notebooks under notebooks/
python scripts/build_colab_notebooks.py

# Run held-out BTXRD evaluation (N = 60 from test_ids.txt) & generate charts
python scripts/evaluate_models.py

# Regenerate the technical & benchmark PDF report
python scripts/generate_pdf_report.py

# Run unit, API, 6-sample accuracy, benchmark & clean shutdown tests
python -m unittest discover -s tests -v
```

---

## Repository Structure

```text
bone_cancer/
├── app/                     # FastAPI backend, unified 4-model inference, YOLO ROI cropper & triage
├── src/                     # LAB-CLAHE preprocessing, 5D/27D metadata encoders & Grad-CAM++
├── static/                  # Dark Web PACS UI + 6 held-out BTXRD quick samples
├── models/                  # 4 paula_samy trained checkpoints (Git LFS) + metadata_config.json
├── training_reference/      # Training notebooks, dataset prep, evaluation scripts & BTXRD splits
├── scripts/                 # Checkpoint verifier, Colab notebook builder, evaluator & PDF generator
├── reports/                 # Evaluation metrics JSON/MD, 300-DPI charts & Technical PDF Report
├── docs/                    # Model & dataset specification (MODELS_AND_DATASETS.md)
├── tests/                   # Automated unit, API, sample accuracy & lifespan shutdown tests
├── run_app.py               # Launcher with stale-port cleanup & graceful model unload
└── Start_BoneCancer_App.bat # Windows 1-click launcher
```

---

## Dataset Citation & Author

- **Trained & Developed By:** **`paula_samy`** — [`https://github.com/paula785/bone_cancer`](https://github.com/paula785/bone_cancer)
- **Dataset:** Yao, S., et al. (2025). *A Radiograph Dataset for the Classification, Localization, and Segmentation of Primary Bone Tumors (BTXRD)*. **Nature *Scientific Data*** — DOI: [`10.1038/s41597-025-04642-w`](https://doi.org/10.1038/s41597-025-04642-w) · Figshare: `10.6084/m9.figshare.27865398` (`3,746` clinical radiographs: `1,867 Normal`, `1,525 Benign`, `354 Malignant`; `2,622 Train`, `374 Val`, `750 Test`).
