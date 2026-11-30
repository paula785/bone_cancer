# Open-Source Pre-Trained Bone Cancer Models, Training Code & BTXRD Dataset

> **Disclaimer:** Educational and research prototype only — **not** a medical device. Must not be used for clinical diagnosis or oncology treatment decisions.

This system detects, segments, and classifies **Primary Bone Tumors & Bone Cancer** (Normal vs. Benign Bone Tumor vs. Malignant Bone Cancer such as **Osteosarcoma**, **Ewing's Sarcoma**, and **Chondrosarcoma**) from clinical X-ray radiographs using **verified open-source PyTorch & YOLOv8 models**, complete with their **upstream training notebooks, evaluation scripts, and clinical metadata**.

---

## Dataset Used Across All Models: **BTXRD**

- **Official Paper:** Yao et al. (2025), *"A Radiograph Dataset for the Classification, Localization, and Segmentation of Primary Bone Tumors"*, **Nature *Scientific Data*** (DOI: [`10.1038/s41597-025-04642-w`](https://doi.org/10.1038/s41597-025-04642-w))
- **Figshare Archive:** DOI `10.6084/m9.figshare.27865398`
- **GitHub Mirrors:** [`SHUNHANYAO/BTXRD`](https://github.com/SHUNHANYAO/BTXRD) · [`psxdj6/Bone-Tumor-Classification-XAI`](https://github.com/psxdj6/Bone-Tumor-Classification-XAI) · [`MedOtter/BTXRD`](https://huggingface.co/datasets/MedOtter/BTXRD)
- **Composition (3,746 Clinical Bone X-Rays across Multi-Center Hospitals):**
  - **Normal (No Tumor):** 1,867 radiographs
  - **Benign Primary Bone Tumors:** 1,525 radiographs (osteochondroma, osteofibroma, simple/aneurysmal bone cyst, giant cell tumor, enchondroma, fibrous dysplasia)
  - **Malignant Bone Cancers:** 354 radiographs (osteosarcoma, chondrosarcoma, Ewing's sarcoma, malignant giant cell tumor, myeloma/lymphoma)
  - **Official Split IDs (`training_reference/btxrd_metadata/`):** `train_ids.txt` (2,622), `val_ids.txt` (374), `test_ids.txt` (750 held-out test images) alongside `dataset.xlsx`.

---

## Downloaded Open-Source Models (`models/`)

| Model ID in App | Architecture & Weights | Source Repository | Training Code (`training_reference/`) | Published Held-Out Test Metrics (N=750) |
|---|---|---|---|---|
| `dual_yolo_effnetb3` *(Default)* | **YOLOv8-Seg** (`YOLOv8.pt`, 23.8 MB) + **EfficientNet-B3** (`EfficientNet-B3.pt`, 41.5 MB) | [`psxdj6/Bone-Tumor-Classification-XAI`](https://github.com/psxdj6/Bone-Tumor-Classification-XAI) | `model1_yolov8_tumor_seg/` + `model2_efficientnet_b3_xai/` (`YOLOv8_Training.ipynb`, `EfficientNetB3_Training.ipynb`, `logic.py`, `dual_model_pipeline.py`) | **YOLOv8:** 86% Acc (No Tumor F1 0.89, Benign F1 0.86, Malignant F1 0.72)<br>**EfficientNet-B3:** 86% Acc, **0.913 ROC-AUC** (Tumor F1 0.86)<br>**Dual-Model Agreed Cases:** **95.4% Accuracy** (78.0% agreement rate) |
| `effnet_v2s_focal` | **EfficientNet-V2-S 3-Class Focal Loss** (`e2_focal_loss.pth`, ~82 MB) | [`Sai1012/btxrd-bone-tumor`](https://huggingface.co/spaces/Sai1012/btxrd-bone-tumor) | `model3_efficientnet_v2s_3class/app_and_architecture.py` | 3-Class Focal Loss (`Normal`, `Benign`, `Malignant`) at `384×384` |
| `effnet_v2s_metadata` | **EfficientNet-V2-S + 27-Feature Metadata Fusion (`E3`)** (`e3_roi_metadata.pth`, ~83 MB) | [`Sai1012/btxrd-bone-tumor`](https://huggingface.co/spaces/Sai1012/btxrd-bone-tumor) | `model3_efficientnet_v2s_3class/app_and_architecture.py` | Image + 27D Clinical/Anatomical Metadata (`Age`, `Gender`, `Bone`, `Joint`, `Region`, `View`) at `384×384` |

---

## Dual-Model Spatial XAI Agreement Logic (`dual_yolo_effnetb3`)
1. **YOLOv8-Seg** runs at `640×640` to segment focal bone tumor lesions and classify them as `Benign` or `Malignant` (or `No Tumor`).
2. **EfficientNet-B3** ingests the `640×640` LAB-CLAHE padded radiograph + 5D clinical context (`age`, `gender`, `frontal/lateral/oblique` view) to predict Tumor Presence and compute **Grad-CAM++** (`target_layer` = final `Conv2d` in `encoder`).
3. **Agreement Verification:** Checks both **Presence Agreement** (Detector vs. Classifier agree on Tumor vs. No Tumor) and **Spatial Location Agreement** (`Grad-CAM++ >= 0.5` overlaps `YOLOv8` pixel segmentation mask).
