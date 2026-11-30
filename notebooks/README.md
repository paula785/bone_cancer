# BoneScan PACS — Google Colab Training Notebooks (`notebooks/`)

These 4 Google Colab (`GPU T4`) notebooks reproduce training for every checkpoint in `BoneScan PACS` on the **BTXRD** dataset (*Nature Scientific Data*, 2025; Yao et al., DOI `10.1038/s41597-025-04642-w`), using exact model architectures matching [`app/inference.py`](../app/inference.py) and [`src/preprocessing.py`](../src/preprocessing.py).

| Notebook | Model Trained | Key Features | Exported File -> Local Target Path |
| :--- | :--- | :--- | :--- |
| `01_YOLOv8_Seg_Bone_Tumor_Training.ipynb` | **Model 1: `YOLOv8-Seg`** | `640×640` LAB-CLAHE + polygon segmentation + Albumentations | `YOLOv8.pt` -> `models/btxrd_yolov8/YOLOv8.pt` |
| `02_EfficientNetB3_Multimodal_XAI_Training.ipynb` | **Model 2: `EfficientNet-B3 Multimodal`** | `640×640` LAB-CLAHE + `5D` Context MLP (`Age, Sex, View`) + Grad-CAM++ target | `EfficientNet-B3.pt` -> `models/btxrd_effnet_b3/EfficientNet-B3.pt` |
| `03_EfficientNetV2S_FocalLoss_E2_Training.ipynb` | **Model 3A: `EfficientNet-V2-S Focal (E2)`** | `384×384` Lesion ROI crops + 3-Class Focal Loss (`gamma=2.0`) | `e2_focal_loss.pth` -> `models/btxrd_effnet_v2s/e2_focal_loss.pth` |
| `04_EfficientNetV2S_Metadata27D_E3_Training.ipynb` | **Model 3B: `EfficientNet-V2-S + 27D Metadata (E3)`** | `384×384` Lesion ROI crops + `27D` anatomical/clinical MLP | `e3_roi_metadata.pth` + `metadata_config.json` -> `models/btxrd_effnet_v2s/` |

## How to Run in Google Colab
1. Open [Google Colab](https://colab.research.google.com/), upload any notebook from `notebooks/`, and select **Runtime -> Change runtime type -> T4 GPU**.
2. Run cells from top to bottom (automatically fetches BTXRD splits & metadata or mounts Google Drive if `USE_DRIVE = True`).
3. Download the exported weight file(s) from `/content/btxrd_work/exported_models/` into the matching folder under `d:\bone_peoject_2\models\`.
