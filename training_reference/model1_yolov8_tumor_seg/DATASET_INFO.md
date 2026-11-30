# Dataset & Training Reference — Model 1: YOLOv8-Seg Bone Tumor Detector & Segmenter

- **Trained By:** `paula_samy` ([paula785/bone_cancer](https://github.com/paula785/bone_cancer))
- **Dataset Used:** **BTXRD** (*A Radiograph Dataset for the Classification, Localization, and Segmentation of Primary Bone Tumors*, Yao et al., *Nature Scientific Data*, 2025; Figshare DOI `10.6084/m9.figshare.27865398`)
- **Dataset Scope:** 3,746 clinical bone radiographs (1,867 Normal · 1,525 Benign · 354 Malignant) split into 2,622 Train (`train_ids.txt`), 374 Val (`val_ids.txt`), and 750 Held-Out Test (`test_ids.txt`).
- **Held-Out Test Results (`yolo_evaluation_results.txt`, N=750):**
  - Overall Accuracy: **0.86**
  - No Tumor: Precision `0.85`, Recall `0.95`, F1 `0.89`
  - Benign Tumor: Precision `0.89`, Recall `0.82`, F1 `0.86`
  - Malignant Cancer: Precision `0.84`, Recall `0.63`, F1 `0.72`

## Files in This Folder
- `YOLOv8_Training.ipynb` — Google Colab YOLOv8 segmentation training notebook
- `create_yolo_dataset.py` — Converts BTXRD JSON/polygon annotations into YOLO multi-class segmentation dataset
- `yolo_evaluation.py` & `yolo_evaluation_results.txt` — Official held-out test evaluation script & output
