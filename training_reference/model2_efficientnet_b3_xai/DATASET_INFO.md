# Dataset & Training Reference — Model 2: EfficientNet-B3 Multimodal Classifier & Dual-Model XAI

- **Trained By:** `paula_samy` ([paula785/bone_cancer](https://github.com/paula785/bone_cancer))
- **Dataset Used:** **BTXRD** (*Nature Scientific Data*, 2025; Figshare DOI `10.6084/m9.figshare.27865398`), using `640×640` LAB-CLAHE letterbox-padded X-rays + 5D clinical metadata (`age_z`, `gender_F`, `frontal`, `lateral`, `oblique`).
- **Held-Out Test Results (`efficientnet_evaluation_results.txt`, N=750):**
  - Accuracy: **0.86** · ROC-AUC: **0.913**
  - No Tumor: Precision `0.85`, Recall `0.86`, F1 `0.85`
  - Tumor: Precision `0.86`, Recall `0.86`, F1 `0.86`
- **Dual-Model Agreement (`dual_model_pipeline_results.txt`):**
  - **95.4% Accuracy** on agreed predictions (78.0% agreement rate across YOLOv8-Seg + EfficientNet-B3 + Grad-CAM++/Grad-CAM/Layer-CAM spatial overlap).

## Files in This Folder
- `EfficientNetB3_Training.ipynb` — Google Colab training notebook
- `logic.py` & `dual_model_pipeline.py` — Exact multimodal PyTorch architecture (`EfficientNetB3`), LAB-CLAHE preprocessing, and dual-model agreement logic
- `efficientnet_evaluation.py`, `efficientnet_evaluation_results.txt`, `dual_model_pipeline_results.txt`
