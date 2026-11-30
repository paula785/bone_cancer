# Dataset & Training Reference — Model 3: EfficientNet-V2-S 3-Class Focal Loss & Metadata Suite

- **Source Space:** https://huggingface.co/spaces/Sai1012/btxrd-bone-tumor
- **Dataset Used:** **BTXRD** (*Nature Scientific Data*, 2025), classifying `Normal`, `Benign`, and `Malignant` at `384×384` RGB resolution.
- **Models Downloaded:**
  - `e2_focal_loss.pth` (`E2Model`: `efficientnet_v2_s` trained with Focal Loss to counter the Malignant class imbalance: 354/3,746 cases).
  - `e3_roi_metadata.pth` (`E3Model`: `efficientnet_v2_s` + 27-feature metadata MLP encoding `age`, `gender`, `center`, `bone`, `joint`, `region`, and `view`).
- **Additional Reference Notebooks:** Includes `MobileNetV3_Training.ipynb` and `ConvNext_training.ipynb` from `psxdj6/Bone-Tumor-Classification-XAI` for broader BTXRD model comparison.

## Files in This Folder
- `app_and_architecture.py` — Exact `E1Model`, `E2Model`, `E3Model`, 27-feature metadata encoder, and Grad-CAM code from `Sai1012/btxrd-bone-tumor`
- `MobileNetV3_Training.ipynb` & `ConvNext_training.ipynb` — Companion BTXRD training notebooks
