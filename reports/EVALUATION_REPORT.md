# BoneScan PACS — Complete Real-Dataset Evaluation Report (BTXRD)

> **Held-Out Real Clinical X-Ray Benchmark:** 60 radiographs (20 Normal · 20 Benign Bone Tumor · 20 Malignant Bone Cancer) selected strictly from `training_reference/btxrd_metadata/test_ids.txt` (**0% training overlap**).

## 1. Overall 3-Class Classification, Agreement & Discrimination Metrics

| Pipeline | Accuracy | Balanced Acc | Macro Prec | Macro Recall | Macro Spec | Macro F1 | Weighted F1 | Macro ROC-AUC | Macro PR-AUC | Cohen Kappa | MCC | Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Model 1: `YOLOv8-Seg` (Detector & Segmenter) | 83.33% | 83.33% | 0.8612 | 0.8333 | 91.67% | 0.8309 | 0.8309 | 0.9112 | 0.8182 | 0.7500 | 0.7625 | 325.2 |
| Model 1+2: `Dual-Model` (`YOLOv8-Seg` + `EfficientNet-B3`) | 78.33% | 78.33% | 0.8501 | 0.7833 | 89.17% | 0.7888 | 0.7888 | 0.9092 | 0.8872 | 0.6750 | 0.7028 | 939.4 |
| Model 3A: `EfficientNet-V2-S` Focal (`E2 + YOLO ROI`) | 70.00% | 70.00% | 0.6916 | 0.7000 | 85.00% | 0.6946 | 0.6946 | 0.8692 | 0.7731 | 0.5500 | 0.5509 | 511.1 |
| Model 3B: `EfficientNet-V2-S` + 27D Metadata (`E3 + YOLO ROI`) | 76.67% | 76.67% | 0.7620 | 0.7667 | 88.33% | 0.7630 | 0.7630 | 0.8717 | 0.7689 | 0.6500 | 0.6511 | 509.6 |
| **Unified 4-Model Pipeline** (`YOLOv8-Seg` + `EffNet-B3` + `E2` + `E3`) | 88.33% | 88.33% | 0.8883 | 0.8833 | 94.17% | 0.8810 | 0.8810 | 0.9517 | 0.9214 | 0.8250 | 0.8292 | 1423.3 |

## 2. Binary Tumor Screening (`Tumor vs. Normal`) & Oncology Safety Metrics

| Pipeline | Tumor Acc | Tumor F1 | Sensitivity | Specificity | PPV | NPV | FPR | FNR | Binary ROC-AUC | Binary PR-AUC | Mal Missed as Normal |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Model 1: `YOLOv8-Seg` (Detector & Segmenter) | 93.33% | 0.9487 | 92.50% | 95.00% | 97.37% | 86.36% | 5.00% | 7.50% | 0.9594 | 0.9743 | 1/20 (5.0%) |
| Model 1+2: `Dual-Model` (`YOLOv8-Seg` + `EfficientNet-B3`) | 90.00% | 0.9286 | 97.50% | 75.00% | 88.64% | 93.75% | 25.00% | 2.50% | 0.9587 | 0.9806 | 0/20 (0.0%) |
| Model 3A: `EfficientNet-V2-S` Focal (`E2 + YOLO ROI`) | 93.33% | 0.9487 | 92.50% | 95.00% | 97.37% | 86.36% | 5.00% | 7.50% | 0.9375 | 0.9570 | 1/20 (5.0%) |
| Model 3B: `EfficientNet-V2-S` + 27D Metadata (`E3 + YOLO ROI`) | 93.33% | 0.9487 | 92.50% | 95.00% | 97.37% | 86.36% | 5.00% | 7.50% | 0.9487 | 0.9769 | 1/20 (5.0%) |
| **Unified 4-Model Pipeline** (`YOLOv8-Seg` + `EffNet-B3` + `E2` + `E3`) | 96.67% | 0.9744 | 95.00% | 100.00% | 100.00% | 90.91% | 0.00% | 5.00% | 0.9750 | 0.9908 | 1/20 (5.0%) |
| `EfficientNet-B3` (Binary Classifier Only) | 90.00% | 0.9286 | 97.50% | 75.00% | 88.64% | 93.75% | 25.00% | 2.50% | 0.9587 | 0.9806 | N/A |

## 3. Per-Class Clinical Performance (`Normal`, `Benign`, `Malignant`)

| Pipeline | Class | Precision (PPV) | Recall (Sens) | Specificity | NPV | F1-Score | OvR ROC-AUC | PR-AUC | Support |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Model 1: `YOLOv8-Seg` (Detector & Segmenter) | Normal | 0.8636 | 95.00% | 92.50% | 97.37% | 0.9048 | 0.9594 | 0.8621 | 20 |
| Model 1: `YOLOv8-Seg` (Detector & Segmenter) | Benign | 0.7200 | 90.00% | 82.50% | 94.29% | 0.8000 | 0.8588 | 0.7258 | 20 |
| Model 1: `YOLOv8-Seg` (Detector & Segmenter) | Malignant | 1.0000 | 65.00% | 100.00% | 85.11% | 0.7879 | 0.9156 | 0.8667 | 20 |
| Model 1+2: `Dual-Model` (`YOLOv8-Seg` + `EfficientNet-B3`) | Normal | 0.9375 | 75.00% | 97.50% | 88.64% | 0.8333 | 0.9587 | 0.9219 | 20 |
| Model 1+2: `Dual-Model` (`YOLOv8-Seg` + `EfficientNet-B3`) | Benign | 0.6129 | 95.00% | 70.00% | 96.55% | 0.7451 | 0.9213 | 0.8729 | 20 |
| Model 1+2: `Dual-Model` (`YOLOv8-Seg` + `EfficientNet-B3`) | Malignant | 1.0000 | 65.00% | 100.00% | 85.11% | 0.7879 | 0.8475 | 0.8667 | 20 |
| Model 3A: `EfficientNet-V2-S` Focal (`E2 + YOLO ROI`) | Normal | 0.8636 | 95.00% | 92.50% | 97.37% | 0.9048 | 0.9375 | 0.8872 | 20 |
| Model 3A: `EfficientNet-V2-S` Focal (`E2 + YOLO ROI`) | Benign | 0.6111 | 55.00% | 82.50% | 78.57% | 0.5789 | 0.8300 | 0.6997 | 20 |
| Model 3A: `EfficientNet-V2-S` Focal (`E2 + YOLO ROI`) | Malignant | 0.6000 | 60.00% | 80.00% | 80.00% | 0.6000 | 0.8400 | 0.7325 | 20 |
| Model 3B: `EfficientNet-V2-S` + 27D Metadata (`E3 + YOLO ROI`) | Normal | 0.8636 | 95.00% | 92.50% | 97.37% | 0.9048 | 0.9487 | 0.8858 | 20 |
| Model 3B: `EfficientNet-V2-S` + 27D Metadata (`E3 + YOLO ROI`) | Benign | 0.7000 | 70.00% | 85.00% | 85.00% | 0.7000 | 0.8063 | 0.7506 | 20 |
| Model 3B: `EfficientNet-V2-S` + 27D Metadata (`E3 + YOLO ROI`) | Malignant | 0.7222 | 65.00% | 87.50% | 83.33% | 0.6842 | 0.8600 | 0.6703 | 20 |
| **Unified 4-Model Pipeline** (`YOLOv8-Seg` + `EffNet-B3` + `E2` + `E3`) | Normal | 0.9091 | 100.00% | 95.00% | 100.00% | 0.9524 | 0.9750 | 0.9151 | 20 |
| **Unified 4-Model Pipeline** (`YOLOv8-Seg` + `EffNet-B3` + `E2` + `E3`) | Benign | 0.9375 | 75.00% | 97.50% | 88.64% | 0.8333 | 0.9494 | 0.9317 | 20 |
| **Unified 4-Model Pipeline** (`YOLOv8-Seg` + `EffNet-B3` + `E2` + `E3`) | Malignant | 0.8182 | 90.00% | 90.00% | 94.74% | 0.8571 | 0.9306 | 0.9172 | 20 |

## 4. Dual-Model Agreement & Full Official `test_ids.txt` (`N=750`) Reference

- **Dual-Model Presence Agreement (`YOLOv8-Seg` vs. `EfficientNet-B3`, N=60):** **86.67%** (`52/60` cases)
- **Accuracy on Dual-Model Agreed Cases:** **98.08%** (Tumor F1 = **0.9867**)
- **Full Official BTXRD `test_ids.txt` (`paula_samy` trained checkpoints, `N=750`, from `training_reference/`):**
  - `YOLOv8-Seg`: Accuracy = `86.0%` · No Tumour F1 = `0.89` · Benign F1 = `0.86` · Malignant F1 = `0.72` (Recall = `63.0%`)
  - `EfficientNet-B3 Binary`: Accuracy = `86.0%` · F1 = `0.86` · ROC-AUC = `0.913`
  - `Dual-Model Agreed (N=750)`: Accuracy = `95.4%` across `78.0%` agreed cases

## 5. Generated Visual Evaluation Charts (`reports/`)
- `reports/benchmark_comparison.png`
- `reports/confusion_matrices.png`
- `reports/per_class_f1.png`
- `reports/roc_curves.png`