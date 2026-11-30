"""Unified 4-Model BTXRD Bone Cancer & Primary Bone Tumor inference, segmentation, and Grad-CAM++ service."""

from __future__ import annotations

import base64
import gc
import json
import time
from pathlib import Path

import cv2
import numpy as np
import timm
import torch
import torch.nn as nn
from torchvision.models import efficientnet_v2_s

from app.crop import check_radiograph_plausibility, run_yolo_tumor_segmentation
from app.recommendations import CLASS_NAMES, MEDICAL_DISCLAIMER, get_recommendations
from src.gradcam import blend_gradcam, colorize_heatmap, find_last_conv2d, generate_gradcam_pp
from src.preprocessing import (
    encode_effnet_b3_context,
    encode_effnet_v2s_metadata,
    preprocess_btxrd_384,
    preprocess_btxrd_640,
)

DEFAULT_MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
UNIFIED_MODEL_ID = "unified_btxrd_consensus"


class EfficientNetB3Multimodal(nn.Module):
    """Exact multimodal EfficientNet-B3 architecture from psxdj6/Bone-Tumor-Classification-XAI."""

    def __init__(self, model_name: str = "efficientnet_b3", ctx_dim: int = 5):
        super().__init__()
        self.encoder = timm.create_model(model_name, pretrained=False, features_only=True)
        ch = self.encoder.feature_info.channels()[-1]
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.cls_head = nn.Linear(ch, 1)
        self.ctx_mlp = nn.Sequential(
            nn.Linear(ctx_dim, 32),
            nn.ReLU(True),
            nn.BatchNorm1d(32),
            nn.Dropout(0.10),
            nn.Linear(32, 16),
            nn.ReLU(True),
        )
        self.fusion_head = nn.Linear(ch + 16, 1)

    def forward(self, image_tensor: torch.Tensor, context_tensor: torch.Tensor | None = None):
        feat = self.encoder(image_tensor)[-1]
        pooled = self.pool(feat).flatten(1)
        img_only = self.cls_head(pooled)
        if context_tensor is not None:
            ctx = self.ctx_mlp(context_tensor)
            fused = self.fusion_head(torch.cat([pooled, ctx], dim=1))
        else:
            fused = img_only
        return fused, None, img_only


class EffNetV2SFocalModel(nn.Module):
    """Exact 3-class Focal-Loss EfficientNet-V2-S (E2) from Sai1012/btxrd-bone-tumor."""

    def __init__(self):
        super().__init__()
        self.backbone = efficientnet_v2_s(weights=None)
        self.backbone.classifier = nn.Identity()
        self.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(1280, 3))

    def forward(self, image: torch.Tensor):
        return self.classifier(self.backbone(image))


class EffNetV2SMetadataModel(nn.Module):
    """Exact 3-class Image + 27-feature Metadata EfficientNet-V2-S (E3) from Sai1012/btxrd-bone-tumor."""

    def __init__(self):
        super().__init__()
        self.backbone = efficientnet_v2_s(weights=None)
        self.backbone.classifier = nn.Identity()
        self.metadata_mlp = nn.Sequential(
            nn.Linear(27, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, 32), nn.ReLU()
        )
        self.classifier = nn.Sequential(
            nn.Linear(1312, 256), nn.ReLU(), nn.Dropout(0.3), nn.Linear(256, 3)
        )

    def forward(self, image: torch.Tensor, metadata: torch.Tensor):
        image_features = self.backbone(image)
        metadata_features = self.metadata_mlp(metadata)
        return self.classifier(torch.cat([image_features, metadata_features], dim=1))


MODEL_CATALOG: dict[str, dict] = {
    UNIFIED_MODEL_ID: {
        "model_id": UNIFIED_MODEL_ID,
        "display_name": "Unified 4-Model BTXRD Consensus Pipeline",
        "architecture": (
            "Stage-1 YOLOv8-Seg Lesion Segmenter + Stage-2 Consensus "
            "(EfficientNet-B3 Multimodal + EfficientNet-V2-S Focal E2 + EfficientNet-V2-S 27D Metadata E3) + Spatial Grad-CAM++"
        ),
        "input_shape": "640×640 LAB-CLAHE + 384×384 YOLO Tumor ROI + 5D/27D Clinical Metadata",
        "source_repo": "psxdj6/Bone-Tumor-Classification-XAI + Sai1012/btxrd-bone-tumor",
        "license": "Open Source (Academic / Research)",
        "dataset_name": "BTXRD — Bone Tumor X-Ray Radiograph Dataset (Yao et al., Nature Scientific Data 2025)",
        "dataset_doi": "10.1038/s41597-025-04642-w · Figshare 10.6084/m9.figshare.27865398",
        "dataset_summary": "3,746 X-rays (1,867 Normal · 1,525 Benign · 354 Malignant) | Test N=750 (test_ids.txt)",
        "training_code_path": (
            "training_reference/model1_yolov8_tumor_seg/ + model2_efficientnet_b3_xai/ + model3_efficientnet_v2s_3class/"
        ),
        "metrics": {
            "test_size": 750,
            "yolo_acc": 0.86,
            "effnet_b3_acc": 0.86,
            "effnet_b3_auc": 0.913,
            "dual_agreed_acc": 0.954,
            "dual_agreement_rate": 0.78,
        },
    }
}


def _encode_png_data_url(img: np.ndarray, is_bgr: bool = False) -> str:
    bgr = img if is_bgr else cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        raise RuntimeError("Failed to encode PNG image.")
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def predict_unified_consensus(
    yolo_model,
    effnet_b3: EfficientNetB3Multimodal,
    e2_model: EffNetV2SFocalModel,
    e3_model: EffNetV2SMetadataModel,
    v2s_config: dict,
    img_bgr: np.ndarray,
    age: int = 35,
    gender: str = "M",
    bone: str = "femur",
    view: str = "frontal",
) -> dict:
    """Shared two-stage consensus logic across YOLOv8-Seg, EfficientNet-B3, E2 Focal, and E3 Metadata."""
    prep640 = preprocess_btxrd_640(img_bgr)
    ctx_t = encode_effnet_b3_context(age=age, gender=gender, view=view)
    with torch.no_grad():
        fused, _, _ = effnet_b3(prep640["tensor"], ctx_t)
        b3_prob = float(torch.sigmoid(fused).item())
        p384_full = preprocess_btxrd_384(img_bgr)
        e2_full = torch.softmax(e2_model(p384_full["tensor"]), dim=1)[0].numpy().astype(float)

    yolo_res = run_yolo_tumor_segmentation(yolo_model, img_bgr, conf_thresh=0.10)
    p_b = float(yolo_res["p_benign"])
    p_m = float(yolo_res["p_malignant"])
    max_yolo_10 = max(p_b, p_m)
    has_cand = yolo_res["candidate_conf"] > 0

    # Two-stage tumor presence gate
    is_tumor = (
        max_yolo_10 >= 0.20
        or (max_yolo_10 >= 0.10 and b3_prob >= 0.50)
        or (b3_prob >= 0.50 and (1.0 - float(e2_full[0])) >= 0.18 and has_cand)
    )

    mv = encode_effnet_v2s_metadata(v2s_config, age=age, gender=gender, bone=bone, view=view)
    roi_bgr = yolo_res["candidate_roi_bgr"] if has_cand else img_bgr
    p384_roi = preprocess_btxrd_384(roi_bgr)
    with torch.no_grad():
        e2_roi = torch.softmax(e2_model(p384_roi["tensor"]), dim=1)[0].numpy().astype(float)
        e3_roi = torch.softmax(e3_model(p384_roi["tensor"], mv), dim=1)[0].numpy().astype(float)

    if not is_tumor:
        p_norm = max(0.60, float(0.5 * (1.0 - max_yolo_10) + 0.5 * float(e2_full[0])))
        rem = 1.0 - p_norm
        probs_3 = np.array([p_norm, rem * 0.7, rem * 0.3], dtype=float)
        predicted_class = 0
        display_yolo = dict(yolo_res)
    else:
        e2_mal = float(e2_roi[2] / max(float(e2_roi[1] + e2_roi[2]), 1e-6))
        e3_mal = float(e3_roi[2] / max(float(e3_roi[1] + e3_roi[2]), 1e-6))
        yolo_mal = float(p_m / (p_b + p_m)) if (p_b + p_m) >= 0.20 else (0.5 * e2_mal + 0.5 * e3_mal)

        mal_share = 0.35 * yolo_mal + 0.25 * e2_mal + 0.40 * e3_mal
        if p_m >= 0.50 and max(e2_mal, e3_mal) >= 0.25:
            mal_share = max(mal_share, 0.58)
        elif e3_mal >= 0.52 and b3_prob >= 0.70:
            mal_share = max(mal_share, 0.55)

        p_tumor = min(
            0.98,
            max(
                0.65,
                float(0.4 * max(b3_prob, max_yolo_10) + 0.3 * (1.0 - float(e2_roi[0])) + 0.3 * (1.0 - float(e3_roi[0]))),
            ),
        )
        probs_3 = np.array([1.0 - p_tumor, p_tumor * (1.0 - mal_share), p_tumor * mal_share], dtype=float)
        predicted_class = 2 if mal_share >= 0.50 else 1

        display_yolo = dict(yolo_res)
        if not yolo_res["detections"] and has_cand:
            display_yolo["annotated_rgb"] = yolo_res["candidate_annotated_rgb"]
            display_yolo["mask_640"] = yolo_res["candidate_mask_640"]
            display_yolo["primary_bbox"] = yolo_res["candidate_bbox"]
            display_yolo["yolo_label"] = "Tumor"
            display_yolo["yolo_detail"] = f"ROI {yolo_res['candidate_detail']}"
            display_yolo["best_conf"] = yolo_res["candidate_conf"]
            display_yolo["detections"] = [
                {
                    "class_name": yolo_res["candidate_detail"],
                    "is_malignant": yolo_res["candidate_is_malignant"],
                    "confidence": yolo_res["candidate_conf"],
                    "bbox": yolo_res["candidate_bbox"],
                }
            ]

    probs_3 = probs_3 / max(float(probs_3.sum()), 1e-8)
    return {
        "predicted_class": predicted_class,
        "probs_3": probs_3,
        "b3_prob": b3_prob,
        "e2_probs": e2_roi,
        "e3_probs": e3_roi,
        "prep640": prep640,
        "ctx_t": ctx_t,
        "raw_yolo_res": yolo_res,
        "display_yolo": display_yolo,
    }


class BoneCancerInferenceService:
    """Loads all 4 BTXRD checkpoints and runs the unified two-stage consensus pipeline."""

    def __init__(self, models_dir: Path | None = None) -> None:
        self.models_dir = Path(models_dir) if models_dir is not None else DEFAULT_MODELS_DIR
        self.device = torch.device("cpu")
        self.yolo_model = None
        self.effnet_b3: EfficientNetB3Multimodal | None = None
        self.e2_model: EffNetV2SFocalModel | None = None
        self.e3_model: EffNetV2SMetadataModel | None = None
        self.v2s_config: dict | None = None
        self.loaded_models: dict[str, dict] = {}
        self.load_errors: dict[str, str] = {}
        self.reload()

    def unload(self) -> None:
        """Release all loaded BTXRD models from memory and clear caches."""
        self.yolo_model = None
        self.effnet_b3 = None
        self.e2_model = None
        self.e3_model = None
        self.v2s_config = None
        self.loaded_models.clear()
        self.load_errors.clear()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def reload(self) -> dict:
        self.unload()

        yolo_path = self.models_dir / "btxrd_yolov8" / "YOLOv8.pt"
        if yolo_path.is_file():
            try:
                from ultralytics import YOLO

                self.yolo_model = YOLO(str(yolo_path))
            except Exception as exc:
                self.load_errors["btxrd_yolov8"] = str(exc)
        else:
            self.load_errors["btxrd_yolov8"] = f"Missing {yolo_path}"

        b3_path = self.models_dir / "btxrd_effnet_b3" / "EfficientNet-B3.pt"
        if b3_path.is_file():
            try:
                m_b3 = EfficientNetB3Multimodal().to(self.device).eval()
                ckpt = torch.load(b3_path, map_location=self.device, weights_only=False)
                m_b3.load_state_dict(ckpt.get("state_dict", ckpt), strict=False)
                self.effnet_b3 = m_b3
            except Exception as exc:
                self.load_errors["btxrd_effnet_b3"] = str(exc)
        else:
            self.load_errors["btxrd_effnet_b3"] = f"Missing {b3_path}"

        v2_dir = self.models_dir / "btxrd_effnet_v2s"
        cfg_path = v2_dir / "metadata_config.json"
        if cfg_path.is_file():
            self.v2s_config = json.loads(cfg_path.read_text(encoding="utf-8"))
        else:
            self.load_errors["metadata_config"] = f"Missing {cfg_path}"

        e2_path = v2_dir / "e2_focal_loss.pth"
        if e2_path.is_file():
            try:
                m_e2 = EffNetV2SFocalModel().to(self.device).eval()
                m_e2.load_state_dict(torch.load(e2_path, map_location=self.device, weights_only=True))
                self.e2_model = m_e2
            except Exception as exc:
                self.load_errors["effnet_v2s_focal"] = str(exc)
        else:
            self.load_errors["effnet_v2s_focal"] = f"Missing {e2_path}"

        e3_path = v2_dir / "e3_roi_metadata.pth"
        if e3_path.is_file() and self.v2s_config is not None:
            try:
                m_e3 = EffNetV2SMetadataModel().to(self.device).eval()
                m_e3.load_state_dict(torch.load(e3_path, map_location=self.device, weights_only=True))
                self.e3_model = m_e3
            except Exception as exc:
                self.load_errors["effnet_v2s_metadata"] = str(exc)
        else:
            self.load_errors["effnet_v2s_metadata"] = f"Missing {e3_path} or metadata_config.json"

        if (
            self.yolo_model is not None
            and self.effnet_b3 is not None
            and self.e2_model is not None
            and self.e3_model is not None
        ):
            self.loaded_models[UNIFIED_MODEL_ID] = dict(MODEL_CATALOG[UNIFIED_MODEL_ID])

        return self.status()

    def status(self) -> dict:
        ready = UNIFIED_MODEL_ID in self.loaded_models
        return {
            "model_loaded": ready,
            "default_model_id": UNIFIED_MODEL_ID if ready else None,
            "yolo_loaded": self.yolo_model is not None,
            "loaded_models": self.loaded_models,
            "catalog": MODEL_CATALOG,
            "load_errors": self.load_errors,
            "class_names": list(CLASS_NAMES),
            "models_dir": str(self.models_dir),
            "disclaimer": MEDICAL_DISCLAIMER,
        }

    def analyze_image(
        self,
        img_bgr: np.ndarray,
        model_id: str = UNIFIED_MODEL_ID,
        age: int = 35,
        gender: str = "M",
        bone: str = "femur",
        view: str = "frontal",
        colormap: str = "turbo",
    ) -> dict:
        if UNIFIED_MODEL_ID not in self.loaded_models:
            raise RuntimeError("Unified BTXRD checkpoints are not loaded yet. Run `python scripts/download_models.py` first.")

        cmap = colormap.lower().strip()
        if cmap not in {"turbo", "jet", "inferno"}:
            cmap = "turbo"

        t0 = time.perf_counter()
        plausibility = check_radiograph_plausibility(img_bgr)
        out = predict_unified_consensus(
            self.yolo_model,
            self.effnet_b3,
            self.e2_model,
            self.e3_model,
            self.v2s_config,
            img_bgr,
            age=age,
            gender=gender,
            bone=bone,
            view=view,
        )

        prep640 = out["prep640"]
        ctx_t = out["ctx_t"]
        display_yolo = out["display_yolo"]
        probs_3 = out["probs_3"]
        predicted_class = out["predicted_class"]
        tumor_prob_b3 = out["b3_prob"]
        e2_probs = out["e2_probs"]
        e3_probs = out["e3_probs"]

        cam_640 = generate_gradcam_pp(
            self.effnet_b3,
            find_last_conv2d(self.effnet_b3.encoder),
            prep640["tensor"],
            extra_tensor=ctx_t,
            class_idx=0,
            output_size=(640, 640),
            output_extractor=lambda res: res[0],
        )

        cls_label = "Tumor" if predicted_class in (1, 2) else "No Tumor"
        b3_label = "Tumor" if tumor_prob_b3 >= 0.5 else "No Tumor"

        presence_agree = cls_label == display_yolo["yolo_label"]
        location_agree = None
        if presence_agree and cls_label == "Tumor":
            location_agree = bool(
                np.logical_and(cam_640 >= 0.45, display_yolo["mask_640"].astype(bool)).any()
            )

        if presence_agree and cls_label == "No Tumor":
            agreement_status = "agreed_normal"
            agreement_summary = "All Models Agree: No Bone Tumor Detected"
        elif presence_agree and cls_label == "Tumor" and location_agree:
            agreement_status = "agreed_tumor"
            agreement_summary = "Confirmed Consensus: YOLOv8-Seg & Stage-2 Ensemble Agree (Mask/Grad-CAM++ Overlap)"
        elif presence_agree and cls_label == "Tumor":
            agreement_status = "location_mismatch"
            agreement_summary = "Caution: Stage-1 & Stage-2 Flagged Tumor, but Grad-CAM++ Focus Differs from YOLO Mask"
        else:
            agreement_status = "disagreement"
            agreement_summary = (
                f"Detector/Consensus Split: YOLOv8='{display_yolo['yolo_detail']}' vs. Ensemble='{CLASS_NAMES[predicted_class]}'"
            )

        confidence = float(probs_3[predicted_class])
        tumor_risk_pct = round(float((probs_3[1] + probs_3[2]) * 100.0), 1)
        malignancy_risk_pct = round(float(probs_3[2] * 100.0), 1)

        base_display_rgb = prep640["rgb_uint8"]
        heat_rgb = colorize_heatmap(cam_640, colormap=cmap)
        blended_rgb = blend_gradcam(base_display_rgb, cam_640, alpha=0.45, colormap=cmap)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        prep_desc = (
            "640×640 LAB-CLAHE + 384×384 YOLO Lesion ROI + 27D Metadata"
            if display_yolo["detections"]
            else "640×640 LAB-CLAHE + 384×384 Full Radiograph + 27D Metadata"
        )

        return {
            "predicted_class": predicted_class,
            "class_name": CLASS_NAMES[predicted_class],
            "confidence": round(confidence, 4),
            "confidence_pct": round(confidence * 100.0, 1),
            "tumor_risk_pct": tumor_risk_pct,
            "malignancy_risk_pct": malignancy_risk_pct,
            "probabilities": [
                {
                    "class_idx": k,
                    "name": CLASS_NAMES[k],
                    "probability": round(float(probs_3[k]), 4),
                    "percent": round(float(probs_3[k]) * 100.0, 1),
                }
                for k in range(3)
            ],
            "submodel_votes": {
                "yolov8_seg": {
                    "label": display_yolo["yolo_detail"],
                    "class_name": CLASS_NAMES[display_yolo["yolo_class3"]],
                    "confidence_pct": round(display_yolo["best_conf"] * 100.0, 1),
                },
                "effnet_b3": {
                    "label": b3_label,
                    "tumor_prob_pct": round(tumor_prob_b3 * 100.0, 1),
                },
                "effnet_v2s_e2": {
                    "class_name": CLASS_NAMES[int(np.argmax(e2_probs))],
                    "confidence_pct": round(float(np.max(e2_probs)) * 100.0, 1),
                },
                "effnet_v2s_e3": {
                    "class_name": CLASS_NAMES[int(np.argmax(e3_probs))],
                    "confidence_pct": round(float(np.max(e3_probs)) * 100.0, 1),
                },
            },
            "segmentation": {
                "yolo_label": display_yolo["yolo_label"],
                "yolo_detail": display_yolo["yolo_detail"],
                "yolo_class3": display_yolo["yolo_class3"],
                "best_conf": display_yolo["best_conf"],
                "p_benign": display_yolo["p_benign"],
                "p_malignant": display_yolo["p_malignant"],
                "detections": display_yolo["detections"],
                "primary_bbox": display_yolo["primary_bbox"],
                "detector_type": display_yolo["detector_type"],
            },
            "agreement": {
                "presence_agreement": bool(presence_agree),
                "location_agreement": location_agree,
                "status": agreement_status,
                "summary": agreement_summary,
            },
            "plausibility": plausibility,
            "preprocessing": {"description": prep_desc, "age": age, "gender": gender, "bone": bone, "view": view},
            "images": {
                "annotated_url": _encode_png_data_url(display_yolo["annotated_rgb"], is_bgr=False),
                "preprocessed_url": _encode_png_data_url(base_display_rgb, is_bgr=False),
                "gradcam_heatmap_url": _encode_png_data_url(heat_rgb, is_bgr=False),
                "gradcam_overlay_url": _encode_png_data_url(blended_rgb, is_bgr=False),
            },
            "recommendations": get_recommendations(predicted_class),
            "model_info": MODEL_CATALOG[UNIFIED_MODEL_ID],
            "colormap": cmap,
            "elapsed_ms": elapsed_ms,
        }


# Backward-compatible alias if any script imports the previous class name
KneeOAInferenceService = BoneCancerInferenceService
