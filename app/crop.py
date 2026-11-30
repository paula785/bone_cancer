"""Radiograph plausibility check and YOLOv8-Seg BTXRD bone tumor localization & segmentation."""

from __future__ import annotations

import cv2
import numpy as np

from src.preprocessing import letterbox_pad


def check_radiograph_plausibility(img: np.ndarray) -> dict:
    """Flag high-saturation color images unlikely to be clinical grayscale bone X-rays."""
    if img.ndim == 2 or (img.ndim == 3 and img.shape[2] == 1):
        return {
            "radiograph_warning": False,
            "mean_channel_diff": 0.0,
            "saturated_ratio": 0.0,
            "message": None,
        }

    rgb = img[:, :, :3].astype(np.float32)
    channel_diff = rgb.max(axis=2) - rgb.min(axis=2)
    mean_diff = float(channel_diff.mean())
    sat_ratio = float((channel_diff > 35.0).mean())
    is_warning = mean_diff > 18.0 or sat_ratio > 0.15

    return {
        "radiograph_warning": bool(is_warning),
        "mean_channel_diff": round(mean_diff, 2),
        "saturated_ratio": round(sat_ratio, 4),
        "message": (
            "High color saturation detected. This image may not be a standard bone X-ray "
            "radiograph; tumor segmentation and cancer predictions may be unreliable."
            if is_warning
            else None
        ),
    }


def _is_tumor_class(cls_name: str) -> bool:
    norm = cls_name.lower().replace("_", "").replace(" ", "")
    return any(k in norm for k in ("tumor", "tumour", "benign", "malignant"))


def _extract_roi(rgb_640: np.ndarray, img_fallback: np.ndarray, bbox: list[int]) -> np.ndarray:
    bx1, by1, bx2, by2 = bbox
    pad_x = max(16, int(0.20 * (bx2 - bx1)))
    pad_y = max(16, int(0.20 * (by2 - by1)))
    cx1 = max(0, bx1 - pad_x)
    cy1 = max(0, by1 - pad_y)
    cx2 = min(640, bx2 + pad_x)
    cy2 = min(640, by2 + pad_y)
    if cx2 - cx1 >= 24 and cy2 - cy1 >= 24:
        return cv2.cvtColor(rgb_640[cy1:cy2, cx1:cx2], cv2.COLOR_RGB2BGR)
    return img_fallback


def _draw_detection(overlay: np.ndarray, m_bin: np.ndarray, bbox: list[int], tag: str, is_mal: bool) -> None:
    x1, y1, x2, y2 = bbox
    color = (244, 63, 94) if is_mal else (56, 189, 248)
    mask_bool = m_bin > 0
    if mask_bool.any():
        overlay[mask_bool] = (
            overlay[mask_bool].astype(np.float32) * 0.55 + np.array(color, dtype=np.float32) * 0.45
        ).astype(np.uint8)
        contours, _ = cv2.findContours(m_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, color, 2)
    cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)
    cv2.putText(
        overlay,
        tag,
        (max(8, x1), max(24, y1 - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        color,
        2,
        cv2.LINE_AA,
    )


def run_yolo_tumor_segmentation(
    yolo_model,
    img_bgr: np.ndarray,
    conf_thresh: float = 0.10,
) -> dict:
    """Run YOLOv8-Seg at upstream conf=0.001, collecting primary detections and low-conf ROI candidates."""
    if img_bgr.ndim == 2:
        raw_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_GRAY2RGB)
    else:
        raw_rgb = cv2.cvtColor(img_bgr[:, :, :3], cv2.COLOR_BGR2RGB)

    rgb_640 = letterbox_pad(raw_rgb, 640)
    pred = yolo_model.predict(rgb_640, imgsz=640, conf=0.001, verbose=False, device="cpu")[0]

    mask_union = np.zeros((640, 640), dtype=np.uint8)
    detections: list[dict] = []
    p_benign = 0.0
    p_malignant = 0.0
    best_conf = 0.0
    best_detail = "No Tumor"
    best_class3 = 0

    top_cand: dict | None = None
    overlay = rgb_640.copy()
    names = pred.names

    if pred.boxes is not None and len(pred.boxes) > 0:
        for i in range(len(pred.boxes)):
            cls_idx = int(pred.boxes.cls[i].item())
            cls_name = str(names[cls_idx]) if isinstance(names, (dict, list)) else str(cls_idx)
            if not _is_tumor_class(cls_name):
                continue

            conf = float(pred.boxes.conf[i].item())
            x1, y1, x2, y2 = [int(round(v)) for v in pred.boxes.xyxy[i].cpu().numpy().tolist()]
            bbox = [max(0, x1), max(0, y1), min(640, x2), min(640, y2)]
            is_mal = "malignant" in cls_name.lower()

            if pred.masks is not None and i < len(pred.masks.data):
                m_raw = pred.masks.data[i].cpu().numpy()
                m_bin = (cv2.resize(m_raw, (640, 640), interpolation=cv2.INTER_NEAREST) > 0.5).astype(np.uint8)
            else:
                m_bin = np.zeros((640, 640), dtype=np.uint8)
                cv2.rectangle(m_bin, (bbox[0], bbox[1]), (bbox[2], bbox[3]), 1, -1)

            detail = cls_name.replace("_", " ").title()
            if top_cand is None or conf > top_cand["conf"]:
                top_cand = {
                    "class_name": detail,
                    "is_malignant": is_mal,
                    "confidence": round(conf, 4),
                    "conf": conf,
                    "class3": 2 if is_mal else 1,
                    "bbox": bbox,
                    "mask": m_bin,
                }

            if conf < conf_thresh:
                continue

            if is_mal:
                p_malignant = max(p_malignant, conf)
            else:
                p_benign = max(p_benign, conf)

            mask_union |= m_bin
            _draw_detection(overlay, m_bin, bbox, f"{detail} ({conf * 100:.0f}%)", is_mal)

            detections.append(
                {
                    "class_name": detail,
                    "is_malignant": is_mal,
                    "confidence": round(conf, 4),
                    "bbox": bbox,
                }
            )

            if conf > best_conf:
                best_conf = conf
                best_detail = detail
                best_class3 = 2 if is_mal else 1

    primary_roi_bgr = img_bgr
    primary_bbox = [0, 0, 640, 640]
    if detections:
        top_det = max(detections, key=lambda d: d["confidence"])
        primary_bbox = top_det["bbox"]
        primary_roi_bgr = _extract_roi(rgb_640, img_bgr, primary_bbox)

    if detections:
        cand_bbox = primary_bbox
        cand_roi_bgr = primary_roi_bgr
        cand_conf = best_conf
        cand_detail = best_detail
        cand_class3 = best_class3
        cand_mask_640 = mask_union
        cand_annotated_rgb = overlay
        cand_is_mal = best_class3 == 2
    elif top_cand is not None:
        cand_bbox = top_cand["bbox"]
        cand_roi_bgr = _extract_roi(rgb_640, img_bgr, cand_bbox)
        cand_conf = float(top_cand["conf"])
        cand_detail = top_cand["class_name"]
        cand_class3 = int(top_cand["class3"])
        cand_mask_640 = top_cand["mask"]
        cand_annotated_rgb = rgb_640.copy()
        _draw_detection(cand_annotated_rgb, cand_mask_640, cand_bbox, f"ROI Candidate ({cand_conf * 100:.1f}%)", top_cand["is_malignant"])
        cand_is_mal = bool(top_cand["is_malignant"])
    else:
        cand_bbox = [0, 0, 640, 640]
        cand_roi_bgr = img_bgr
        cand_conf = 0.0
        cand_detail = "No Tumor"
        cand_class3 = 0
        cand_mask_640 = mask_union
        cand_annotated_rgb = overlay
        cand_is_mal = False

    return {
        "annotated_rgb": overlay,
        "rgb_640": rgb_640,
        "mask_640": mask_union,
        "detections": detections,
        "primary_bbox": primary_bbox,
        "primary_roi_bgr": primary_roi_bgr,
        "yolo_label": "Tumor" if detections else "No Tumor",
        "yolo_class3": best_class3,
        "yolo_detail": best_detail,
        "best_conf": round(best_conf, 4),
        "p_benign": round(p_benign, 4),
        "p_malignant": round(p_malignant, 4),
        "detector_type": "yolov8_btxrd_seg",
        "candidate_bbox": cand_bbox,
        "candidate_roi_bgr": cand_roi_bgr,
        "candidate_conf": round(cand_conf, 4),
        "candidate_detail": cand_detail,
        "candidate_class3": cand_class3,
        "candidate_mask_640": cand_mask_640,
        "candidate_annotated_rgb": cand_annotated_rgb,
        "candidate_is_malignant": cand_is_mal,
    }
