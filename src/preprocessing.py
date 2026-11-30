"""Shared radiograph preprocessing and clinical metadata encoders for BTXRD Bone Cancer models."""

from __future__ import annotations

import cv2
import numpy as np
import torch

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

BONE_TO_REGION = {
    "hand": "upper limb",
    "ulna": "upper limb",
    "radius": "upper limb",
    "humerus": "upper limb",
    "foot": "lower limb",
    "tibia": "lower limb",
    "fibula": "lower limb",
    "femur": "lower limb",
    "hip bone": "pelvis",
}

BONE_TO_DEFAULT_JOINT = {
    "femur": "knee-joint",
    "tibia": "knee-joint",
    "fibula": "ankle-joint",
    "foot": "ankle-joint",
    "humerus": "shoulder-joint",
    "radius": "wrist-joint",
    "ulna": "elbow-joint",
    "hand": "wrist-joint",
    "hip bone": "hip-joint",
}


def letterbox_pad(rgb_img: np.ndarray, size: int = 640) -> np.ndarray:
    """Aspect-ratio-preserving letterbox resize and centering onto a square black canvas."""
    h, w = rgb_img.shape[:2]
    scale = min(size / max(w, 1), size / max(h, 1))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = cv2.resize(rgb_img, (new_w, new_h), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    canvas = np.zeros((size, size, 3), dtype=np.uint8)
    top = (size - new_h) // 2
    left = (size - new_w) // 2
    canvas[top : top + new_h, left : left + new_w] = resized
    return canvas


def _ensure_bgr(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.ndim == 3 and img.shape[2] == 1:
        return cv2.cvtColor(img[:, :, 0], cv2.COLOR_GRAY2BGR)
    if img.ndim == 3 and img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    if img.ndim == 3 and img.shape[2] == 3:
        return img
    raise ValueError(f"Unsupported image shape: {img.shape}")


def preprocess_btxrd_640(img: np.ndarray) -> dict:
    """Exact BTXRD 640x640 LAB-CLAHE + letterbox preprocessing matching logic.prepare_display_and_tensor."""
    bgr = _ensure_bgr(img)
    raw_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    raw_rgb_640 = letterbox_pad(raw_rgb, 640)

    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lab[:, :, 0])
    rgb_clahe = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    rgb_clahe_640 = letterbox_pad(rgb_clahe, 640)

    img_f = (rgb_clahe_640.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    tensor = torch.from_numpy(img_f).permute(2, 0, 1).unsqueeze(0).contiguous()

    return {
        "raw_rgb_640": raw_rgb_640,
        "rgb_uint8": rgb_clahe_640,
        "tensor": tensor,
        "target_size": [640, 640],
    }


def preprocess_btxrd_384(img: np.ndarray) -> dict:
    """Exact BTXRD 384x384 RGB ImageNet-normalized preprocessing for EfficientNet-V2-S (E2/E3)."""
    bgr = _ensure_bgr(img)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    rgb_384 = cv2.resize(rgb, (384, 384), interpolation=cv2.INTER_AREA)

    img_f = (rgb_384.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    tensor = torch.from_numpy(img_f).permute(2, 0, 1).unsqueeze(0).contiguous()

    return {
        "rgb_uint8": rgb_384,
        "tensor": tensor,
        "target_size": [384, 384],
    }


def encode_effnet_b3_context(age: float = 35.0, gender: str = "F", view: str = "frontal") -> torch.Tensor:
    """Encode 5D context vector [age_z, gender_f, frontal, lateral, oblique] for EfficientNetB3."""
    age_z = (float(age) - 35.57109479305741) / 20.997566907248853
    gender_f = 1.0 if str(gender).strip().upper().startswith("F") else 0.0
    v = str(view).strip().lower()
    ctx = np.array(
        [
            age_z,
            gender_f,
            1.0 if v == "frontal" else 0.0,
            1.0 if v == "lateral" else 0.0,
            1.0 if v == "oblique" else 0.0,
        ],
        dtype=np.float32,
    )[None, :]
    return torch.from_numpy(ctx)


def encode_effnet_v2s_metadata(
    config: dict,
    age: float = 35.0,
    gender: str = "M",
    center: int = 1,
    bone: str = "femur",
    joint: str | None = None,
    region: str | None = None,
    view: str = "frontal",
) -> torch.Tensor:
    """Encode 27D anatomical/clinical metadata vector for paula_samy trained EfficientNet-V2-S (E3)."""
    bone_key = str(bone or "").strip().lower()
    region_key = str(region or BONE_TO_REGION.get(bone_key, "")).strip().lower()
    joint_key = str(joint or BONE_TO_DEFAULT_JOINT.get(bone_key, "")).strip().lower()
    view_key = str(view or "frontal").strip().lower()
    g_upper = "F" if str(gender).strip().upper().startswith("F") else "M"

    values = {
        "age_scaled": (float(age) - float(config["age_scaler_mean"])) / float(config["age_scaler_scale"]),
        "gender_M": int(g_upper == "M"),
        "gender_F": int(g_upper == "F"),
        "center_1": int(int(center) == 1),
        "center_2": int(int(center) == 2),
        "center_3": int(int(center) == 3),
    }
    active = {bone_key, joint_key, region_key, view_key}
    for feat in config["anatomical_columns"]:
        values[feat] = int(feat in active)

    vec = np.array([values.get(name, 0.0) for name in config["feature_names"]], dtype=np.float32)[None, :]
    return torch.from_numpy(vec)
