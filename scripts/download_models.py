"""Verify or download paula_samy trained BTXRD Bone Cancer checkpoints, training references, and held-out test samples."""

from __future__ import annotations

import json
import shutil
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
YOLO_DIR = MODELS_DIR / "btxrd_yolov8"
EFFB3_DIR = MODELS_DIR / "btxrd_effnet_b3"
EFFV2S_DIR = MODELS_DIR / "btxrd_effnet_v2s"

REF_DIR = BASE_DIR / "training_reference"
REF1_DIR = REF_DIR / "model1_yolov8_tumor_seg"
REF2_DIR = REF_DIR / "model2_efficientnet_b3_xai"
REF3_DIR = REF_DIR / "model3_efficientnet_v2s_3class"
META_DIR = REF_DIR / "btxrd_metadata"
SAMPLES_DIR = BASE_DIR / "static" / "samples"

GH_RAW_BASE = "https://raw.githubusercontent.com/paula785/bone_cancer/main"
GH_LFS_BASE = "https://media.githubusercontent.com/media/paula785/bone_cancer/main"


def _download_url(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(dest, "wb") as f:
        shutil.copyfileobj(resp, f)


def _col_ref_to_idx(ref: str) -> int:
    col = "".join(ch for ch in ref if ch.isalpha()).upper()
    idx = 0
    for ch in col:
        idx = idx * 26 + (ord(ch) - ord("A") + 1)
    return max(0, idx - 1)


def read_xlsx_rows(xlsx_path: Path) -> list[dict[str, str]]:
    """Read an .xlsx worksheet into list of row dicts using pandas or pure-Python XML fallback."""
    try:
        import pandas as pd

        df = pd.read_excel(xlsx_path)
        return df.fillna("").astype(str).to_dict(orient="records")
    except Exception:
        pass

    with zipfile.ZipFile(xlsx_path, "r") as zf:
        shared_strings: list[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            root_ss = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in root_ss:
                parts = [el.text or "" for el in si.iter() if el.tag.endswith("}t") or el.tag == "t"]
                shared_strings.append("".join(parts))

        sheet_name = sorted(n for n in zf.namelist() if n.startswith("xl/worksheets/sheet") and n.endswith(".xml"))[0]
        root_sh = ET.fromstring(zf.read(sheet_name))

        raw_rows: list[dict[int, str]] = []
        for row_el in root_sh.iter():
            if not (row_el.tag.endswith("}row") or row_el.tag == "row"):
                continue
            row_map: dict[int, str] = {}
            for c_el in row_el:
                if not (c_el.tag.endswith("}c") or c_el.tag == "c"):
                    continue
                ref = c_el.attrib.get("r", "")
                c_idx = _col_ref_to_idx(ref) if ref else len(row_map)
                c_type = c_el.attrib.get("t", "")
                val = ""
                if c_type == "inlineStr":
                    val = "".join(t.text or "" for t in c_el.iter() if t.tag.endswith("}t") or t.tag == "t")
                else:
                    v_el = next((ch for ch in c_el if ch.tag.endswith("}v") or ch.tag == "v"), None)
                    if v_el is not None and v_el.text is not None:
                        if c_type == "s":
                            val = shared_strings[int(v_el.text)]
                        else:
                            val = v_el.text
                row_map[c_idx] = val
            if row_map:
                raw_rows.append(row_map)

    if not raw_rows:
        return []
    max_col = max(max(r.keys()) for r in raw_rows)
    headers = [raw_rows[0].get(i, f"col_{i}").strip() for i in range(max_col + 1)]
    out: list[dict[str, str]] = []
    for r in raw_rows[1:]:
        out.append({headers[i]: str(r.get(i, "")).strip() for i in range(len(headers))})
    return out


def download_checkpoints() -> None:
    print("Verifying paula_samy trained BTXRD checkpoints...")
    checkpoints = [
        (f"{GH_LFS_BASE}/models/btxrd_yolov8/YOLOv8.pt", YOLO_DIR / "YOLOv8.pt"),
        (f"{GH_LFS_BASE}/models/btxrd_effnet_b3/EfficientNet-B3.pt", EFFB3_DIR / "EfficientNet-B3.pt"),
        (f"{GH_LFS_BASE}/models/btxrd_effnet_v2s/e2_focal_loss.pth", EFFV2S_DIR / "e2_focal_loss.pth"),
        (f"{GH_LFS_BASE}/models/btxrd_effnet_v2s/e3_roi_metadata.pth", EFFV2S_DIR / "e3_roi_metadata.pth"),
        (f"{GH_RAW_BASE}/models/btxrd_effnet_v2s/metadata_config.json", EFFV2S_DIR / "metadata_config.json"),
    ]
    for url, dest in checkpoints:
        if not dest.is_file():
            _download_url(url, dest)
        print(f"  -> {dest} ({dest.stat().st_size / 1e6:.2f} MB)")


def download_training_references() -> None:
    print("Verifying training notebooks, reference code, and BTXRD metadata...")
    rel_paths = [
        "training_reference/model1_yolov8_tumor_seg/YOLOv8_Training.ipynb",
        "training_reference/model1_yolov8_tumor_seg/create_yolo_dataset.py",
        "training_reference/model1_yolov8_tumor_seg/yolo_evaluation.py",
        "training_reference/model1_yolov8_tumor_seg/yolo_evaluation_results.txt",
        "training_reference/model2_efficientnet_b3_xai/EfficientNetB3_Training.ipynb",
        "training_reference/model2_efficientnet_b3_xai/logic.py",
        "training_reference/model2_efficientnet_b3_xai/dual_model_pipeline.py",
        "training_reference/model2_efficientnet_b3_xai/efficientnet_evaluation.py",
        "training_reference/model2_efficientnet_b3_xai/efficientnet_evaluation_results.txt",
        "training_reference/model2_efficientnet_b3_xai/dual_model_pipeline_results.txt",
        "training_reference/model3_efficientnet_v2s_3class/app_and_architecture.py",
        "training_reference/model3_efficientnet_v2s_3class/MobileNetV3_Training.ipynb",
        "training_reference/model3_efficientnet_v2s_3class/ConvNext_training.ipynb",
        "training_reference/btxrd_metadata/dataset.xlsx",
        "training_reference/btxrd_metadata/train_ids.txt",
        "training_reference/btxrd_metadata/val_ids.txt",
        "training_reference/btxrd_metadata/test_ids.txt",
    ]
    for rel in rel_paths:
        dest = BASE_DIR / rel
        if not dest.is_file():
            _download_url(f"{GH_RAW_BASE}/{rel}", dest)
        print(f"  -> {dest.relative_to(BASE_DIR)}")


def _as_flag(val: str) -> int:
    try:
        return int(float(val))
    except Exception:
        return 0


def _pick_bone(row: dict[str, str]) -> str:
    bones = ("femur", "tibia", "fibula", "humerus", "radius", "ulna", "hip bone", "hand", "foot")
    for b in bones:
        if _as_flag(row.get(b, "0")) == 1:
            return b
    joint_map = {
        "ankle-joint": "foot",
        "knee-joint": "femur",
        "hip-joint": "hip bone",
        "wrist-joint": "hand",
        "elbow-joint": "humerus",
        "shoulder-joint": "humerus",
    }
    for j, fallback_bone in joint_map.items():
        if _as_flag(row.get(j, "0")) == 1:
            return fallback_bone
    if _as_flag(row.get("upper limb", "0")) == 1:
        return "humerus"
    if _as_flag(row.get("pelvis", "0")) == 1:
        return "hip bone"
    return "femur"


def _pick_view(row: dict[str, str]) -> str:
    for v in ("frontal", "lateral", "oblique"):
        if _as_flag(row.get(v, "0")) == 1:
            return v
    return "frontal"


def _pick_subtype(row: dict[str, str], default_label: str) -> str:
    subtypes = [
        "osteosarcoma", "chondrosarcoma", "ewing sarcoma", "osteochondroma",
        "giant cell tumor", "simple bone cyst", "aneurysmal bone cyst",
        "osteofibroma", "enchondroma", "fibrous dysplasia",
    ]
    for col, val in row.items():
        cl = col.strip().lower()
        if any(s in cl for s in subtypes) and _as_flag(val) == 1:
            return col.strip().title()
    return default_label


def download_heldout_test_samples() -> None:
    print("Selecting 6 held-out test X-rays strictly from test_ids.txt...")
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    test_ids = set((META_DIR / "test_ids.txt").read_text(encoding="utf-8").split())
    rows = [r for r in read_xlsx_rows(META_DIR / "dataset.xlsx") if r.get("image_id", "") in test_ids]

    normals = [r for r in rows if _as_flag(r.get("benign", "0")) == 0 and _as_flag(r.get("malignant", "0")) == 0]
    benigns = [r for r in rows if _as_flag(r.get("benign", "0")) == 1 and _as_flag(r.get("malignant", "0")) == 0]
    malignants = [r for r in rows if _as_flag(r.get("malignant", "0")) == 1]

    # Prefer Osteosarcoma cases for the malignant samples if present in metadata columns
    osteo_rows = [
        r for r in malignants
        if any("osteosarcoma" in k.lower() and _as_flag(v) == 1 for k, v in r.items())
    ]
    ordered_mal = osteo_rows + [r for r in malignants if r not in osteo_rows]

    picked = [
        ("normal_1.jpeg", 0, "Normal", normals[0]),
        ("normal_2.jpeg", 0, "Normal", normals[1]),
        ("benign_1.jpeg", 1, "Benign", benigns[0]),
        ("benign_2.jpeg", 1, "Benign", benigns[1]),
        ("malignant_1.jpeg", 2, "Malignant", ordered_mal[0]),
        ("malignant_2.jpeg", 2, "Malignant", ordered_mal[1]),
    ]

    manifest = []
    for out_name, cls_idx, cls_name, row in picked:
        img_id = row["image_id"]
        dest = SAMPLES_DIR / out_name
        if not dest.is_file():
            _download_url(f"{GH_RAW_BASE}/static/samples/{out_name}", dest)
        subtype = _pick_subtype(row, "No Tumor" if cls_idx == 0 else f"{cls_name} Bone Tumor")
        age_raw = row.get("age", "35")
        try:
            age_val = int(round(float(age_raw)))
        except Exception:
            age_val = 35
        gender_val = "F" if str(row.get("gender", "M")).strip().upper().startswith("F") else "M"
        bone_val = _pick_bone(row)
        view_val = _pick_view(row)

        manifest.append(
            {
                "id": out_name,
                "filename": out_name,
                "original_image_id": img_id,
                "class_idx": cls_idx,
                "class_name": cls_name,
                "label": f"{cls_name} · {subtype}" if cls_idx > 0 else f"Normal · #{out_name[-6]}",
                "subtype": subtype,
                "age": age_val,
                "gender": gender_val,
                "bone": bone_val,
                "view": view_val,
                "url": f"/static/samples/{out_name}",
            }
        )
        print(f"  -> {out_name} (BTXRD {img_id}: {cls_name}, {subtype}, {age_val}{gender_val}, {bone_val}, {view_val})")

    (SAMPLES_DIR / "samples_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def main() -> None:
    download_checkpoints()
    download_training_references()
    download_heldout_test_samples()
    print("\nAll BTXRD Bone Cancer checkpoints, training references, metadata, and 6 test samples ready!")


if __name__ == "__main__":
    main()
