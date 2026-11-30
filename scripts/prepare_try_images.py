"""Organize the 60 held-out real BTXRD test radiographs into BTXRD_Xrays_To_Try/ for manual testing."""

from __future__ import annotations

import json
import re
import shutil
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from app.recommendations import CLASS_NAMES
from scripts.download_models import META_DIR, _pick_bone, _pick_subtype, read_xlsx_rows

BENCHMARK_MANIFEST = BASE_DIR / "data" / "btxrd_test_benchmark" / "manifest.json"
OUT_ROOT = BASE_DIR / "BTXRD_Xrays_To_Try"

CLASS_FOLDERS = {
    0: "1_Normal_Bone",
    1: "2_Benign_Bone_Tumor",
    2: "3_Malignant_Bone_Cancer",
}


def _slug(text: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9]+", "_", text.strip())
    return cleaned.strip("_") or "Unknown"


def prepare_try_images() -> list[dict]:
    if not BENCHMARK_MANIFEST.is_file():
        raise FileNotFoundError(f"Missing cached benchmark manifest: {BENCHMARK_MANIFEST}")

    items = json.loads(BENCHMARK_MANIFEST.read_text(encoding="utf-8"))
    if len(items) != 60:
        raise RuntimeError(f"Expected 60 cached test radiographs in manifest, found {len(items)}.")

    for it in items:
        src = Path(it["path"])
        if not src.is_file():
            raise FileNotFoundError(f"Missing cached radiograph: {src}")

    xlsx_rows = read_xlsx_rows(META_DIR / "dataset.xlsx")
    row_by_id = {r.get("image_id", "").strip(): r for r in xlsx_rows if r.get("image_id", "").strip()}

    if OUT_ROOT.exists():
        shutil.rmtree(OUT_ROOT)
    for folder_name in CLASS_FOLDERS.values():
        (OUT_ROOT / folder_name).mkdir(parents=True, exist_ok=True)

    records: list[dict] = []
    for it in items:
        cls_idx = int(it["class_idx"])
        cls_name = CLASS_NAMES[cls_idx]
        folder_name = CLASS_FOLDERS[cls_idx]
        orig_id = it["image_id"]
        orig_stem = Path(orig_id).stem
        ext = Path(orig_id).suffix or ".jpeg"

        row = row_by_id.get(orig_id, {})
        default_sub = "NoTumor" if cls_idx == 0 else f"{cls_name}Tumor"
        subtype = _pick_subtype(row, default_sub)

        age = int(it.get("age", 35))
        gender = str(it.get("gender", "M"))
        bone = _pick_bone(row) if row else str(it.get("bone", "femur"))
        view = str(it.get("view", "frontal"))

        dest_name = (
            f"{cls_name}_{_slug(subtype)}_Age{age}_{gender}_{_slug(bone)}_{_slug(view)}_{orig_stem}{ext}"
        )
        dest_path = OUT_ROOT / folder_name / dest_name
        shutil.copy2(Path(it["path"]), dest_path)

        records.append(
            {
                "folder": folder_name,
                "filename": dest_name,
                "original_id": orig_id,
                "class_name": cls_name,
                "subtype": subtype,
                "age": age,
                "gender": gender,
                "bone": bone,
                "view": view,
            }
        )

    lines = [
        "# BTXRD Held-Out Test Radiographs Ready to Try (`60` Real X-Rays)",
        "",
        "These **60 real clinical bone radiographs** come strictly from the held-out BTXRD test split (`training_reference/btxrd_metadata/test_ids.txt`, **0% training leakage**): `20 Normal`, `20 Benign Bone Tumor`, and `20 Malignant Bone Cancer`.",
        "",
        "## How to Test in BoneScan PACS",
        "1. Launch [Start_BoneCancer_App.bat](../Start_BoneCancer_App.bat).",
        "2. Drag & drop any `.jpeg` from one of the 3 folders below into **1. Bone X-Ray Input**.",
        "3. Optionally match **Patient Age**, **Gender**, **Bone Site**, and **X-Ray View** in **3. Patient & Clinical Context** (already encoded right in each filename!) and click **Analyze Bone Radiograph**.",
        "",
        "## Want the Full 3,746-Image BTXRD Dataset?",
        "- **Official Nature Scientific Data Paper (2025):** `https://doi.org/10.1038/s41597-025-04642-w`",
        "- **Full Dataset Archive on Figshare (`3,746` X-rays + masks):** `https://figshare.com/articles/dataset/BTXRD/27865398` (DOI `10.6084/m9.figshare.27865398`)",
        "",
        "## Folder Breakdown (`BTXRD_Xrays_To_Try/`)",
        "- `1_Normal_Bone/` — 20 Normal bone radiographs",
        "- `2_Benign_Bone_Tumor/` — 20 Benign bone tumor radiographs",
        "- `3_Malignant_Bone_Cancer/` — 20 Malignant bone cancer radiographs",
        "",
        "## Complete Ground-Truth Manifest (`60` Held-Out X-Rays)",
        "",
        "| # | Folder | Filename | Original BTXRD ID | Ground Truth | Subtype / Label | Age | Gender | Bone Site | View |",
        "|---:|---|---|---|---|---|---:|:---:|---|---|",
    ]
    for idx, r in enumerate(records, start=1):
        lines.append(
            f"| {idx} | `{r['folder']}` | `{r['filename']}` | `{r['original_id']}` | "
            f"**{r['class_name']}** | {r['subtype']} | {r['age']} | {r['gender']} | {r['bone']} | {r['view']} |"
        )

    (OUT_ROOT / "README_IMAGES_GUIDE.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Prepared {len(records)} held-out BTXRD radiographs in {OUT_ROOT}")
    for folder_name in CLASS_FOLDERS.values():
        cnt = len(list((OUT_ROOT / folder_name).glob("*.jpeg")))
        print(f"  - {folder_name}: {cnt} images")
    return records


if __name__ == "__main__":
    prepare_try_images()
