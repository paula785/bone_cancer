"""Generate 4 self-contained Google Colab GPU training notebooks under notebooks/."""

from __future__ import annotations

import json
import uuid
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
NOTEBOOKS_DIR = BASE_DIR / "notebooks"


def _md_cell(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "id": uuid.uuid4().hex[:10],
        "metadata": {},
        "source": [line + "\n" for line in text.strip("\n").splitlines()],
    }


def _code_cell(code: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "id": uuid.uuid4().hex[:10],
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in code.strip("\n").splitlines()],
    }


def _wrap_notebook(cells: list[dict], title: str) -> dict:
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "colab": {
                "name": title,
                "provenance": [],
                "gpuType": "T4",
            },
            "kernelspec": {
                "display_name": "Python 3",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.10.12",
            },
            "accelerator": "GPU",
        },
        "cells": cells,
    }


SHARED_DATASET_SETUP = '''# Download BTXRD dataset splits & radiographs (or mount Google Drive)
import os
import subprocess
from pathlib import Path

USE_DRIVE = False  # Set True if you already stored BTXRD in Google Drive
WORK_DIR = Path("/content/btxrd_work")
WORK_DIR.mkdir(parents=True, exist_ok=True)
os.chdir(WORK_DIR)

if USE_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    DATASET_DIR = Path("/content/drive/MyDrive/BTXRD")
    SPLITS_DIR = Path("/content/drive/MyDrive/bone_cancer/training_reference/btxrd_metadata")
else:
    REPO_DIR = WORK_DIR / "bone_cancer"
    if not REPO_DIR.exists():
        subprocess.check_call(
            ["git", "clone", "--depth", "1", "https://github.com/paula785/bone_cancer.git", str(REPO_DIR)]
        )
    BTXRD_DIR = WORK_DIR / "BTXRD"
    if not BTXRD_DIR.exists():
        subprocess.check_call(
            ["git", "clone", "--depth", "1", "https://github.com/SHUNHANYAO/BTXRD.git", str(BTXRD_DIR)]
        )
    DATASET_DIR = BTXRD_DIR
    SPLITS_DIR = REPO_DIR / "training_reference" / "btxrd_metadata"

EXPORT_DIR = WORK_DIR / "exported_models"
EXPORT_DIR.mkdir(parents=True, exist_ok=True)

print("Dataset Excel:", DATASET_DIR / "dataset.xlsx", (DATASET_DIR / "dataset.xlsx").exists())
print("Images Folder:", DATASET_DIR / "images", (DATASET_DIR / "images").exists())
print("Splits Folder:", SPLITS_DIR, (SPLITS_DIR / "test_ids.txt").exists())'''


def build_nb1_yolov8() -> dict:
    cells = [
        _md_cell(
            """# Model 1: YOLOv8-Seg Bone Tumor Detector & Pixel Segmenter (BTXRD)

Train **YOLOv8s-Seg** (`YOLOv8.pt`) on Google Colab GPU to localize and segment **Benign** and **Malignant** primary bone tumors on clinical X-rays.

**Trained By:** `paula_samy`
**Dataset:** BTXRD (*Nature Scientific Data*, 2025; Yao et al., DOI `10.1038/s41597-025-04642-w`)
**Output Weight for BoneScan PACS:** `models/btxrd_yolov8/YOLOv8.pt`"""
        ),
        _code_cell(
            """!pip install -q ultralytics albumentations openpyxl scikit-learn tqdm
import torch
print("PyTorch:", torch.__version__, "| CUDA:", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")"""
        ),
        _code_cell(SHARED_DATASET_SETUP),
        _md_cell("## 1. Build YOLO Polygon Segmentation Dataset (LAB-CLAHE + Train Augmentations)"),
        _code_cell(
            '''import json
import shutil
import cv2
import albumentations as A
import pandas as pd
from tqdm.auto import tqdm

YOLO_DS = WORK_DIR / "BTXRD_YOLO_Seg"
for sub in ("images/train", "images/val", "images/test", "labels/train", "labels/val", "labels/test"):
    (YOLO_DS / sub).mkdir(parents=True, exist_ok=True)

def read_ids(p: Path) -> set[str]:
    return {line.strip() for line in p.read_text(encoding="utf-8").splitlines() if line.strip()}

def apply_lab_clahe_bgr(img_bgr):
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

def save_yolo_polygons(shape, polygons, label_path: Path):
    h, w = shape[:2]
    lines = []
    for pts, cls_id in polygons:
        if len(pts) >= 3:
            coords = " ".join(f"{min(max(x / w, 0.0), 1.0):.6f} {min(max(y / h, 0.0), 1.0):.6f}" for x, y in pts)
            lines.append(f"{cls_id} {coords}")
    label_path.write_text("\\n".join(lines), encoding="utf-8")

df = pd.read_excel(DATASET_DIR / "dataset.xlsx", engine="openpyxl")
df["tumor"] = ((df["benign"] == 1) | (df["malignant"] == 1)).astype(int)

split_ids = {
    "train": read_ids(SPLITS_DIR / "train_ids.txt"),
    "val": read_ids(SPLITS_DIR / "val_ids.txt"),
    "test": read_ids(SPLITS_DIR / "test_ids.txt"),
}

aug_pipe = A.Compose(
    [
        A.HorizontalFlip(p=0.5),
        A.Rotate(limit=15, p=0.5, border_mode=cv2.BORDER_CONSTANT),
        A.RandomScale(scale_limit=0.12, p=0.4),
        A.RandomBrightnessContrast(p=0.4),
    ],
    keypoint_params=A.KeypointParams(format="xy", remove_invisible=False),
)

ann_dir = DATASET_DIR / "Annotations"
for split_name, ids in split_ids.items():
    sub_df = df[df["image_id"].astype(str).isin(ids)]
    for _, row in tqdm(sub_df.iterrows(), total=len(sub_df), desc=f"Prep {split_name}"):
        img_id = str(row["image_id"])
        stem = Path(img_id).stem
        src_img = DATASET_DIR / "images" / img_id
        if not src_img.is_file():
            continue
        bgr = cv2.imread(str(src_img), cv2.IMREAD_COLOR)
        proc = apply_lab_clahe_bgr(bgr)
        cv2.imwrite(str(YOLO_DS / "images" / split_name / img_id), proc)

        lbl_out = YOLO_DS / "labels" / split_name / f"{stem}.txt"
        if int(row["tumor"]) == 0:
            lbl_out.touch()
            continue

        ann_file = ann_dir / f"{stem}.json"
        polygons = []
        if ann_file.is_file():
            ann = json.loads(ann_file.read_text(encoding="utf-8"))
            cls_id = int(row["malignant"])  # 0=benign, 1=malignant
            for sh in ann.get("shapes", []):
                pts = sh.get("points", [])
                if len(pts) >= 3:
                    polygons.append((pts, cls_id))
        save_yolo_polygons(proc.shape, polygons, lbl_out)

        if split_name == "train" and polygons:
            kps = [pt for poly, _ in polygons for pt in poly]
            for k in range(2):
                aug = aug_pipe(image=proc, keypoints=kps)
                aug_img = aug["image"]
                aug_kps = aug["keypoints"]
                aug_stem = f"{stem}_aug{k}"
                cv2.imwrite(str(YOLO_DS / "images" / "train" / f"{aug_stem}.jpg"), aug_img)
                aug_polys, cursor = [], 0
                for poly, cid in polygons:
                    n_pts = len(poly)
                    aug_polys.append((aug_kps[cursor : cursor + n_pts], cid))
                    cursor += n_pts
                save_yolo_polygons(aug_img.shape, aug_polys, YOLO_DS / "labels" / "train" / f"{aug_stem}.txt")

yaml_text = f"""path: {YOLO_DS.as_posix()}
train: images/train
val: images/val
test: images/test
nc: 2
names: ['benign', 'malignant']
"""
YAML_PATH = YOLO_DS / "btxrd_seg.yaml"
YAML_PATH.write_text(yaml_text, encoding="utf-8")
print("Wrote YOLO config:", YAML_PATH)'''
        ),
        _md_cell("## 2. Train YOLOv8s-Seg on BTXRD"),
        _code_cell(
            '''from ultralytics import YOLO

CONFIG = {
    "epochs": 80,
    "imgsz": 640,
    "batch": 16,
    "patience": 15,
    "lr0": 0.002,
    "seed": 42,
}

model = YOLO("yolov8s-seg.pt")
results = model.train(
    data=str(YAML_PATH),
    epochs=CONFIG["epochs"],
    imgsz=CONFIG["imgsz"],
    batch=CONFIG["batch"],
    patience=CONFIG["patience"],
    lr0=CONFIG["lr0"],
    seed=CONFIG["seed"],
    project=str(WORK_DIR / "yolo_runs"),
    name="btxrd_yolov8s_seg",
    exist_ok=True,
)
best_pt = Path(results.save_dir) / "weights" / "best.pt"
out_pt = EXPORT_DIR / "YOLOv8.pt"
shutil.copy2(best_pt, out_pt)
print("Exported Model 1 checkpoint:", out_pt)'''
        ),
        _md_cell("## 3. Held-Out Test Set Evaluation (`test_ids.txt`) & Weight Download"),
        _code_cell(
            '''import numpy as np
from sklearn.metrics import accuracy_score, classification_report

eval_model = YOLO(str(EXPORT_DIR / "YOLOv8.pt"))
test_df = df[df["image_id"].astype(str).isin(split_ids["test"])].copy()

y_true, y_pred = [], []
for _, row in tqdm(test_df.iterrows(), total=len(test_df), desc="Test Eval"):
    gt = 2 if int(row["malignant"]) == 1 else (1 if int(row["benign"]) == 1 else 0)
    pred = eval_model.predict(str(YOLO_DS / "images" / "test" / str(row["image_id"])), imgsz=640, conf=0.001, verbose=False)[0]
    p_b, p_m = 0.0, 0.0
    if pred.boxes is not None and len(pred.boxes) > 0:
        for c, cf in zip(pred.boxes.cls.cpu().numpy().astype(int), pred.boxes.conf.cpu().numpy()):
            if c == 0:
                p_b = max(p_b, float(cf))
            elif c == 1:
                p_m = max(p_m, float(cf))
    cls_pred = 0 if max(p_b, p_m) < 0.20 else (2 if p_m >= p_b else 1)
    y_true.append(gt)
    y_pred.append(cls_pred)

print(f"3-Class Held-Out Accuracy: {accuracy_score(y_true, y_pred)*100:.2f}%")
print(classification_report(y_true, y_pred, target_names=["Normal", "Benign", "Malignant"]))

# Uncomment in Colab to download directly to PC -> place in d:\\bone_peoject_2\\models\\btxrd_yolov8\\YOLOv8.pt
# from google.colab import files
# files.download(str(EXPORT_DIR / "YOLOv8.pt"))'''
        ),
    ]
    return _wrap_notebook(cells, "01_YOLOv8_Seg_Bone_Tumor_Training.ipynb")


def build_nb2_effnet_b3() -> dict:
    cells = [
        _md_cell(
            """# Model 2: EfficientNet-B3 Multimodal Binary Screening + XAI (BTXRD)

Train **`EfficientNetB3Multimodal`** (`EfficientNet-B3.pt`) on `640×640` LAB-CLAHE letterboxed radiographs fused with a **5D clinical context MLP** (`age_z`, `gender_F`, `frontal`, `lateral`, `oblique`) to screen `Tumor` vs. `No Tumor` and generate `Grad-CAM++` heatmaps.

**Trained By:** `paula_samy`
**Output Weight for BoneScan PACS:** `models/btxrd_effnet_b3/EfficientNet-B3.pt`"""
        ),
        _code_cell(
            """!pip install -q timm scikit-learn openpyxl tqdm matplotlib
import torch
print("PyTorch:", torch.__version__, "| CUDA:", torch.cuda.is_available())"""
        ),
        _code_cell(SHARED_DATASET_SETUP),
        _md_cell("## 1. Preprocessing, 5D Clinical Context Encoder & BTXRD Dataset"),
        _code_cell(
            '''import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

def letterbox_pad(rgb_img: np.ndarray, size: int = 640) -> np.ndarray:
    h, w = rgb_img.shape[:2]
    scale = min(size / max(w, 1), size / max(h, 1))
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = cv2.resize(rgb_img, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    canvas = np.zeros((size, size, 3), dtype=np.uint8)
    top, left = (size - nh) // 2, (size - nw) // 2
    canvas[top : top + nh, left : left + nw] = resized
    return canvas

def preprocess_btxrd_640(img_bgr: np.ndarray, aug_flip: bool = False) -> torch.Tensor:
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lab[:, :, 0])
    rgb = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    if aug_flip and np.random.rand() < 0.5:
        rgb = cv2.flip(rgb, 1)
    sq = letterbox_pad(rgb, 640)
    norm = (sq.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(norm).permute(2, 0, 1).contiguous()

def encode_5d_context(row: pd.Series, age_mean: float, age_std: float) -> torch.Tensor:
    age = pd.to_numeric(row.get("age", 35), errors="coerce")
    age = float(age_mean if pd.isna(age) else age)
    age_z = (age - age_mean) / max(age_std, 1.0)
    gender_f = 1.0 if str(row.get("gender", "M")).strip().upper().startswith("F") else 0.0
    f = float(row.get("frontal", 0) == 1)
    l = float(row.get("lateral", 0) == 1)
    o = float(row.get("oblique", 0) == 1)
    if f + l + o == 0:
        f = 1.0
    return torch.tensor([age_z, gender_f, f, l, o], dtype=torch.float32)

class BTXRDMultimodalBinaryDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, img_dir: Path, age_mean: float, age_std: float, train: bool = False):
        self.df = frame.reset_index(drop=True)
        self.img_dir = img_dir
        self.age_mean = age_mean
        self.age_std = age_std
        self.train = train

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        bgr = cv2.imread(str(self.img_dir / str(row["image_id"])), cv2.IMREAD_COLOR)
        x = preprocess_btxrd_640(bgr, aug_flip=self.train)
        ctx = encode_5d_context(row, self.age_mean, self.age_std)
        y = torch.tensor(float(row["tumor"]), dtype=torch.float32)
        return x, ctx, y

df = pd.read_excel(DATASET_DIR / "dataset.xlsx", engine="openpyxl")
df["tumor"] = ((df["benign"] == 1) | (df["malignant"] == 1)).astype(int)
read_ids = lambda p: {l.strip() for l in p.read_text(encoding="utf-8").splitlines() if l.strip()}

train_df = df[df["image_id"].astype(str).isin(read_ids(SPLITS_DIR / "train_ids.txt"))].copy()
val_df = df[df["image_id"].astype(str).isin(read_ids(SPLITS_DIR / "val_ids.txt"))].copy()
test_df = df[df["image_id"].astype(str).isin(read_ids(SPLITS_DIR / "test_ids.txt"))].copy()

AGE_MEAN = float(pd.to_numeric(train_df["age"], errors="coerce").dropna().mean())
AGE_STD = float(pd.to_numeric(train_df["age"], errors="coerce").dropna().std())
print(f"Splits -> Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)} | Age mean={AGE_MEAN:.2f}, std={AGE_STD:.2f}")'''
        ),
        _md_cell("## 2. Exact `EfficientNetB3Multimodal` Architecture (Matches `app/inference.py`)"),
        _code_cell(
            '''import timm
import torch.nn as nn

class EfficientNetB3Multimodal(nn.Module):
    def __init__(self, model_name: str = "efficientnet_b3", ctx_dim: int = 5, pretrained: bool = True):
        super().__init__()
        self.encoder = timm.create_model(model_name, pretrained=pretrained, features_only=True)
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
        return fused, None, img_only'''
        ),
        _md_cell("## 3. AMP Training Loop & Best Validation ROC-AUC Checkpointing"),
        _code_cell(
            '''from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, classification_report
from tqdm.auto import tqdm

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EPOCHS = 15
BATCH_SIZE = 16
LR = 3e-4

train_loader = DataLoader(BTXRDMultimodalBinaryDataset(train_df, DATASET_DIR / "images", AGE_MEAN, AGE_STD, train=True), batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True)
val_loader = DataLoader(BTXRDMultimodalBinaryDataset(val_df, DATASET_DIR / "images", AGE_MEAN, AGE_STD, train=False), batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
test_loader = DataLoader(BTXRDMultimodalBinaryDataset(test_df, DATASET_DIR / "images", AGE_MEAN, AGE_STD, train=False), batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

model = EfficientNetB3Multimodal(pretrained=True).to(DEVICE)
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda"))

best_auc = 0.0
ckpt_path = EXPORT_DIR / "EfficientNet-B3.pt"

for epoch in range(1, EPOCHS + 1):
    model.train()
    for x, ctx, y in tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}", leave=False):
        x, ctx, y = x.to(DEVICE), ctx.to(DEVICE), y.to(DEVICE).unsqueeze(1)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
            fused, _, img_only = model(x, ctx)
            loss = criterion(fused, y) + 0.3 * criterion(img_only, y)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
    scheduler.step()

    model.eval()
    probs, gts = [], []
    with torch.no_grad():
        for x, ctx, y in val_loader:
            fused, _, _ = model(x.to(DEVICE), ctx.to(DEVICE))
            probs.extend(torch.sigmoid(fused).squeeze(1).cpu().numpy().tolist())
            gts.extend(y.numpy().tolist())
    val_auc = roc_auc_score(gts, probs)
    val_acc = accuracy_score(gts, [1 if p >= 0.5 else 0 for p in probs])
    print(f"Epoch {epoch:02d} | Val Acc={val_acc*100:.2f}% | Val ROC-AUC={val_auc:.4f}")
    if val_auc > best_auc:
        best_auc = val_auc
        torch.save({"state_dict": model.state_dict(), "age_mean": AGE_MEAN, "age_std": AGE_STD}, ckpt_path)'''
        ),
        _md_cell("## 4. Held-Out Test Evaluation (`test_ids.txt`) & Weight Export"),
        _code_cell(
            '''eval_m = EfficientNetB3Multimodal(pretrained=False).to(DEVICE).eval()
ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
eval_m.load_state_dict(ckpt["state_dict"], strict=True)

probs, gts = [], []
with torch.no_grad():
    for x, ctx, y in test_loader:
        fused, _, _ = eval_m(x.to(DEVICE), ctx.to(DEVICE))
        probs.extend(torch.sigmoid(fused).squeeze(1).cpu().numpy().tolist())
        gts.extend(y.numpy().tolist())

preds = [1 if p >= 0.5 else 0 for p in probs]
print(f"Held-Out Test Acc={accuracy_score(gts, preds)*100:.2f}% | F1={f1_score(gts, preds):.4f} | ROC-AUC={roc_auc_score(gts, probs):.4f}")
print(classification_report(gts, preds, target_names=["No Tumor", "Tumor"]))

# Download for BoneScan PACS -> d:\\bone_peoject_2\\models\\btxrd_effnet_b3\\EfficientNet-B3.pt
# from google.colab import files
# files.download(str(ckpt_path))'''
        ),
    ]
    return _wrap_notebook(cells, "02_EfficientNetB3_Multimodal_XAI_Training.ipynb")


def build_nb3_effnet_v2s_e2() -> dict:
    cells = [
        _md_cell(
            """# Model 3A: EfficientNet-V2-S 3-Class Focal Loss (`E2` ROI Classifier, BTXRD)

Train **`EffNetV2SFocalModel`** (`e2_focal_loss.pth`) on `384×384` lesion ROI crops from BTXRD polygon/bounding-box annotations using **3-Class Focal Loss** (`gamma=2.0`) to counter the Malignant bone cancer class imbalance (`9.5%` of cohort).

**Trained By:** `paula_samy`
**Output Weight for BoneScan PACS:** `models/btxrd_effnet_v2s/e2_focal_loss.pth`"""
        ),
        _code_cell(
            """!pip install -q torchvision scikit-learn openpyxl tqdm
import torch
print("PyTorch:", torch.__version__, "| CUDA:", torch.cuda.is_available())"""
        ),
        _code_cell(SHARED_DATASET_SETUP),
        _md_cell("## 1. BTXRD LabelMe ROI Cropper & 384×384 Dataset"),
        _code_cell(
            '''import json
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image

IMAGE_SIZE = 384

def extract_gt_roi(img_bgr: np.ndarray, ann_path: Path, margin: float = 0.20) -> Image.Image:
    h, w = img_bgr.shape[:2]
    crop = img_bgr
    if ann_path.is_file():
        data = json.loads(ann_path.read_text(encoding="utf-8"))
        pts = [pt for sh in data.get("shapes", []) for pt in sh.get("points", [])]
        if pts:
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            x1, x2 = max(0, int(min(xs))), min(w, int(max(xs)))
            y1, y2 = max(0, int(min(ys))), min(h, int(max(ys)))
            px, py = max(16, int(margin * (x2 - x1))), max(16, int(margin * (y2 - y1)))
            cx1, cy1 = max(0, x1 - px), max(0, y1 - py)
            cx2, cy2 = min(w, x2 + px), min(h, y2 + py)
            if cx2 - cx1 >= 24 and cy2 - cy1 >= 24:
                crop = img_bgr[cy1:cy2, cx1:cx2]
    return Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))

train_tf = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.12, contrast=0.12),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
eval_tf = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

class BTXRDROIClass3Dataset(Dataset):
    def __init__(self, frame: pd.DataFrame, img_dir: Path, ann_dir: Path, tf):
        self.df = frame.reset_index(drop=True)
        self.img_dir = img_dir
        self.ann_dir = ann_dir
        self.tf = tf

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img_id = str(row["image_id"])
        bgr = cv2.imread(str(self.img_dir / img_id), cv2.IMREAD_COLOR)
        pil_img = extract_gt_roi(bgr, self.ann_dir / f"{Path(img_id).stem}.json")
        y = 2 if int(row["malignant"]) == 1 else (1 if int(row["benign"]) == 1 else 0)
        return self.tf(pil_img), torch.tensor(y, dtype=torch.long)

df = pd.read_excel(DATASET_DIR / "dataset.xlsx", engine="openpyxl")
read_ids = lambda p: {l.strip() for l in p.read_text(encoding="utf-8").splitlines() if l.strip()}
train_df = df[df["image_id"].astype(str).isin(read_ids(SPLITS_DIR / "train_ids.txt"))].copy()
val_df = df[df["image_id"].astype(str).isin(read_ids(SPLITS_DIR / "val_ids.txt"))].copy()
test_df = df[df["image_id"].astype(str).isin(read_ids(SPLITS_DIR / "test_ids.txt"))].copy()
print(f"3-Class Counts (Train): N={(train_df['benign']==0).sum() - (train_df['malignant']==1).sum()}, B={(train_df['benign']==1).sum()}, M={(train_df['malignant']==1).sum()}")'''
        ),
        _md_cell("## 2. Exact `EffNetV2SFocalModel` & 3-Class Focal Loss"),
        _code_cell(
            '''from torchvision.models import efficientnet_v2_s, EfficientNet_V2_S_Weights

class EffNetV2SFocalModel(nn.Module):
    def __init__(self, pretrained: bool = True):
        super().__init__()
        weights = EfficientNet_V2_S_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = efficientnet_v2_s(weights=weights)
        self.backbone.classifier = nn.Identity()
        self.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(1280, 3))

    def forward(self, image: torch.Tensor):
        return self.classifier(self.backbone(image))

class FocalLoss(nn.Module):
    def __init__(self, alpha: torch.Tensor | None = None, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(logits, targets, reduction="none")
        pt = torch.exp(-ce)
        focal = ((1.0 - pt) ** self.gamma) * ce
        if self.alpha is not None:
            focal = focal * self.alpha.to(logits.device)[targets]
        return focal.mean()'''
        ),
        _md_cell("## 3. Train `E2` Focal-Loss Model & Export `e2_focal_loss.pth`"),
        _code_cell(
            '''from sklearn.metrics import accuracy_score, f1_score, classification_report
from tqdm.auto import tqdm

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EPOCHS = 18
BATCH_SIZE = 16
LR = 2e-4

train_loader = DataLoader(BTXRDROIClass3Dataset(train_df, DATASET_DIR / "images", DATASET_DIR / "Annotations", train_tf), batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True)
val_loader = DataLoader(BTXRDROIClass3Dataset(val_df, DATASET_DIR / "images", DATASET_DIR / "Annotations", eval_tf), batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
test_loader = DataLoader(BTXRDROIClass3Dataset(test_df, DATASET_DIR / "images", DATASET_DIR / "Annotations", eval_tf), batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

model = EffNetV2SFocalModel(pretrained=True).to(DEVICE)
alpha = torch.tensor([0.25, 0.35, 1.00], dtype=torch.float32)  # Upweight minority Malignant class
criterion = FocalLoss(alpha=alpha, gamma=2.0)
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda"))

best_f1 = 0.0
e2_out = EXPORT_DIR / "e2_focal_loss.pth"

for epoch in range(1, EPOCHS + 1):
    model.train()
    for x, y in tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}", leave=False):
        x, y = x.to(DEVICE), y.to(DEVICE)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
            loss = criterion(model(x), y)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
    scheduler.step()

    model.eval()
    yp, yt = [], []
    with torch.no_grad():
        for x, y in val_loader:
            yp.extend(model(x.to(DEVICE)).argmax(dim=1).cpu().numpy().tolist())
            yt.extend(y.numpy().tolist())
    vf1 = f1_score(yt, yp, average="macro", zero_division=0)
    print(f"Epoch {epoch:02d} | Val Acc={accuracy_score(yt, yp)*100:.2f}% | Val MacroF1={vf1:.4f}")
    if vf1 > best_f1:
        best_f1 = vf1
        torch.save(model.state_dict(), e2_out)

# Test Evaluation
eval_m = EffNetV2SFocalModel(pretrained=False).to(DEVICE).eval()
eval_m.load_state_dict(torch.load(e2_out, map_location=DEVICE, weights_only=True))
tp, tt = [], []
with torch.no_grad():
    for x, y in test_loader:
        tp.extend(eval_m(x.to(DEVICE)).argmax(dim=1).cpu().numpy().tolist())
        tt.extend(y.numpy().tolist())
print(f"Held-Out E2 Test Acc={accuracy_score(tt, tp)*100:.2f}% | Macro F1={f1_score(tt, tp, average='macro'):.4f}")
print(classification_report(tt, tp, target_names=["Normal", "Benign", "Malignant"]))

# Download for BoneScan PACS -> d:\\bone_peoject_2\\models\\btxrd_effnet_v2s\\e2_focal_loss.pth
# from google.colab import files
# files.download(str(e2_out))'''
        ),
    ]
    return _wrap_notebook(cells, "03_EfficientNetV2S_FocalLoss_E2_Training.ipynb")


def build_nb4_effnet_v2s_e3() -> dict:
    cells = [
        _md_cell(
            """# Model 3B: EfficientNet-V2-S + 27-Feature Clinical Metadata (`E3`, BTXRD)

Train **`EffNetV2SMetadataModel`** (`e3_roi_metadata.pth` + `metadata_config.json`) fusing `384×384` lesion ROI features (`1280D`) with a **27-feature clinical & anatomical MLP** (`age_scaled`, `gender`, `center`, 9 bone flags, 6 joint flags, 3 limb/pelvis regions, 3 radiographic views).

**Trained By:** `paula_samy`
**Outputs for BoneScan PACS:**
- `models/btxrd_effnet_v2s/e3_roi_metadata.pth`
- `models/btxrd_effnet_v2s/metadata_config.json`"""
        ),
        _code_cell(
            """!pip install -q torchvision scikit-learn openpyxl tqdm
import torch
print("PyTorch:", torch.__version__, "| CUDA:", torch.cuda.is_available())"""
        ),
        _code_cell(SHARED_DATASET_SETUP),
        _md_cell("## 1. 27-Feature Metadata Schema, Scaler Config & Multimodal ROI Dataset"),
        _code_cell(
            '''import json
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image

IMAGE_SIZE = 384
ANATOMICAL_COLUMNS = [
    "hand", "ulna", "radius", "humerus", "foot", "tibia", "fibula", "femur", "hip bone",
    "ankle-joint", "knee-joint", "hip-joint", "wrist-joint", "elbow-joint", "shoulder-joint",
    "upper limb", "lower limb", "pelvis", "frontal", "lateral", "oblique",
]
FEATURE_NAMES = ["age_scaled", "gender_M", "gender_F", "center_1", "center_2", "center_3"] + ANATOMICAL_COLUMNS

df = pd.read_excel(DATASET_DIR / "dataset.xlsx", engine="openpyxl")
read_ids = lambda p: {l.strip() for l in p.read_text(encoding="utf-8").splitlines() if l.strip()}
train_df = df[df["image_id"].astype(str).isin(read_ids(SPLITS_DIR / "train_ids.txt"))].copy()
val_df = df[df["image_id"].astype(str).isin(read_ids(SPLITS_DIR / "val_ids.txt"))].copy()
test_df = df[df["image_id"].astype(str).isin(read_ids(SPLITS_DIR / "test_ids.txt"))].copy()

ages_train = pd.to_numeric(train_df["age"], errors="coerce").dropna()
META_CONFIG = {
    "feature_names": FEATURE_NAMES,
    "num_features": len(FEATURE_NAMES),
    "gender_categories": ["M", "F"],
    "center_categories": [1, 2, 3],
    "anatomical_columns": ANATOMICAL_COLUMNS,
    "age_scaler_mean": float(ages_train.mean()),
    "age_scaler_scale": float(ages_train.std(ddof=0)),
    "class_names": ["Normal", "Benign", "Malignant"],
    "image_size": IMAGE_SIZE,
}
cfg_out = EXPORT_DIR / "metadata_config.json"
cfg_out.write_text(json.dumps(META_CONFIG, indent=4), encoding="utf-8")
print("Saved:", cfg_out, "| Features:", META_CONFIG["num_features"])

def encode_row_27d(row: pd.Series, cfg: dict) -> torch.Tensor:
    age_val = pd.to_numeric(row.get("age", cfg["age_scaler_mean"]), errors="coerce")
    age_val = float(cfg["age_scaler_mean"] if pd.isna(age_val) else age_val)
    gender = "F" if str(row.get("gender", "M")).strip().upper().startswith("F") else "M"
    center_val = pd.to_numeric(row.get("center", 1), errors="coerce")
    center = 1 if pd.isna(center_val) else int(center_val)

    vals = {
        "age_scaled": (age_val - cfg["age_scaler_mean"]) / max(cfg["age_scaler_scale"], 1e-6),
        "gender_M": int(gender == "M"),
        "gender_F": int(gender == "F"),
        "center_1": int(center == 1),
        "center_2": int(center == 2),
        "center_3": int(center == 3),
    }
    for col in cfg["anatomical_columns"]:
        raw = pd.to_numeric(row.get(col, 0), errors="coerce")
        vals[col] = int(not pd.isna(raw) and int(raw) == 1)
    return torch.tensor([vals[name] for name in cfg["feature_names"]], dtype=torch.float32)

def extract_gt_roi(img_bgr: np.ndarray, ann_path: Path, margin: float = 0.20) -> Image.Image:
    h, w = img_bgr.shape[:2]
    crop = img_bgr
    if ann_path.is_file():
        data = json.loads(ann_path.read_text(encoding="utf-8"))
        pts = [pt for sh in data.get("shapes", []) for pt in sh.get("points", [])]
        if pts:
            xs, ys = [p[0] for p in pts], [p[1] for p in pts]
            x1, x2 = max(0, int(min(xs))), min(w, int(max(xs)))
            y1, y2 = max(0, int(min(ys))), min(h, int(max(ys)))
            px, py = max(16, int(margin * (x2 - x1))), max(16, int(margin * (y2 - y1)))
            cx1, cy1, cx2, cy2 = max(0, x1 - px), max(0, y1 - py), min(w, x2 + px), min(h, y2 + py)
            if cx2 - cx1 >= 24 and cy2 - cy1 >= 24:
                crop = img_bgr[cy1:cy2, cx1:cx2]
    return Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))

train_tf = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.12, contrast=0.12),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
eval_tf = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

class BTXRDMetadataDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, img_dir: Path, ann_dir: Path, cfg: dict, tf):
        self.df = frame.reset_index(drop=True)
        self.img_dir = img_dir
        self.ann_dir = ann_dir
        self.cfg = cfg
        self.tf = tf

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img_id = str(row["image_id"])
        bgr = cv2.imread(str(self.img_dir / img_id), cv2.IMREAD_COLOR)
        pil_img = extract_gt_roi(bgr, self.ann_dir / f"{Path(img_id).stem}.json")
        mvec = encode_row_27d(row, self.cfg)
        y = 2 if int(row["malignant"]) == 1 else (1 if int(row["benign"]) == 1 else 0)
        return self.tf(pil_img), mvec, torch.tensor(y, dtype=torch.long)'''
        ),
        _md_cell("## 2. Exact `EffNetV2SMetadataModel` Architecture (Matches `app/inference.py`)"),
        _code_cell(
            '''from torchvision.models import efficientnet_v2_s, EfficientNet_V2_S_Weights

class EffNetV2SMetadataModel(nn.Module):
    def __init__(self, pretrained: bool = True):
        super().__init__()
        weights = EfficientNet_V2_S_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = efficientnet_v2_s(weights=weights)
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
        return self.classifier(torch.cat([image_features, metadata_features], dim=1))'''
        ),
        _md_cell("## 3. Train `E3` Multimodal Model & Evaluate on Held-Out `test_ids.txt`"),
        _code_cell(
            '''from sklearn.metrics import accuracy_score, f1_score, classification_report
from tqdm.auto import tqdm

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EPOCHS = 18
BATCH_SIZE = 16
LR = 2e-4

train_loader = DataLoader(BTXRDMetadataDataset(train_df, DATASET_DIR / "images", DATASET_DIR / "Annotations", META_CONFIG, train_tf), batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True)
val_loader = DataLoader(BTXRDMetadataDataset(val_df, DATASET_DIR / "images", DATASET_DIR / "Annotations", META_CONFIG, eval_tf), batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
test_loader = DataLoader(BTXRDMetadataDataset(test_df, DATASET_DIR / "images", DATASET_DIR / "Annotations", META_CONFIG, eval_tf), batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

model = EffNetV2SMetadataModel(pretrained=True).to(DEVICE)
class_weights = torch.tensor([0.55, 0.70, 2.20], dtype=torch.float32, device=DEVICE)
criterion = nn.CrossEntropyLoss(weight=class_weights)
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda"))

best_f1 = 0.0
e3_out = EXPORT_DIR / "e3_roi_metadata.pth"

for epoch in range(1, EPOCHS + 1):
    model.train()
    for x, mv, y in tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}", leave=False):
        x, mv, y = x.to(DEVICE), mv.to(DEVICE), y.to(DEVICE)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
            loss = criterion(model(x, mv), y)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
    scheduler.step()

    model.eval()
    yp, yt = [], []
    with torch.no_grad():
        for x, mv, y in val_loader:
            yp.extend(model(x.to(DEVICE), mv.to(DEVICE)).argmax(dim=1).cpu().numpy().tolist())
            yt.extend(y.numpy().tolist())
    vf1 = f1_score(yt, yp, average="macro", zero_division=0)
    print(f"Epoch {epoch:02d} | Val Acc={accuracy_score(yt, yp)*100:.2f}% | Val MacroF1={vf1:.4f}")
    if vf1 > best_f1:
        best_f1 = vf1
        torch.save(model.state_dict(), e3_out)

# Test Evaluation
eval_m = EffNetV2SMetadataModel(pretrained=False).to(DEVICE).eval()
eval_m.load_state_dict(torch.load(e3_out, map_location=DEVICE, weights_only=True))
tp, tt = [], []
with torch.no_grad():
    for x, mv, y in test_loader:
        tp.extend(eval_m(x.to(DEVICE), mv.to(DEVICE)).argmax(dim=1).cpu().numpy().tolist())
        tt.extend(y.numpy().tolist())
print(f"Held-Out E3 Test Acc={accuracy_score(tt, tp)*100:.2f}% | Macro F1={f1_score(tt, tp, average='macro'):.4f}")
print(classification_report(tt, tp, target_names=["Normal", "Benign", "Malignant"]))

# Download for BoneScan PACS -> d:\\bone_peoject_2\\models\\btxrd_effnet_v2s\\
# from google.colab import files
# files.download(str(e3_out))
# files.download(str(cfg_out))'''
        ),
    ]
    return _wrap_notebook(cells, "04_EfficientNetV2S_Metadata27D_E3_Training.ipynb")


def main() -> None:
    NOTEBOOKS_DIR.mkdir(parents=True, exist_ok=True)
    builders = [
        ("01_YOLOv8_Seg_Bone_Tumor_Training.ipynb", build_nb1_yolov8),
        ("02_EfficientNetB3_Multimodal_XAI_Training.ipynb", build_nb2_effnet_b3),
        ("03_EfficientNetV2S_FocalLoss_E2_Training.ipynb", build_nb3_effnet_v2s_e2),
        ("04_EfficientNetV2S_Metadata27D_E3_Training.ipynb", build_nb4_effnet_v2s_e3),
    ]
    for fname, fn in builders:
        out_path = NOTEBOOKS_DIR / fname
        nb = fn()
        out_path.write_text(json.dumps(nb, indent=2), encoding="utf-8")
        print(f"Created: {out_path} ({out_path.stat().st_size:,} bytes, {len(nb['cells'])} cells)")


if __name__ == "__main__":
    main()
