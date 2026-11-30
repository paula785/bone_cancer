"""Comprehensive held-out BTXRD evaluation suite (N=60 strictly from test_ids.txt).

Computes 3-class and binary clinical oncology metrics:
- Accuracy, Balanced Accuracy, Macro/Weighted F1, Macro Precision, Macro Recall, Macro Specificity
- Cohen's Kappa, Matthews Correlation Coefficient (MCC), OvR Macro ROC-AUC & PR-AUC
- Per-class Precision (PPV), Recall (Sensitivity), Specificity, NPV, F1, ROC-AUC, PR-AUC, Confusion Matrix
- Binary Tumor vs. Normal Sensitivity, Specificity, PPV, NPV, FPR, FNR, F1, ROC-AUC, PR-AUC
- Oncology Safety: Malignant Recall, Malignant ROC-AUC/PR-AUC, Malignant-missed-as-Normal rate
- 3-Pipeline Soft-Voting Consensus Ensemble (`Dual + E2 + E3`, equal weights, zero test tuning)
- End-to-end CPU Latency (ms/image) + 4 high-DPI charts under `reports/`.
"""

from __future__ import annotations

import json
import sys
import time
import urllib.request
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
    roc_curve,
)

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from app.crop import run_yolo_tumor_segmentation
from app.inference import BoneCancerInferenceService, predict_unified_consensus
from app.recommendations import CLASS_NAMES
from scripts.download_models import (
    GH_RAW_BASE,
    META_DIR,
    _as_flag,
    _pick_bone,
    _pick_view,
    read_xlsx_rows,
)
from src.preprocessing import (
    encode_effnet_b3_context,
    encode_effnet_v2s_metadata,
    preprocess_btxrd_384,
    preprocess_btxrd_640,
)

BENCHMARK_DIR = BASE_DIR / "data" / "btxrd_test_benchmark"
REPORTS_DIR = BASE_DIR / "reports"

PIPELINE_ORDER = [
    "yolov8_seg",
    "dual_yolo_effnetb3",
    "effnet_v2s_focal",
    "effnet_v2s_metadata",
    "unified_btxrd_consensus",
]
PIPELINE_LABELS = {
    "yolov8_seg": "YOLOv8-Seg (Detector)",
    "dual_yolo_effnetb3": "Dual-Model (YOLOv8 + EffNet-B3)",
    "effnet_v2s_focal": "EffNet-V2-S Focal (E2 + ROI)",
    "effnet_v2s_metadata": "EffNet-V2-S Metadata (E3 + ROI)",
    "unified_btxrd_consensus": "Unified 4-Model Pipeline (Production)",
}
PIPELINE_COLORS = {
    "yolov8_seg": "#0ea5e9",
    "dual_yolo_effnetb3": "#2563eb",
    "effnet_v2s_focal": "#f59e0b",
    "effnet_v2s_metadata": "#10b981",
    "unified_btxrd_consensus": "#a855f7",
}


def _safe_div(num: float, den: float) -> float:
    return float(num / den) if den > 0 else 0.0


def fetch_heldout_btxrd_subset(per_class: int = 20) -> list[dict]:
    """Download & cache a balanced held-out test subset strictly from BTXRD test_ids.txt."""
    BENCHMARK_DIR.mkdir(parents=True, exist_ok=True)
    manifest_file = BENCHMARK_DIR / "manifest.json"
    if manifest_file.is_file():
        cached = json.loads(manifest_file.read_text(encoding="utf-8"))
        if len(cached) == per_class * 3 and all(Path(item["path"]).is_file() for item in cached):
            by_id = {r.get("image_id", ""): r for r in read_xlsx_rows(META_DIR / "dataset.xlsx")}
            for item in cached:
                if item["image_id"] in by_id:
                    item["bone"] = _pick_bone(by_id[item["image_id"]])
            manifest_file.write_text(json.dumps(cached, indent=2), encoding="utf-8")
            return cached

    test_ids = set((META_DIR / "test_ids.txt").read_text(encoding="utf-8").split())
    rows = [r for r in read_xlsx_rows(META_DIR / "dataset.xlsx") if r.get("image_id", "") in test_ids]

    groups = {
        0: [r for r in rows if _as_flag(r.get("benign", "0")) == 0 and _as_flag(r.get("malignant", "0")) == 0],
        1: [r for r in rows if _as_flag(r.get("benign", "0")) == 1 and _as_flag(r.get("malignant", "0")) == 0],
        2: [r for r in rows if _as_flag(r.get("malignant", "0")) == 1],
    }

    items: list[dict] = []
    print(f"Downloading {per_class * 3} held-out BTXRD test radiographs ({per_class}/class)...")
    for cls_idx in (0, 1, 2):
        cdir = BENCHMARK_DIR / CLASS_NAMES[cls_idx].lower()
        cdir.mkdir(parents=True, exist_ok=True)
        for row in groups[cls_idx][:per_class]:
            img_id = row["image_id"]
            dest = cdir / img_id
            if not dest.is_file():
                req = urllib.request.Request(
                    f"{GH_RAW_BASE}/dataset/BTXRD/images/{img_id}",
                    headers={"User-Agent": "Mozilla/5.0"},
                )
                with urllib.request.urlopen(req, timeout=60) as resp:
                    dest.write_bytes(resp.read())

            try:
                age_val = int(round(float(row.get("age", "35"))))
            except Exception:
                age_val = 35
            gender_val = "F" if str(row.get("gender", "M")).strip().upper().startswith("F") else "M"
            items.append(
                {
                    "image_id": img_id,
                    "path": str(dest),
                    "class_idx": cls_idx,
                    "age": age_val,
                    "gender": gender_val,
                    "bone": _pick_bone(row),
                    "view": _pick_view(row),
                }
            )
        print(f"  Cached {CLASS_NAMES[cls_idx]}: {per_class} held-out test X-rays")

    manifest_file.write_text(json.dumps(items, indent=2), encoding="utf-8")
    return items


def _compute_binary_metrics(y_true_bin: np.ndarray, y_pred_bin: np.ndarray, y_score_bin: np.ndarray) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true_bin, y_pred_bin, labels=[0, 1]).ravel()
    acc = _safe_div(tp + tn, tp + tn + fp + fn)
    sens = _safe_div(tp, tp + fn)
    spec = _safe_div(tn, tn + fp)
    ppv = _safe_div(tp, tp + fp)
    npv = _safe_div(tn, tn + fn)
    f1 = float(f1_score(y_true_bin, y_pred_bin, zero_division=0))
    roc = float(roc_auc_score(y_true_bin, y_score_bin)) if len(np.unique(y_true_bin)) > 1 else 0.0
    pr = float(average_precision_score(y_true_bin, y_score_bin)) if len(np.unique(y_true_bin)) > 1 else 0.0
    return {
        "accuracy": round(acc, 4),
        "balanced_accuracy": round(0.5 * (sens + spec), 4),
        "f1": round(f1, 4),
        "sensitivity": round(sens, 4),
        "specificity": round(spec, 4),
        "ppv": round(ppv, 4),
        "npv": round(npv, 4),
        "fpr": round(_safe_div(fp, fp + tn), 4),
        "fnr": round(_safe_div(fn, fn + tp), 4),
        "roc_auc": round(roc, 4),
        "pr_auc": round(pr, 4),
        "cohen_kappa": round(float(cohen_kappa_score(y_true_bin, y_pred_bin)), 4),
        "mcc": round(float(matthews_corrcoef(y_true_bin, y_pred_bin)), 4),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
    }


def _compute_3class_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_probs: np.ndarray,
    latencies_ms: list[float],
) -> dict:
    probs_norm = np.clip(y_probs.astype(float), 1e-8, 1.0)
    probs_norm = probs_norm / probs_norm.sum(axis=1, keepdims=True)

    acc = float(accuracy_score(y_true, y_pred))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    kappa = float(cohen_kappa_score(y_true, y_pred))
    mcc = float(matthews_corrcoef(y_true, y_pred))
    macro_roc_auc = float(roc_auc_score(y_true, probs_norm, multi_class="ovr", average="macro"))

    report = classification_report(
        y_true, y_pred, labels=[0, 1, 2], target_names=CLASS_NAMES, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])

    per_class: dict[str, dict] = {}
    specs, pr_aucs = [], []
    total = int(cm.sum())
    for c in range(3):
        tp = int(cm[c, c])
        fn = int(cm[c, :].sum() - tp)
        fp = int(cm[:, c].sum() - tp)
        tn = int(total - tp - fn - fp)
        spec = _safe_div(tn, tn + fp)
        npv = _safe_div(tn, tn + fn)
        y_bin_c = (y_true == c).astype(int)
        roc_c = float(roc_auc_score(y_bin_c, probs_norm[:, c]))
        pr_c = float(average_precision_score(y_bin_c, probs_norm[:, c]))
        specs.append(spec)
        pr_aucs.append(pr_c)
        per_class[CLASS_NAMES[c]] = {
            "precision": round(float(report[CLASS_NAMES[c]]["precision"]), 4),
            "recall": round(float(report[CLASS_NAMES[c]]["recall"]), 4),
            "specificity": round(spec, 4),
            "npv": round(npv, 4),
            "f1": round(float(report[CLASS_NAMES[c]]["f1-score"]), 4),
            "roc_auc": round(roc_c, 4),
            "pr_auc": round(pr_c, 4),
            "support": int(report[CLASS_NAMES[c]]["support"]),
        }

    # Binary Tumor [Benign+Malignant] vs. Normal
    y_true_bin = (y_true > 0).astype(int)
    y_pred_bin = (y_pred > 0).astype(int)
    y_score_bin = probs_norm[:, 1] + probs_norm[:, 2]
    bin_m = _compute_binary_metrics(y_true_bin, y_pred_bin, y_score_bin)

    mal_total = int((y_true == 2).sum())
    mal_missed_normal = int(((y_true == 2) & (y_pred == 0)).sum())

    return {
        "accuracy": round(acc, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "macro_precision": round(float(report["macro avg"]["precision"]), 4),
        "macro_recall": round(float(report["macro avg"]["recall"]), 4),
        "macro_specificity": round(float(np.mean(specs)), 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "macro_roc_auc": round(macro_roc_auc, 4),
        "macro_pr_auc": round(float(np.mean(pr_aucs)), 4),
        "cohen_kappa": round(kappa, 4),
        "mcc": round(mcc, 4),
        "binary_tumor_acc": bin_m["accuracy"],
        "binary_tumor_f1": bin_m["f1"],
        "binary_sensitivity": bin_m["sensitivity"],
        "binary_specificity": bin_m["specificity"],
        "binary_ppv": bin_m["ppv"],
        "binary_npv": bin_m["npv"],
        "binary_fpr": bin_m["fpr"],
        "binary_fnr": bin_m["fnr"],
        "binary_roc_auc": bin_m["roc_auc"],
        "binary_pr_auc": bin_m["pr_auc"],
        "malignant_recall": per_class["Malignant"]["recall"],
        "malignant_precision": per_class["Malignant"]["precision"],
        "malignant_specificity": per_class["Malignant"]["specificity"],
        "malignant_roc_auc": per_class["Malignant"]["roc_auc"],
        "malignant_pr_auc": per_class["Malignant"]["pr_auc"],
        "malignant_missed_as_normal_count": mal_missed_normal,
        "malignant_missed_as_normal_rate": round(_safe_div(mal_missed_normal, mal_total), 4),
        "mean_latency_ms": round(float(np.mean(latencies_ms)), 1) if latencies_ms else 0.0,
        "median_latency_ms": round(float(np.median(latencies_ms)), 1) if latencies_ms else 0.0,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def _generate_charts(
    results: dict[str, dict],
    y_true: np.ndarray,
    probs_map: dict[str, np.ndarray],
    dual_agreed_acc: float,
    agreement_rate: float,
) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams["savefig.dpi"] = 300

    n_total = len(y_true)
    keys = PIPELINE_ORDER
    w = 0.16

    # 1. Benchmark Comparison Chart
    metric_keys = [
        "accuracy",
        "macro_f1",
        "macro_roc_auc",
        "binary_tumor_acc",
        "binary_tumor_f1",
        "malignant_recall",
    ]
    metric_titles = [
        "3-Class Acc",
        "Macro F1",
        "Macro ROC-AUC",
        "Tumor/Norm Acc",
        "Binary Tumor F1",
        "Malignant Recall",
    ]
    x = np.arange(len(metric_keys))
    fig, ax = plt.subplots(figsize=(15, 5.8))
    for idx, k in enumerate(keys):
        vals = [results[k][m] for m in metric_keys]
        bars = ax.bar(x + (idx - 2.0) * w, vals, w, label=PIPELINE_LABELS[k], color=PIPELINE_COLORS[k])
        ax.bar_label(bars, fmt="%.2f", fontsize=7.0, padding=2)

    ax.set_xticks(x)
    ax.set_xticklabels(metric_titles, fontweight="bold")
    ax.set_ylim(0, 1.18)
    ax.set_ylabel("Score")
    ax.set_title(
        f"Held-Out BTXRD Evaluation (N={n_total} · Dual-Model Agreed Acc={dual_agreed_acc*100:.1f}% on {agreement_rate*100:.1f}% Agreed)",
        fontweight="bold",
    )
    ax.legend(loc="upper right", ncol=2, fontsize=8.2)
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "benchmark_comparison.png", bbox_inches="tight")
    plt.close(fig)

    # 2. Confusion Matrices
    fig, axes = plt.subplots(1, 5, figsize=(23.5, 4.7))
    for ax, k in zip(axes, keys):
        cm = np.array(results[k]["confusion_matrix"])
        cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        annot = np.array([[f"{cm[i, j]}\n({cm_norm[i, j]*100:.0f}%)" for j in range(3)] for i in range(3)])
        sns.heatmap(
            cm_norm,
            annot=annot,
            fmt="",
            cmap="Blues",
            xticklabels=CLASS_NAMES,
            yticklabels=CLASS_NAMES,
            vmin=0,
            vmax=1,
            ax=ax,
        )
        ax.set_title(
            f"{PIPELINE_LABELS[k]}\nAcc={results[k]['accuracy']:.2f} · F1={results[k]['macro_f1']:.2f} · AUC={results[k]['macro_roc_auc']:.2f}",
            fontweight="bold",
            fontsize=8.6,
        )
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")

    fig.suptitle(f"Held-Out BTXRD Test Confusion Matrices (N={n_total})", fontsize=12.5, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    plt.savefig(REPORTS_DIR / "confusion_matrices.png", bbox_inches="tight")
    plt.close(fig)

    # 3. Per-Class F1 Chart
    fig, ax = plt.subplots(figsize=(12.5, 5.4))
    cx = np.arange(3)
    for idx, k in enumerate(keys):
        f1s = [results[k]["per_class"][CLASS_NAMES[c]]["f1"] for c in range(3)]
        bars = ax.bar(cx + (idx - 2.0) * w, f1s, w, label=PIPELINE_LABELS[k], color=PIPELINE_COLORS[k])
        ax.bar_label(bars, fmt="%.2f", fontsize=7.5, padding=2)

    ax.set_xticks(cx)
    ax.set_xticklabels(["Normal", "Benign Bone Tumor", "Malignant Bone Cancer"], fontweight="bold")
    ax.set_ylim(0, 1.18)
    ax.set_ylabel("F1-Score")
    ax.set_title(f"Per-Class Held-Out Test F1-Score Breakdown (N={n_total})", fontweight="bold")
    ax.legend(ncol=2, fontsize=8.5)
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "per_class_f1.png", bbox_inches="tight")
    plt.close(fig)

    # 4. ROC Curves (Binary Tumor Screening + Malignant Bone Cancer OvR)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.6))
    y_bin = (y_true > 0).astype(int)
    y_mal = (y_true == 2).astype(int)

    for k in keys:
        probs = probs_map[k]
        probs_n = probs / np.maximum(probs.sum(axis=1, keepdims=True), 1e-8)
        score_bin = probs_n[:, 1] + probs_n[:, 2]
        fpr, tpr, _ = roc_curve(y_bin, score_bin)
        ax1.plot(
            fpr,
            tpr,
            lw=2.1,
            color=PIPELINE_COLORS[k],
            label=f"{PIPELINE_LABELS[k]} (AUC={results[k]['binary_roc_auc']:.3f})",
        )

        fpr_m, tpr_m, _ = roc_curve(y_mal, probs_n[:, 2])
        ax2.plot(
            fpr_m,
            tpr_m,
            lw=2.1,
            color=PIPELINE_COLORS[k],
            label=f"{PIPELINE_LABELS[k]} (AUC={results[k]['malignant_roc_auc']:.3f})",
        )

    eb3_score = probs_map["effnet_b3_binary"]
    fpr_eb3, tpr_eb3, _ = roc_curve(y_bin, eb3_score)
    ax1.plot(
        fpr_eb3,
        tpr_eb3,
        lw=2.0,
        ls="--",
        color="#f43f5e",
        label=f"EffNet-B3 Binary Only (AUC={results['effnet_b3_binary']['roc_auc']:.3f})",
    )

    for ax, title in (
        (ax1, "Binary Screening ROC: Tumor vs. Normal"),
        (ax2, "Oncology ROC: Malignant Bone Cancer vs. Rest"),
    ):
        ax.plot([0, 1], [0, 1], "k:", lw=1.2, alpha=0.6)
        ax.set_xlabel("False Positive Rate (1 - Specificity)")
        ax.set_ylabel("True Positive Rate (Sensitivity)")
        ax.set_title(title, fontweight="bold")
        ax.legend(loc="lower right", fontsize=8.0)

    fig.suptitle(f"Held-Out BTXRD Receiver Operating Characteristic Curves (N={n_total})", fontsize=12.5, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(REPORTS_DIR / "roc_curves.png", bbox_inches="tight")
    plt.close(fig)


def evaluate_system(per_class: int = 20) -> dict:
    import torch

    items = fetch_heldout_btxrd_subset(per_class=per_class)
    svc = BoneCancerInferenceService()
    if not svc.loaded_models:
        raise RuntimeError("No Bone Cancer models loaded. Run `python scripts/download_models.py` first.")

    y_true = np.array([it["class_idx"] for it in items], dtype=int)
    preds_yolo, preds_dual, preds_e2, preds_e3, preds_uni = [], [], [], [], []
    probs_yolo_list, probs_dual_list, probs_e2_list, probs_e3_list, probs_uni_list = [], [], [], [], []
    effb3_bin_preds, effb3_bin_probs, yolo_bin_preds = [], [], []
    lat_yolo, lat_dual, lat_e2, lat_e3, lat_uni = [], [], [], [], []

    for it in items:
        img_bgr = cv2.imread(it["path"], cv2.IMREAD_COLOR)

        t0 = time.perf_counter()
        yolo_res = run_yolo_tumor_segmentation(svc.yolo_model, img_bgr, conf_thresh=0.10)
        yolo_ms = (time.perf_counter() - t0) * 1000.0
        lat_yolo.append(yolo_ms)
        preds_yolo.append(yolo_res["yolo_class3"])
        yolo_bin_preds.append(1 if yolo_res["yolo_label"] == "Tumor" else 0)

        pb_y, pm_y = float(yolo_res["p_benign"]), float(yolo_res["p_malignant"])
        p_t_yolo = min(1.0, max(pb_y, pm_y)) if yolo_res["detections"] else 0.0
        if pb_y + pm_y > 1e-6:
            p_y_vec = [1.0 - p_t_yolo, p_t_yolo * pb_y / (pb_y + pm_y), p_t_yolo * pm_y / (pb_y + pm_y)]
        else:
            p_y_vec = [1.0, 0.0, 0.0]
        probs_yolo_list.append(p_y_vec)

        t1 = time.perf_counter()
        prep640 = preprocess_btxrd_640(img_bgr)
        ctx_t = encode_effnet_b3_context(age=it["age"], gender=it["gender"], view=it["view"])
        with torch.no_grad():
            fused, _, _ = svc.effnet_b3(prep640["tensor"], ctx_t)
            tumor_prob = float(torch.sigmoid(fused).item())

        effb3_bin = 1 if tumor_prob >= 0.5 else 0
        effb3_bin_preds.append(effb3_bin)
        effb3_bin_probs.append(tumor_prob)

        if pb_y + pm_y > 1e-6:
            benign_share = pb_y / (pb_y + pm_y)
            mal_share = pm_y / (pb_y + pm_y)
        else:
            roi_img = yolo_res["primary_roi_bgr"] if yolo_res["detections"] else img_bgr
            p384_fb = preprocess_btxrd_384(roi_img)
            mvec_fb = encode_effnet_v2s_metadata(svc.v2s_config, age=it["age"], gender=it["gender"], bone=it["bone"], view=it["view"])
            with torch.no_grad():
                e3_fb = torch.softmax(svc.e3_model(p384_fb["tensor"], mvec_fb), dim=1)[0].numpy()
            denom = max(float(e3_fb[1] + e3_fb[2]), 1e-6)
            benign_share = float(e3_fb[1]) / denom
            mal_share = float(e3_fb[2]) / denom

        probs_dual_list.append([1.0 - tumor_prob, tumor_prob * benign_share, tumor_prob * mal_share])
        preds_dual.append(0 if effb3_bin == 0 else (2 if mal_share >= benign_share else 1))
        lat_dual.append(yolo_ms + (time.perf_counter() - t1) * 1000.0)

        roi_img = yolo_res["primary_roi_bgr"] if yolo_res["detections"] else img_bgr

        t2 = time.perf_counter()
        p384 = preprocess_btxrd_384(roi_img)
        with torch.no_grad():
            e2_p = torch.softmax(svc.e2_model(p384["tensor"]), dim=1)[0].numpy().astype(float)
        lat_e2.append(yolo_ms + (time.perf_counter() - t2) * 1000.0)
        preds_e2.append(int(np.argmax(e2_p)))
        probs_e2_list.append(e2_p.tolist())

        t3 = time.perf_counter()
        p384_e3 = preprocess_btxrd_384(roi_img)
        mvec = encode_effnet_v2s_metadata(svc.v2s_config, age=it["age"], gender=it["gender"], bone=it["bone"], view=it["view"])
        with torch.no_grad():
            e3_p = torch.softmax(svc.e3_model(p384_e3["tensor"], mvec), dim=1)[0].numpy().astype(float)
        lat_e3.append(yolo_ms + (time.perf_counter() - t3) * 1000.0)
        preds_e3.append(int(np.argmax(e3_p)))
        probs_e3_list.append(e3_p.tolist())

        # True production unified_btxrd_consensus execution
        t_u = time.perf_counter()
        uni_out = predict_unified_consensus(
            svc.yolo_model,
            svc.effnet_b3,
            svc.e2_model,
            svc.e3_model,
            svc.v2s_config,
            img_bgr,
            age=it["age"],
            gender=it["gender"],
            bone=it["bone"],
            view=it["view"],
        )
        lat_uni.append((time.perf_counter() - t_u) * 1000.0)
        preds_uni.append(uni_out["predicted_class"])
        probs_uni_list.append(uni_out["probs_3"].tolist())

    p_yolo = np.array(probs_yolo_list, dtype=float)
    p_dual = np.array(probs_dual_list, dtype=float)
    p_e2 = np.array(probs_e2_list, dtype=float)
    p_e3 = np.array(probs_e3_list, dtype=float)
    p_ens = np.array(probs_uni_list, dtype=float)
    preds_ens = np.array(preds_uni, dtype=int)
    lat_ens = lat_uni

    y_true_bin = (y_true > 0).astype(int)
    eb3_arr = np.array(effb3_bin_preds)
    eb3_probs_arr = np.array(effb3_bin_probs, dtype=float)
    yolo_bin_arr = np.array(yolo_bin_preds)
    agreed_mask = eb3_arr == yolo_bin_arr
    agreement_rate = float(agreed_mask.mean())
    dual_agreed_acc = float(accuracy_score(y_true_bin[agreed_mask], eb3_arr[agreed_mask])) if agreed_mask.any() else 0.0
    dual_agreed_f1 = float(f1_score(y_true_bin[agreed_mask], eb3_arr[agreed_mask], zero_division=0)) if agreed_mask.any() else 0.0

    eb3_bin_metrics = _compute_binary_metrics(y_true_bin, eb3_arr, eb3_probs_arr)
    eb3_bin_metrics["agreement_rate"] = round(agreement_rate, 4)
    eb3_bin_metrics["agreed_count"] = int(agreed_mask.sum())
    eb3_bin_metrics["agreed_tumor_vs_normal_acc"] = round(dual_agreed_acc, 4)
    eb3_bin_metrics["agreed_tumor_vs_normal_f1"] = round(dual_agreed_f1, 4)

    results = {
        "yolov8_seg": _compute_3class_metrics(y_true, np.array(preds_yolo), p_yolo, lat_yolo),
        "dual_yolo_effnetb3": _compute_3class_metrics(y_true, np.array(preds_dual), p_dual, lat_dual),
        "effnet_v2s_focal": _compute_3class_metrics(y_true, np.array(preds_e2), p_e2, lat_e2),
        "effnet_v2s_metadata": _compute_3class_metrics(y_true, np.array(preds_e3), p_e3, lat_e3),
        "unified_btxrd_consensus": _compute_3class_metrics(y_true, preds_ens, p_ens, lat_ens),
        "effnet_b3_binary": eb3_bin_metrics,
    }

    probs_map = {
        "yolov8_seg": p_yolo,
        "dual_yolo_effnetb3": p_dual,
        "effnet_v2s_focal": p_e2,
        "effnet_v2s_metadata": p_e3,
        "unified_btxrd_consensus": p_ens,
        "effnet_b3_binary": eb3_probs_arr,
    }
    _generate_charts(results, y_true, probs_map, dual_agreed_acc, agreement_rate)

    summary = {
        "benchmark_size": len(items),
        "per_class_count": per_class,
        "split_source": "Strictly held-out BTXRD test_ids.txt (0% training overlap)",
        "results": results,
    }
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "evaluation_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _write_markdown_report(summary)

    print(f"\n=== Held-Out BTXRD Bone Cancer Evaluation Summary (N={len(items)}) ===")
    for k in PIPELINE_ORDER:
        r = results[k]
        print(
            f"{k:22s} | Acc={r['accuracy']*100:5.2f}% | MacroF1={r['macro_f1']:.4f} "
            f"| MacroAUC={r['macro_roc_auc']:.4f} | Kappa={r['cohen_kappa']:.4f} | MCC={r['mcc']:.4f} "
            f"| BinAcc={r['binary_tumor_acc']*100:5.2f}% | BinF1={r['binary_tumor_f1']:.4f} "
            f"| MalRec={r['malignant_recall']*100:5.2f}% | {r['mean_latency_ms']:.1f}ms"
        )
    print(
        f"EffNet-B3 Binary: Acc={eb3_bin_metrics['accuracy']*100:.2f}%, F1={eb3_bin_metrics['f1']:.4f}, "
        f"AUC={eb3_bin_metrics['roc_auc']:.4f}, Sens={eb3_bin_metrics['sensitivity']*100:.2f}%, "
        f"Spec={eb3_bin_metrics['specificity']*100:.2f}%"
    )
    print(
        f"Dual Agreed ({eb3_bin_metrics['agreed_count']}/{len(items)} = {agreement_rate*100:.2f}%): "
        f"Acc={dual_agreed_acc*100:.2f}%, F1={dual_agreed_f1:.4f}"
    )
    return summary


def _write_markdown_report(summary: dict) -> None:
    results = summary["results"]
    n_total = summary["benchmark_size"]
    per_class = summary["per_class_count"]
    names_md = {
        "yolov8_seg": "Model 1: `YOLOv8-Seg` (Detector & Segmenter)",
        "dual_yolo_effnetb3": "Model 1+2: `Dual-Model` (`YOLOv8-Seg` + `EfficientNet-B3`)",
        "effnet_v2s_focal": "Model 3A: `EfficientNet-V2-S` Focal (`E2 + YOLO ROI`)",
        "effnet_v2s_metadata": "Model 3B: `EfficientNet-V2-S` + 27D Metadata (`E3 + YOLO ROI`)",
        "unified_btxrd_consensus": "**Unified 4-Model Pipeline** (`YOLOv8-Seg` + `EffNet-B3` + `E2` + `E3`)",
    }

    lines = [
        "# BoneScan PACS — Complete Real-Dataset Evaluation Report (BTXRD)",
        "",
        f"> **Held-Out Real Clinical X-Ray Benchmark:** {n_total} radiographs ({per_class} Normal · {per_class} Benign Bone Tumor · {per_class} Malignant Bone Cancer) selected strictly from `training_reference/btxrd_metadata/test_ids.txt` (**0% training overlap**).",
        "",
        "## 1. Overall 3-Class Classification, Agreement & Discrimination Metrics",
        "",
        "| Pipeline | Accuracy | Balanced Acc | Macro Prec | Macro Recall | Macro Spec | Macro F1 | Weighted F1 | Macro ROC-AUC | Macro PR-AUC | Cohen Kappa | MCC | Latency (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k in PIPELINE_ORDER:
        r = results[k]
        lines.append(
            f"| {names_md[k]} | {r['accuracy']*100:.2f}% | {r['balanced_accuracy']*100:.2f}% | "
            f"{r['macro_precision']:.4f} | {r['macro_recall']:.4f} | {r['macro_specificity']*100:.2f}% | "
            f"{r['macro_f1']:.4f} | {r['weighted_f1']:.4f} | {r['macro_roc_auc']:.4f} | {r['macro_pr_auc']:.4f} | "
            f"{r['cohen_kappa']:.4f} | {r['mcc']:.4f} | {r['mean_latency_ms']:.1f} |"
        )

    lines += [
        "",
        "## 2. Binary Tumor Screening (`Tumor vs. Normal`) & Oncology Safety Metrics",
        "",
        "| Pipeline | Tumor Acc | Tumor F1 | Sensitivity | Specificity | PPV | NPV | FPR | FNR | Binary ROC-AUC | Binary PR-AUC | Mal Missed as Normal |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k in PIPELINE_ORDER:
        r = results[k]
        lines.append(
            f"| {names_md[k]} | {r['binary_tumor_acc']*100:.2f}% | {r['binary_tumor_f1']:.4f} | "
            f"{r['binary_sensitivity']*100:.2f}% | {r['binary_specificity']*100:.2f}% | "
            f"{r['binary_ppv']*100:.2f}% | {r['binary_npv']*100:.2f}% | "
            f"{r['binary_fpr']*100:.2f}% | {r['binary_fnr']*100:.2f}% | "
            f"{r['binary_roc_auc']:.4f} | {r['binary_pr_auc']:.4f} | "
            f"{r['malignant_missed_as_normal_count']}/{per_class} ({r['malignant_missed_as_normal_rate']*100:.1f}%) |"
        )

    eb3 = results["effnet_b3_binary"]
    lines.append(
        f"| `EfficientNet-B3` (Binary Classifier Only) | {eb3['accuracy']*100:.2f}% | {eb3['f1']:.4f} | "
        f"{eb3['sensitivity']*100:.2f}% | {eb3['specificity']*100:.2f}% | "
        f"{eb3['ppv']*100:.2f}% | {eb3['npv']*100:.2f}% | "
        f"{eb3['fpr']*100:.2f}% | {eb3['fnr']*100:.2f}% | "
        f"{eb3['roc_auc']:.4f} | {eb3['pr_auc']:.4f} | N/A |"
    )

    lines += [
        "",
        "## 3. Per-Class Clinical Performance (`Normal`, `Benign`, `Malignant`)",
        "",
        "| Pipeline | Class | Precision (PPV) | Recall (Sens) | Specificity | NPV | F1-Score | OvR ROC-AUC | PR-AUC | Support |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k in PIPELINE_ORDER:
        for cname in CLASS_NAMES:
            pc = results[k]["per_class"][cname]
            lines.append(
                f"| {names_md[k]} | {cname} | {pc['precision']:.4f} | {pc['recall']*100:.2f}% | "
                f"{pc['specificity']*100:.2f}% | {pc['npv']*100:.2f}% | {pc['f1']:.4f} | "
                f"{pc['roc_auc']:.4f} | {pc['pr_auc']:.4f} | {pc['support']} |"
            )

    lines += [
        "",
        "## 4. Dual-Model Agreement & Full Official `test_ids.txt` (`N=750`) Reference",
        "",
        f"- **Dual-Model Presence Agreement (`YOLOv8-Seg` vs. `EfficientNet-B3`, N={n_total}):** **{eb3['agreement_rate']*100:.2f}%** (`{eb3['agreed_count']}/{n_total}` cases)",
        f"- **Accuracy on Dual-Model Agreed Cases:** **{eb3['agreed_tumor_vs_normal_acc']*100:.2f}%** (Tumor F1 = **{eb3['agreed_tumor_vs_normal_f1']:.4f}**)",
        "- **Full Official BTXRD `test_ids.txt` (`paula_samy` trained checkpoints, `N=750`, from `training_reference/`):**",
        "  - `YOLOv8-Seg`: Accuracy = `86.0%` · No Tumour F1 = `0.89` · Benign F1 = `0.86` · Malignant F1 = `0.72` (Recall = `63.0%`)",
        "  - `EfficientNet-B3 Binary`: Accuracy = `86.0%` · F1 = `0.86` · ROC-AUC = `0.913`",
        "  - `Dual-Model Agreed (N=750)`: Accuracy = `95.4%` across `78.0%` agreed cases",
        "",
        "## 5. Generated Visual Evaluation Charts (`reports/`)",
        "- `reports/benchmark_comparison.png`",
        "- `reports/confusion_matrices.png`",
        "- `reports/per_class_f1.png`",
        "- `reports/roc_curves.png`",
    ]
    (REPORTS_DIR / "EVALUATION_REPORT.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    evaluate_system(per_class=20)
