"""Automated unit, integration, and held-out test Accuracy/F1 tests for BoneScan PACS (BTXRD)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from app.crop import check_radiograph_plausibility
from app.main import MAX_BYTES, SAMPLES_DIR, create_app
from app.recommendations import CLASS_NAMES, get_recommendations
from src.gradcam import blend_gradcam, colorize_heatmap
from src.preprocessing import (
    encode_effnet_b3_context,
    encode_effnet_v2s_metadata,
    letterbox_pad,
    preprocess_btxrd_384,
    preprocess_btxrd_640,
)


def _synthetic_xray(h: int = 300, w: int = 400) -> np.ndarray:
    img = np.full((h, w, 3), 25, dtype=np.uint8)
    img[40:260, 120:280] = 195
    return img


class TestPreprocessingAndHelpers(unittest.TestCase):
    def test_btxrd_preprocessing_and_metadata_encoders(self):
        bgr = _synthetic_xray(300, 450)
        p640 = preprocess_btxrd_640(bgr)
        self.assertEqual(p640["raw_rgb_640"].shape, (640, 640, 3))
        self.assertEqual(p640["rgb_uint8"].shape, (640, 640, 3))
        self.assertEqual(tuple(p640["tensor"].shape), (1, 3, 640, 640))

        p384 = preprocess_btxrd_384(bgr)
        self.assertEqual(p384["rgb_uint8"].shape, (384, 384, 3))
        self.assertEqual(tuple(p384["tensor"].shape), (1, 3, 384, 384))

        padded = letterbox_pad(bgr, 640)
        self.assertEqual(padded.shape, (640, 640, 3))

        ctx5 = encode_effnet_b3_context(age=64, gender="M", view="frontal")
        self.assertEqual(tuple(ctx5.shape), (1, 5))

        cfg = json.loads(
            (Path(__file__).resolve().parent.parent / "models" / "btxrd_effnet_v2s" / "metadata_config.json").read_text(
                encoding="utf-8"
            )
        )
        meta27 = encode_effnet_v2s_metadata(cfg, age=64, gender="M", bone="humerus", view="frontal")
        self.assertEqual(tuple(meta27.shape), (1, 27))

        cam = np.linspace(0, 1, 640 * 640, dtype=np.float32).reshape(640, 640)
        self.assertEqual(colorize_heatmap(cam, "turbo").shape, (640, 640, 3))
        self.assertEqual(blend_gradcam(p640["rgb_uint8"], cam, 0.45, "jet").shape, (640, 640, 3))

    def test_plausibility_and_recommendations(self):
        self.assertFalse(check_radiograph_plausibility(_synthetic_xray())["radiograph_warning"])
        sat = np.zeros((224, 224, 3), dtype=np.uint8)
        sat[:, :, 2] = 240
        sat[:, :, 0] = 15
        self.assertTrue(check_radiograph_plausibility(sat)["radiograph_warning"])

        for idx in (0, 1, 2):
            rec = get_recommendations(idx)
            self.assertEqual(rec["class_name"], CLASS_NAMES[idx])
            self.assertIn("NOT a medical device", rec["disclaimer"])
        with self.assertRaises(ValueError):
            get_recommendations(5)


class TestBTXRDBoneCancerModelsAndAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.live_app = create_app()
        cls.client = TestClient(cls.live_app)

    def test_missing_models_503_graceful(self):
        with tempfile.TemporaryDirectory() as tmp:
            empty_app = create_app(models_dir=Path(tmp), samples_dir=Path(tmp))
            c = TestClient(empty_app)
            self.assertFalse(c.get("/api/status").json()["model_loaded"])
            ok, buf = cv2.imencode(".png", _synthetic_xray())
            self.assertTrue(ok)
            res = c.post("/api/analyze", files={"file": ("xray.png", buf.tobytes(), "image/png")})
            self.assertEqual(res.status_code, 503)

    def test_unified_btxrd_pipeline_and_6_samples(self):
        self.assertEqual(self.client.get("/").status_code, 200)
        self.assertEqual(self.client.get("/api/health").json()["status"], "ok")

        st = self.client.get("/api/status").json()
        self.assertTrue(st["model_loaded"])
        self.assertTrue(st["yolo_loaded"])
        self.assertEqual(st["default_model_id"], "unified_btxrd_consensus")
        self.assertEqual(set(st["loaded_models"].keys()), {"unified_btxrd_consensus"})
        self.assertEqual(st["sample_count"], 6)

        samples = self.client.get("/api/samples").json()["samples"]
        self.assertEqual(len(samples), 6)

        # Test Unified Consensus pipeline across all 6 held-out quick samples (Normal, Benign, Malignant)
        for sample_meta in samples:
            sample_id = sample_meta["id"]
            res = self.client.post(
                "/api/analyze",
                data={
                    "sample_id": sample_id,
                    "age": str(sample_meta["age"]),
                    "gender": sample_meta["gender"],
                    "bone": sample_meta["bone"],
                    "view": sample_meta["view"],
                    "colormap": "turbo",
                },
            )
            self.assertEqual(res.status_code, 200)
            payload = res.json()
            self.assertEqual(payload["model_info"]["model_id"], "unified_btxrd_consensus")
            self.assertEqual(
                set(payload["submodel_votes"].keys()),
                {"yolov8_seg", "effnet_b3", "effnet_v2s_e2", "effnet_v2s_e3"},
            )
            self.assertAlmostEqual(sum(p["probability"] for p in payload["probabilities"]), 1.0, places=2)
            for k in ("annotated_url", "preprocessed_url", "gradcam_heatmap_url", "gradcam_overlay_url"):
                self.assertTrue(payload["images"][k].startswith("data:image/png;base64,"))
            self.assertEqual(
                payload["predicted_class"],
                sample_meta["class_idx"],
                f"Expected class {sample_meta['class_idx']} on {sample_id}, got {payload['predicted_class']} ({payload['class_name']})",
            )
            if sample_meta["class_idx"] > 0:
                self.assertEqual(payload["segmentation"]["yolo_label"], "Tumor")

    def test_upload_and_error_handling(self):
        raw_bytes = (SAMPLES_DIR / "malignant_1.jpeg").read_bytes()
        res_up = self.client.post(
            "/api/analyze",
            files={"file": ("osteo.jpeg", raw_bytes, "image/jpeg")},
            data={"age": "64", "gender": "M", "bone": "humerus", "view": "frontal"},
        )
        self.assertEqual(res_up.status_code, 200)

        self.assertEqual(self.client.post("/api/analyze", files={"file": ("e.png", b"", "image/png")}).status_code, 400)
        self.assertEqual(self.client.post("/api/analyze", files={"file": ("b.png", b"bad", "image/png")}).status_code, 415)
        self.assertEqual(
            self.client.post("/api/analyze", files={"file": ("big.png", b"\x00" * (MAX_BYTES + 10), "image/png")}).status_code,
            413,
        )

    def test_model_unload_and_lifespan_shutdown(self):
        svc = self.live_app.state.service
        self.assertTrue(svc.status()["model_loaded"])

        svc.unload()
        self.assertIsNone(svc.yolo_model)
        self.assertIsNone(svc.effnet_b3)
        self.assertIsNone(svc.e2_model)
        self.assertIsNone(svc.e3_model)
        self.assertIsNone(svc.v2s_config)
        self.assertFalse(svc.status()["model_loaded"])

        svc.reload()
        self.assertTrue(svc.status()["model_loaded"])

        with TestClient(self.live_app) as scoped_client:
            self.assertTrue(scoped_client.get("/api/status").json()["model_loaded"])
        # Exiting TestClient triggers FastAPI lifespan shutdown and unloads all models
        self.assertFalse(svc.status()["model_loaded"])

        svc.reload()
        self.assertTrue(svc.status()["model_loaded"])


class TestHeldOutBTXRDAccuracyAndF1(unittest.TestCase):
    def test_heldout_benchmark_report_and_metrics(self):
        reports_dir = Path(__file__).resolve().parent.parent / "reports"
        metrics_file = reports_dir / "evaluation_metrics.json"
        report_md = reports_dir / "EVALUATION_REPORT.md"

        self.assertTrue(metrics_file.is_file(), "Run `python scripts/evaluate_models.py` first.")
        self.assertTrue(report_md.is_file() and report_md.stat().st_size > 200)
        for chart in ("benchmark_comparison.png", "confusion_matrices.png", "per_class_f1.png", "roc_curves.png"):
            cp = reports_dir / chart
            self.assertTrue(cp.is_file() and cp.stat().st_size > 1000)

        data = json.loads(metrics_file.read_text(encoding="utf-8"))
        self.assertEqual(data["benchmark_size"], 60)

        for key in ("yolov8_seg", "dual_yolo_effnetb3", "effnet_v2s_focal", "effnet_v2s_metadata", "unified_btxrd_consensus"):
            m = data["results"][key]
            for field in ("accuracy", "balanced_accuracy", "macro_f1", "weighted_f1", "macro_roc_auc", "cohen_kappa", "mcc", "binary_specificity", "binary_roc_auc"):
                self.assertIn(field, m)

        yolo = data["results"]["yolov8_seg"]
        self.assertGreaterEqual(yolo["accuracy"], 0.75)
        self.assertGreaterEqual(yolo["macro_f1"], 0.75)
        self.assertGreaterEqual(yolo["binary_tumor_f1"], 0.85)
        self.assertGreaterEqual(yolo["macro_roc_auc"], 0.80)

        dual = data["results"]["dual_yolo_effnetb3"]
        self.assertGreaterEqual(dual["accuracy"], 0.70)
        self.assertGreaterEqual(dual["macro_f1"], 0.70)
        self.assertGreaterEqual(dual["binary_roc_auc"], 0.85)

        unified = data["results"]["unified_btxrd_consensus"]
        self.assertGreaterEqual(unified["accuracy"], 0.75)
        self.assertGreaterEqual(unified["macro_roc_auc"], 0.85)

        eb3 = data["results"]["effnet_b3_binary"]
        self.assertGreaterEqual(eb3["agreed_tumor_vs_normal_acc"], 0.90)
        self.assertGreaterEqual(eb3["roc_auc"], 0.85)


if __name__ == "__main__":
    unittest.main()
