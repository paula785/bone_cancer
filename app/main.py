"""FastAPI server for BoneScan PACS — paula_samy trained BTXRD Bone Cancer detection, segmentation, and Grad-CAM++."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.inference import UNIFIED_MODEL_ID, BoneCancerInferenceService

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"
SAMPLES_DIR = STATIC_DIR / "samples"
MAX_BYTES = 10 * 1024 * 1024  # 10 MB upload ceiling


def create_app(models_dir: Path | None = None, samples_dir: Path | None = None) -> FastAPI:
    resolved_samples_dir = Path(samples_dir) if samples_dir is not None else SAMPLES_DIR
    service = BoneCancerInferenceService(models_dir=models_dir)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        try:
            yield
        finally:
            service.unload()

    app = FastAPI(title="BoneScan PACS · Bone Cancer Detection & XAI", version="3.0.0", lifespan=lifespan)
    app.state.service = service
    app.state.samples_dir = resolved_samples_dir

    def _list_samples() -> list[dict]:
        manifest_path = resolved_samples_dir / "samples_manifest.json"
        if manifest_path.is_file():
            items = json.loads(manifest_path.read_text(encoding="utf-8"))
            return [it for it in items if (resolved_samples_dir / it["filename"]).is_file()]

        if not resolved_samples_dir.exists():
            return []
        fallback = []
        for p in sorted(resolved_samples_dir.iterdir()):
            if p.suffix.lower() not in {".png", ".jpg", ".jpeg", ".bmp"}:
                continue
            name_low = p.stem.lower()
            cls_idx = 2 if "malignant" in name_low else (1 if "benign" in name_low else 0)
            fallback.append(
                {
                    "id": p.name,
                    "filename": p.name,
                    "class_idx": cls_idx,
                    "class_name": ["Normal", "Benign", "Malignant"][cls_idx],
                    "label": p.stem.replace("_", " ").title(),
                    "subtype": p.stem.replace("_", " ").title(),
                    "age": 35,
                    "gender": "M",
                    "bone": "femur",
                    "view": "frontal",
                    "url": f"/static/samples/{p.name}",
                }
            )
        return fallback

    @app.get("/")
    def index():
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/health")
    def health():
        return {"status": "ok"}

    @app.get("/api/status")
    def status():
        st = service.status()
        st["sample_count"] = len(_list_samples())
        return st

    @app.get("/api/models")
    def models_list():
        st = service.status()
        return {
            "default_model_id": st["default_model_id"],
            "loaded_models": st["loaded_models"],
            "catalog": st["catalog"],
            "load_errors": st["load_errors"],
        }

    @app.post("/api/reload-model")
    def reload_model():
        st = service.reload()
        st["sample_count"] = len(_list_samples())
        return st

    @app.get("/api/samples")
    def samples():
        return {"samples": _list_samples()}

    @app.post("/api/analyze")
    async def analyze(
        file: Optional[UploadFile] = File(None),
        sample_id: Optional[str] = Form(None),
        model_id: str = Form(UNIFIED_MODEL_ID),
        age: int = Form(35),
        gender: str = Form("M"),
        bone: str = Form("femur"),
        view: str = Form("frontal"),
        colormap: str = Form("turbo"),
    ):
        if not service.loaded_models:
            raise HTTPException(
                status_code=503,
                detail="Bone Cancer models are not downloaded yet. Run `python scripts/download_models.py` and click Reload Models.",
            )

        if file is not None and getattr(file, "filename", None):
            raw = await file.read(MAX_BYTES + 1)
            if not raw:
                raise HTTPException(status_code=400, detail="Uploaded file is empty.")
            if len(raw) > MAX_BYTES:
                raise HTTPException(status_code=413, detail="File exceeds the 10 MB upload limit.")
            arr = np.frombuffer(raw, dtype=np.uint8)
            img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img_bgr is None:
                raise HTTPException(status_code=415, detail="Unsupported or corrupted image file. Upload PNG or JPG.")
            source_name = file.filename
        elif sample_id:
            safe_name = Path(sample_id).name
            sample_path = resolved_samples_dir / safe_name
            if not sample_path.is_file():
                raise HTTPException(status_code=404, detail=f"Sample '{safe_name}' not found.")
            img_bgr = cv2.imread(str(sample_path), cv2.IMREAD_COLOR)
            if img_bgr is None:
                raise HTTPException(status_code=415, detail=f"Could not decode sample '{safe_name}'.")
            source_name = safe_name
        else:
            raise HTTPException(status_code=400, detail="Provide an uploaded X-ray file or a sample_id.")

        try:
            result = service.analyze_image(
                img_bgr=img_bgr,
                model_id=model_id,
                age=age,
                gender=gender,
                bone=bone,
                view=view,
                colormap=colormap,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

        result["source_name"] = source_name
        return result

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    return app


app = create_app()
