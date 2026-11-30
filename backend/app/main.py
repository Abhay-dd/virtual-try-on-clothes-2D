"""FastAPI server for the Cortexia 2D virtual try-on pipeline."""
from __future__ import annotations

import base64
import io
import logging
import os
import uuid
import zipfile
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from .cv_pipeline import (
    PipelineError,
    analyze_garment,
    analyze_person,
    decode_image,
    image_quality,
    try_on,
)

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("cortexia")

ALLOWED_IMAGE_TYPES = {"image/jpeg", "image/png", "image/webp", "image/bmp"}
MAX_UPLOAD_BYTES = 15 * 1024 * 1024


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Pre-load CPU inference runtimes once at startup."""
    from .litert_pose import get_runtime

    get_runtime()
    selected_backend = os.environ.get("CORTEXIA_POSE_BACKEND", "movenet").lower()
    if selected_backend == "litert":
        log.info("Initialized LiteRT pose and segmentation runtime with CPU XNNPACK")
    else:
        from .pose_estimator import get_pose_estimator

        get_pose_estimator().initialize()
        try:
            from .human_parser import get_human_parser

            get_human_parser()
            log.info(
                "Initialized MoveNet, LiteRT person segmentation, and ATR human parsing on CPU"
            )
        except Exception:
            log.exception(
                "Human parser unavailable; requests will use conservative person-mask replacement"
            )
    yield


app = FastAPI(title="Cortexia AI Virtual Try-On", version="0.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        f"http://{host}:{port}"
        for host in ("localhost", "127.0.0.1")
        for port in range(5173, 5178)
    ],
    allow_methods=["*"],
    allow_headers=["*"],
)


async def read_upload(upload: UploadFile):
    """Validate upload MIME type and size, then decode to a bounded BGR image."""
    if upload.content_type not in ALLOWED_IMAGE_TYPES:
        raise HTTPException(415, "Upload a JPEG, PNG, WebP, or BMP image.")
    raw = await upload.read(MAX_UPLOAD_BYTES + 1)
    try:
        return decode_image(raw)
    except PipelineError as exc:
        raise HTTPException(422, detail={"code": exc.code, "message": str(exc)}) from exc


@app.get("/api/health")
async def health():
    backend = os.environ.get("CORTEXIA_POSE_BACKEND", "movenet").lower()
    if backend == "litert":
        runtime = "litert-1.2.0-cpu-xnnpack-rollback"
    else:
        runtime = "movenet-lightning-litert-1.2.0-cpu-xnnpack+litert-person-segmentation"
    return {
        "status": "ok",
        "pose_runtime": runtime,
        "device": "cpu",
        "opencv": cv2.__version__,
    }


@app.get("/")
async def root():
    return {
        "service": "Cortexia AI Virtual Try-On API",
        "status": "running",
        "health": "/api/health",
        "docs": "/docs",
        "try_on": "POST /api/try-on",
    }


@app.post("/api/person/analyze")
async def person_analyze(person_image: UploadFile = File(...)):
    image = await read_upload(person_image)
    try:
        body = analyze_person(image)
        return {
            "status": "ok",
            "quality": image_quality(image),
            "landmarks": {
                key: {
                    "pixel": lm.pixel,
                    "normalized": lm.normalized,
                    "confidence": lm.confidence,
                }
                for key, lm in body.landmarks.items()
            },
            "geometry": {
                "shoulder_width": body.shoulder_width,
                "torso_width": body.torso_width,
                "torso_length": body.torso_length,
                "shoulder_angle": body.shoulder_angle,
            },
        }
    except PipelineError as exc:
        raise HTTPException(422, detail={"code": exc.code, "message": str(exc)}) from exc


@app.post("/api/garment/analyze")
async def garment_analyze(garment_image: UploadFile = File(...)):
    image = await read_upload(garment_image)
    try:
        garment = analyze_garment(image)
        return {
            "status": "ok",
            "quality": image_quality(image),
            "bounding_box": garment.box,
            "anchors": garment.anchors,
            "anchor_confidence": garment.confidence,
            "mask_pixels": int(cv2.countNonZero(garment.mask)),
        }
    except PipelineError as exc:
        raise HTTPException(422, detail={"code": exc.code, "message": str(exc)}) from exc


@app.post("/api/try-on")
async def tryon(
    person_image: UploadFile = File(...),
    garment_image: UploadFile = File(...),
):
    return await _tryon(person_image, garment_image, debug=False)


@app.post("/api/try-on/debug")
async def tryon_debug(
    person_image: UploadFile = File(...),
    garment_image: UploadFile = File(...),
):
    return await _tryon(person_image, garment_image, debug=True)


async def _tryon(person_upload: UploadFile, garment_upload: UploadFile, debug: bool):
    request_id = str(uuid.uuid4())
    person = await read_upload(person_upload)
    garment = await read_upload(garment_upload)
    debug_path = Path("outputs/debug") / request_id if debug else None

    try:
        result, report = try_on(person, garment, debug_path)
    except PipelineError as exc:
        raise HTTPException(
            422,
            detail={"request_id": request_id, "code": exc.code, "message": str(exc)},
        ) from exc
    except Exception as exc:
        log.exception("Try-on failure request_id=%s", request_id)
        raise HTTPException(
            500,
            detail={
                "request_id": request_id,
                "code": "internal_error",
                "message": (
                    "Try-on could not be completed. Review the server diagnostics "
                    "and try another image."
                ),
            },
        ) from exc

    ok, encoded = cv2.imencode(".png", result)
    if not ok:
        raise HTTPException(500, "Could not encode the result image.")

    report.update(
        {
            "request_id": request_id,
            "status": "ok",
            "result": "data:image/png;base64," + base64.b64encode(encoded).decode(),
            "image_quality": {
                "person": image_quality(person),
                "garment": image_quality(garment),
            },
        }
    )

    if debug and debug_path is not None:
        mem = io.BytesIO()
        with zipfile.ZipFile(mem, "w", zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(debug_path.glob("*.png")):
                archive.write(path, path.name)
        report["debug_zip_base64"] = base64.b64encode(mem.getvalue()).decode()

    return report
