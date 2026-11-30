# Architecture Overview

```mermaid
flowchart LR
  UI[React Upload & Result UI] -->|multipart images| API[FastAPI Endpoints]
  API --> VALIDATE[Decode, Size & Quality Checks]
  VALIDATE --> POSE[MoveNet Lightning Landmarks\nLiteRT CPU / XNNPACK]
  VALIDATE --> PERSON[Person Silhouette Mask\nLiteRT CPU / XNNPACK]
  VALIDATE --> PARSE[SCHP ATR-18 Human Parsing\nONNX Runtime CPU]
  VALIDATE --> GARMENT[OpenCV Garment Mask & Anchors]
  POSE --> MAP[Shoulder Alignment & 25x17 Mesh Correspondence]
  PERSON --> MAP
  GARMENT --> MAP
  PARSE --> MAP
  MAP --> WARP[Boundary-Weighted Mesh & Dense Affine Warp]
  PERSON --> OCC[Protection & Foreground Arm Masks]
  PARSE --> OCC
  POSE --> OCC
  WARP --> OCC
  OCC --> BLEND[Feathered Alpha Composite & Layer Restore]
  BLEND --> QC[Stage Timings & Geometry Diagnostics]
  QC --> UI
```

## Runtime Singletons

All ML runtimes are initialized once during FastAPI `lifespan` startup in [`backend/app/main.py`](backend/app/main.py) and protected with thread locks for safe reuse across requests:

1. **Pose (`backend/app/pose_estimator.py`)**: Loads `backend/models/movenet_lightning_f16.tflite` via `ai-edge-litert` with XNNPACK CPU threads. Produces normalized and pixel coordinates for 9 upper-body landmarks (`nose`, shoulders, elbows, wrists, hips).
2. **Person Segmentation (`backend/app/litert_pose.py`)**: Loads `backend/models/pose_landmarker_lite.task` (detector + landmarker TFLite models) via `ai-edge-litert` on CPU. In default `movenet` mode, its `segment()` helper returns only the person probability mask. Setting `CORTEXIA_POSE_BACKEND=litert` rolls back pose landmark extraction to this runtime.
3. **Human Parsing (`backend/app/human_parser.py`)**: Loads `backend/models/schp-atr-18-int8-static.onnx` using ONNX Runtime's explicit `CPUExecutionProvider` to predict 18 semantic ATR classes. If unavailable, `cv_pipeline.py` falls back to conservative person-silhouette masking.

## Key Design Decisions

- **Registered RGB + Silhouette Warping**: `_dense_mesh_warp` in `backend/app/cv_pipeline.py` computes barycentric inverse coordinates once per `25×17` grid triangle and applies `cv2.remap` to both the garment image and its silhouette mask, keeping edges aligned.
- **Boundary-Weighted Mesh Authority**: `_bounded_boundary_mesh` scales vertex deformation by distance from the garment silhouette so outer edges adapt to the body profile while interior textures (buttons, seams, prints) stay relatively undistorted, capped at `0.18 × shoulder_width`.
- **Foreground Protection**: Face, hair, landmark-derived neck region, face-chroma skin pixels, and confident arm segments are excluded from garment alpha and restored from the original person image after compositing.
