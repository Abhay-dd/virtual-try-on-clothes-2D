# Virtual Try-On Clothes 2D (Cortexia AI)

A **CPU-only 2D virtual try-on web application** that fits an upper-body clothing image (shirt, tee, or top) onto a front-facing person photo using classical computer vision and lightweight on-device ML models—with **no GPU, CUDA, PyTorch, TensorFlow, or diffusion models required**.

---

## Table of Contents

- [Overview](#overview)
- [How It Works (Step-by-Step Pipeline)](#how-it-works-step-by-step-pipeline)
- [Tech Stack & Models](#tech-stack--models)
- [Project Structure](#project-structure)
- [Running Locally](#running-locally)
- [API Reference](#api-reference)
- [Running Tests & Benchmarks](#running-tests--benchmarks)
- [Limitations](#limitations)
- [Architecture](#architecture)

---

## Overview

Given two still images:
1. **Person photo** — a clear, front-facing upper-body photo of a person.
2. **Garment photo** — a flat or isolated product image of a top/shirt.

The backend analyzes body pose, person silhouette, semantic clothing/body regions, and garment contours, then warps the garment onto a structured `25×17` torso-adaptive mesh and blends it back onto the person image while preserving the face, neck, hair, exposed skin, and foreground arms.

---

## How It Works (Step-by-Step Pipeline)

The entire try-on pipeline runs in [`backend/app/cv_pipeline.py`](backend/app/cv_pipeline.py) (`try_on`) and executes these stages on CPU:

### 1. Image Validation & Preprocessing
- Accepts JPEG, PNG, WebP, or BMP uploads up to **15 MB**.
- Rejects images smaller than **160 px** on either side and downscales oversized images so their longest side is at most **1800 px**.

### 2. Pose Landmark Estimation (`MoveNet Lightning`)
- [`backend/app/pose_estimator.py`](backend/app/pose_estimator.py) loads the bundled 4.76 MB `movenet_lightning_f16.tflite` model through **AI Edge LiteRT** (`CPU / XNNPACK`).
- Letterboxes the person image to `192×192`, runs inference, and maps 17 COCO keypoints back into original pixel coordinates, keeping the 9 upper-body points needed for fitting:
  - `nose`
  - `left_shoulder`, `right_shoulder`
  - `left_elbow`, `right_elbow`
  - `left_wrist`, `right_wrist`
  - `left_hip`, `right_hip`
- Enforces a minimum confidence threshold (`0.35`) on shoulders and hips so severely occluded poses fail cleanly instead of producing broken warps.

### 3. Person Segmentation & Torso Profile Measurement
- [`backend/app/litert_pose.py`](backend/app/litert_pose.py) runs the bundled `pose_landmarker_lite.task` LiteRT model on CPU to obtain a full-image person probability mask (thresholded at `0.35` and morphologically closed).
- `_measure_torso_profile` scans 49 horizontal/pose-aligned cross-sections from shoulders to hips and extracts the central foreground run nearest the body centerline. This isolates torso width from adjacent arms.

### 4. Semantic Human Parsing (`SCHP ATR-18`)
- [`backend/app/human_parser.py`](backend/app/human_parser.py) runs the quantized INT8 ONNX model (`schp-atr-18-int8-static.onnx`) via **ONNX Runtime `CPUExecutionProvider`**.
- Resizes the image to `512×512`, normalizes channels, and predicts 18 ATR classes (`Upper-clothes`, `Dress`, `Skirt`, `Pants`, `Face`, `Hair`, `Left-arm`, `Right-arm`, etc.).
- These labels identify which pixels belong to existing clothing and which belong to protected regions (face, hair, arms). If the parser is unavailable, the pipeline falls back to conservative geometry-only masks.

### 5. Garment Mask & Anchor Extraction
- `analyze_garment` estimates the background color from border pixels, computes color distance, applies morphological open/close filtering, and extracts the largest connected component (falling back to `cv2.grabCut` if contrast is weak).
- From the garment silhouette, scanlines derive normalized geometry anchors (`neck_left/right`, `shoulder_left/right`, `armhole_left/right`, `side_left/right`, `hem_left/center/right`, `sleeve_left/right`) and split the garment into torso and left/right sleeve regions.

### 6. Global Shoulder Alignment & `25×17` Torso-Adaptive Mesh
- Computes a similarity transform (rotation, uniform scale, translation) aligning the garment's shoulder anchors to the person's shoulder landmarks.
- Builds a **25-row × 17-column** structured grid over the aligned garment:
  - Target rows follow the torso centerline and interpolated left/right body silhouette widths (extending below the hips for longer garments/dresses).
  - Outer sleeve columns blend toward confident elbow/wrist landmarks when arm landmark confidence is `>= 0.45`.
  - When human parsing is available, `_locally_fit_mesh_edges_to_clothing` gently expands outer mesh cross-sections toward parsed source clothing boundaries.

### 7. Boundary-Weighted Deformation & Dense Piecewise-Affine Warp
- `_bounded_boundary_mesh` computes a distance transform from the garment silhouette: **boundary vertices** follow the person's body silhouette strongly, while **interior vertices** (chest, buttons, patterns) stay closer to the rigid similarity alignment to reduce texture distortion. Total vertex displacement is capped at `0.18 × shoulder_width`.
- `_dense_mesh_warp` triangulates every `25×17` grid cell and computes barycentric inverse mapping (`cv2.remap`) so both the garment RGB texture and silhouette mask warp in exact registration.

### 8. Occlusion Protection & Alpha Compositing
- Clips the warped garment mask to the person silhouette and below a nose-to-shoulder neckline cutoff.
- Builds a protection mask combining parsed face/hair, a landmark-derived neck ellipse, face-referenced YCrCb skin chroma inside arm tubes, and pose-guided foreground arm masks (`_foreground_arm_mask`).
- Feathers the final garment mask (`cv2.GaussianBlur`), alpha-blends the warped garment onto the original person photo, layers foreground arms back on top, and restores protected skin/face/hair pixels directly from the source image.

---

## Tech Stack & Models

| Component | Technology | Purpose |
|---|---|---|
| **Frontend** | React, Vite, `lucide-react` | Image upload cards, preview, try-on trigger, PNG download |
| **Backend API** | Python, FastAPI, Uvicorn, `python-multipart` | Multipart image upload endpoints, validation, diagnostics |
| **Pose Estimation** | MoveNet SinglePose Lightning (`movenet_lightning_f16.tflite`, 4.76 MB) via `ai-edge-litert` | 17 COCO keypoints mapped to 9 upper-body landmarks |
| **Person Segmentation** | Pose Landmarker Lite (`pose_landmarker_lite.task`, 5.5 MB) via `ai-edge-litert` | Person foreground silhouette mask (also available as rollback pose backend via `CORTEXIA_POSE_BACKEND=litert`) |
| **Human Parsing** | SCHP ATR-18 INT8 (`schp-atr-18-int8-static.onnx`, 66 MB) via `onnxruntime` | 18-class semantic body & clothing segmentation on CPU |
| **Geometry & Warping** | OpenCV (`opencv-python`), NumPy | Garment extraction, `25×17` mesh warp, occlusion masks, blending |

---

## Project Structure

```text
virtual-try-on-clothes-2D/
├── backend/
│   ├── app/
│   │   ├── main.py              # FastAPI app, startup model loading, HTTP endpoints
│   │   ├── cv_pipeline.py       # Garment/person analysis, mesh warp, occlusion, compositing
│   │   ├── pose_estimator.py    # MoveNet Lightning LiteRT CPU adapter
│   │   ├── litert_pose.py       # LiteRT person segmentation (+ rollback pose runtime)
│   │   └── human_parser.py      # SCHP ATR-18 ONNX Runtime CPU parser
│   ├── models/
│   │   ├── movenet_lightning_f16.tflite
│   │   ├── pose_landmarker_lite.task
│   │   └── schp-atr-18-int8-static.onnx
│   ├── tests/
│   │   ├── test_api.py          # FastAPI health & upload validation tests
│   │   └── test_cv_pipeline.py  # Decode, garment extraction, mesh warp, mask tests
│   ├── requirements.txt
│   └── pytest-requirements.txt
├── frontend/
│   ├── index.html
│   ├── package.json
│   ├── pnpm-lock.yaml
│   └── src/
│       ├── main.jsx             # React entry point
│       ├── App.jsx              # Single-page try-on UI
│       └── style.css            # Responsive styling
├── scripts/
│   ├── benchmark.py             # CLI timing benchmark on a person + garment pair
│   └── download_pose_model.py   # Helper to download pose_landmarker_lite.task if missing
├── requirements-cpu.txt         # Production CPU dependencies
├── .env.example                 # Optional VITE_API_URL override
├── ARCHITECTURE.md              # System flow diagram and design notes
└── README.md
```

---

## Running Locally

### Prerequisites
- **Python 3.9+** (use native `arm64` Python on Apple Silicon Macs)
- **Node.js 20+** and `pnpm`
- CPU only (no GPU drivers required)

### 1. Start the Backend

From the repository root:

```sh
python3 -m venv backend/.venv
source backend/.venv/bin/activate
pip install -r requirements-cpu.txt
uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000
```

> If `backend/models/pose_landmarker_lite.task` is ever missing, run `python3 scripts/download_pose_model.py`.

### 2. Start the Frontend

In a second terminal:

```sh
cd frontend
pnpm install
pnpm dev
```

Open the Vite URL printed in the terminal (default `http://localhost:5173`). To point the UI at a different backend URL, copy `.env.example` to `frontend/.env` and set `VITE_API_URL`.

---

## API Reference

Interactive Swagger docs are available at `http://127.0.0.1:8000/docs` when the backend is running.

| Method & Path | Fields | Description |
|---|---|---|
| `GET /` | — | Service metadata and endpoint links |
| `GET /api/health` | — | Health check, active pose runtime, `device: "cpu"`, OpenCV version |
| `POST /api/person/analyze` | `person_image` | Returns image quality metrics, 9 pose landmarks, and torso geometry |
| `POST /api/garment/analyze` | `garment_image` | Returns bounding box, normalized contour anchors, and mask pixel count |
| `POST /api/try-on` | `person_image`, `garment_image` | Returns base64 PNG data URL (`result`), stage timings, and diagnostics |
| `POST /api/try-on/debug` | `person_image`, `garment_image` | Same as `/api/try-on` plus writes stage PNGs under `backend/outputs/debug/<request_id>/` and returns `debug_zip_base64` |

---

## Running Tests & Benchmarks

Install test dependencies and run `pytest`:

```sh
backend/.venv/bin/pip install -r backend/pytest-requirements.txt
PYTHONPATH=backend backend/.venv/bin/python -m pytest -q
```

Run a timing benchmark on two local images:

```sh
PYTHONPATH=backend backend/.venv/bin/python scripts/benchmark.py \
  --person /path/to/person.jpg \
  --garment /path/to/shirt.jpg \
  --runs 5
```

---

## Limitations

- **2D geometric warp, not 3D cloth simulation:** The pipeline warps a flat 2D garment image using a `25×17` mesh. It does not synthesize unseen garment backs/sides, physically drape fabric, or generate realistic cloth folds.
- **Input assumptions:** Works best with a clear, front-facing upper-body photo and an isolated product garment on a contrasting background. Busy or patterned product backgrounds can degrade contour extraction.
- **Residual edge/collar artifacts:** Depending on pose, collar geometry, and SCHP parsing accuracy, parts of the original shirt collar, sides, or hem may remain visible if the new top has a smaller silhouette.
- **Diagnostics vs. accuracy:** `fit_score` and overlap values returned by the API are geometric overlap indicators, not perceptual accuracy scores.

---

## Architecture

See [ARCHITECTURE.md](ARCHITECTURE.md) for the data-flow diagram and runtime details.
