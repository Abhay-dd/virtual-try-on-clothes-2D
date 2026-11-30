"""Persistent CPU-only MoveNet Lightning adapter for Cortexia pose landmarks."""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import threading

import cv2
import numpy as np
from ai_edge_litert.interpreter import Interpreter


@dataclass(frozen=True)
class PosePoint:
    name: str
    normalized: tuple[float, float]
    pixel: tuple[int, int]
    confidence: float


@dataclass(frozen=True)
class PoseResult:
    """Named COCO body points required by Cortexia's existing geometry stage."""

    landmarks: dict[str, PosePoint]


class PoseEstimator:
    """MoveNet SinglePose Lightning running with LiteRT CPU/XNNPACK only."""

    KEYPOINT_NAMES = (
        "nose", "left_eye", "right_eye", "left_ear", "right_ear",
        "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
        "left_wrist", "right_wrist", "left_hip", "right_hip", "left_knee",
        "right_knee", "left_ankle", "right_ankle",
    )
    REQUIRED = (
        "nose", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
        "left_wrist", "right_wrist", "left_hip", "right_hip",
    )

    def __init__(self, model_path: Path | None = None, num_threads: int = 4):
        self.model_path = model_path or (
            Path(__file__).resolve().parents[1] / "models" / "movenet_lightning_f16.tflite"
        )
        self.num_threads = max(1, min(int(num_threads), os.cpu_count() or 1))
        self._lock = threading.Lock()
        self._interpreter: Interpreter | None = None
        self._input: dict | None = None
        self._output: dict | None = None

    def initialize(self) -> None:
        """Load once during application startup; no delegates are attached."""
        if self._interpreter is not None:
            return
        with self._lock:
            if self._interpreter is not None:
                return
            if not self.model_path.is_file():
                raise FileNotFoundError(f"MoveNet model is missing: {self.model_path}")
            interpreter = Interpreter(model_path=str(self.model_path), num_threads=self.num_threads)
            interpreter.allocate_tensors()
            input_detail = interpreter.get_input_details()[0]
            output_detail = interpreter.get_output_details()[0]
            if input_detail["shape"].tolist() != [1, 192, 192, 3]:
                raise RuntimeError(f"Unexpected MoveNet input tensor: {input_detail['shape']}")
            if input_detail["dtype"] is not np.uint8:
                raise RuntimeError(f"Unexpected MoveNet input dtype: {input_detail['dtype']}")
            if output_detail["shape"].tolist() != [1, 1, 17, 3]:
                raise RuntimeError(f"Unexpected MoveNet output tensor: {output_detail['shape']}")
            self._interpreter, self._input, self._output = interpreter, input_detail, output_detail

    def estimate(self, image: np.ndarray) -> PoseResult:
        """Return normalized and pixel landmarks in the original BGR image coordinates."""
        self.initialize()
        height, width = image.shape[:2]
        size = 192
        scale = min(size / height, size / width)
        resized_w, resized_h = max(1, round(width * scale)), max(1, round(height * scale))
        resized = cv2.resize(image, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR)
        pad_left, pad_top = (size - resized_w) // 2, (size - resized_h) // 2
        canvas = np.zeros((size, size, 3), dtype=np.uint8)
        canvas[pad_top:pad_top + resized_h, pad_left:pad_left + resized_w] = resized
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)[None]

        with self._lock:
            assert self._interpreter is not None and self._input is not None and self._output is not None
            self._interpreter.set_tensor(self._input["index"], rgb)
            self._interpreter.invoke()
            raw = self._interpreter.get_tensor(self._output["index"])[0, 0]

        landmarks: dict[str, PosePoint] = {}
        for index, name in enumerate(self.KEYPOINT_NAMES):
            y_norm, x_norm, confidence = map(float, raw[index])
            x = float(np.clip((x_norm * size - pad_left) / scale, 0, width - 1))
            y = float(np.clip((y_norm * size - pad_top) / scale, 0, height - 1))
            landmarks[name] = PosePoint(
                name=name,
                normalized=(x / width, y / height),
                pixel=(int(round(x)), int(round(y))),
                confidence=confidence,
            )
        return PoseResult({name: landmarks[name] for name in self.REQUIRED})

    def get_landmarks(self, result: PoseResult) -> dict[str, PosePoint]:
        """Expose named Cortexia points without model-specific indices."""
        return result.landmarks


_pose_estimator: PoseEstimator | None = None
_pose_estimator_lock = threading.Lock()


def get_pose_estimator() -> PoseEstimator:
    global _pose_estimator
    if _pose_estimator is None:
        with _pose_estimator_lock:
            if _pose_estimator is None:
                _pose_estimator = PoseEstimator()
    return _pose_estimator
