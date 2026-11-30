"""CPU-only pose and person-mask inference using the bundled TFLite models."""
from __future__ import annotations

import math
import threading
import zipfile
from pathlib import Path

import cv2
import numpy as np
from ai_edge_litert.interpreter import Interpreter


class LiteRTPose:
    """Persistent two-interpreter CPU runtime for a single still image at a time."""

    def __init__(self, model_path: Path, num_threads: int = 2):
        self._lock = threading.Lock()
        with zipfile.ZipFile(model_path) as bundle:
            self._detector_model = bundle.read("pose_detector.tflite")
            self._landmark_model = bundle.read("pose_landmarks_detector.tflite")
        self._detector = Interpreter(model_content=self._detector_model,
                                     num_threads=num_threads)
        self._landmarker = Interpreter(model_content=self._landmark_model,
                                       num_threads=num_threads)
        for interpreter in (self._detector, self._landmarker):
            interpreter.allocate_tensors()
        self._detector_input = self._detector.get_input_details()[0]
        self._detector_outputs = self._detector.get_output_details()
        self._landmark_input = self._landmarker.get_input_details()[0]
        self._landmark_outputs = self._landmarker.get_output_details()
        self._anchors = self._make_anchors()

    @staticmethod
    def _make_anchors() -> np.ndarray:
        # Matches pose_detection_cpu.pbtxt: 224px input, strides 8,16,32,32,32.
        anchors = []
        strides = (8, 16, 32, 32, 32)
        layer = 0
        while layer < len(strides):
            end = layer + 1
            while end < len(strides) and strides[end] == strides[layer]:
                end += 1
            dim = math.ceil(224 / strides[layer])
            for y in range(dim):
                for x in range(dim):
                    # Two anchors per cell (the interpolated-scale anchor has
                    # the same center); fixed_anchor_size is true in this graph.
                    anchors.extend(((x + .5) / dim, (y + .5) / dim)
                                   for _ in range(2 * (end - layer)))
            layer = end
        result = np.asarray(anchors, np.float32)
        if result.shape != (2254, 2):
            raise RuntimeError(f"Unexpected pose detector anchor count: {len(result)}")
        return result

    @staticmethod
    def _invoke(interpreter, input_detail, outputs, tensor):
        interpreter.set_tensor(input_detail["index"], tensor.astype(input_detail["dtype"], copy=False))
        interpreter.invoke()
        return [interpreter.get_tensor(detail["index"]) for detail in outputs]

    @staticmethod
    def _sigmoid(values):
        values = np.asarray(values, np.float64)
        return (1.0 / (1.0 + np.exp(-np.clip(values, -100.0, 100.0)))).astype(np.float32)

    def infer(self, image: np.ndarray, min_detection_confidence: float = .45,
              min_presence_confidence: float = .35):
        """Return pixel landmarks and a float32 person mask projected to image size."""
        h, w = image.shape[:2]
        with self._lock:
            # MediaPipe ImageToTensor FIT transform with [-1, 1] range and zero border.
            scale = min(224.0 / w, 224.0 / h)
            rw, rh = max(1, round(w * scale)), max(1, round(h * scale))
            ox, oy = (224 - rw) // 2, (224 - rh) // 2
            resized = cv2.resize(image, (rw, rh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
            detector_image = np.zeros((224, 224, 3), np.uint8)
            detector_image[oy:oy + rh, ox:ox + rw] = resized
            detector_tensor = (cv2.cvtColor(detector_image, cv2.COLOR_BGR2RGB).astype(np.float32) / 127.5 - 1.0)[None]
            raw_boxes, raw_scores = self._invoke(self._detector, self._detector_input,
                                                  self._detector_outputs, detector_tensor)
            boxes = raw_boxes[0]
            scores = self._sigmoid(raw_scores[0, :, 0])
            valid = np.flatnonzero(scores >= min_detection_confidence)
            if not len(valid):
                raise ValueError("No clear person pose was found. Use a front-facing, full upper-body photo.")
            # The VTO accepts one person; the strongest SSD detection is used.
            i = int(valid[np.argmax(scores[valid])])
            b, anchor = boxes[i], self._anchors[i]
            keypoints = np.empty((4, 2), np.float32)
            for k in range(4):
                keypoints[k, 0] = (b[4 + 2 * k] / 224.0 + anchor[0]) * 224.0
                keypoints[k, 1] = (b[5 + 2 * k] / 224.0 + anchor[1]) * 224.0
            # Undo detector letterboxing for all four pose alignment keypoints.
            keypoints[:, 0] = (keypoints[:, 0] - ox) / rw * w
            keypoints[:, 1] = (keypoints[:, 1] - oy) / rh * h

            # Initial MediaPipe ROI: bounding rect around all four alignment
            # points, rotation from points 0 and 1, then 1.25 square expansion.
            center = (keypoints.min(axis=0) + keypoints.max(axis=0)) * .5
            extent = np.ptp(keypoints, axis=0)
            side = max(32.0, float(max(extent)) * 1.25)
            vec = keypoints[1] - keypoints[0]
            rotation = math.pi / 2 - math.atan2(-float(vec[1]), float(vec[0]))
            matrix = cv2.getRotationMatrix2D((float(center[0]), float(center[1])),
                                             math.degrees(rotation), 256.0 / side)
            matrix[0, 2] = 128.0 - matrix[0, 0] * center[0] - matrix[0, 1] * center[1]
            matrix[1, 2] = 128.0 - matrix[1, 0] * center[0] - matrix[1, 1] * center[1]
            roi = cv2.warpAffine(image, matrix, (256, 256), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT)
            landmark_tensor = (cv2.cvtColor(roi, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0)[None]
            landmarks_raw, presence_raw, segmentation_raw, _heatmap, _world = self._invoke(
                self._landmarker, self._landmark_input, self._landmark_outputs, landmark_tensor)
            presence = float(self._sigmoid(presence_raw.reshape(-1)[0]))
            if presence < min_presence_confidence:
                raise ValueError("No clear person pose was found. Use a front-facing, full upper-body photo.")
            decoded = landmarks_raw.reshape(39, 5)
            local_xy = decoded[:33, :2]
            inverse = cv2.invertAffineTransform(matrix)
            projected = cv2.transform(local_xy[None].astype(np.float32), inverse)[0]
            visibility = self._sigmoid(decoded[:33, 3])
            # TFLite's third pose tensor is the segmentation logit image;
            # sigmoid and inverse ROI transform restore it to the input image.
            roi_mask = self._sigmoid(segmentation_raw[0, :, :, 0])
            mask = cv2.warpAffine(roi_mask, inverse, (w, h), flags=cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_CONSTANT)
        return projected, visibility, mask, presence, float(scores[i])

    def segment(self, image: np.ndarray) -> np.ndarray:
        """Keep the existing LiteRT person-mask path separate from pose selection.

        The bundled segmentation head consumes a detector-derived ROI, so its detector
        and landmark interpreter still run here. Cortexia discards those landmarks and
        uses only the mask; MoveNet supplies all body geometry points.
        """
        return self.infer(image)[2]


_runtime = None
_runtime_lock = threading.Lock()


def get_runtime() -> LiteRTPose:
    global _runtime
    if _runtime is None:
        with _runtime_lock:
            if _runtime is None:
                model = Path(__file__).resolve().parents[1] / "models" / "pose_landmarker_lite.task"
                if not model.is_file():
                    raise FileNotFoundError(f"Pose model bundle is missing: {model}")
                _runtime = LiteRTPose(model)
    return _runtime
