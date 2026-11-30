"""ATR human parsing inference through ONNX Runtime's CPU provider only."""
from __future__ import annotations

import threading
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort


MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "schp-atr-18-int8-static.onnx"
LABELS = {
    0: "Background", 1: "Hat", 2: "Hair", 3: "Sunglasses",
    4: "Upper-clothes", 5: "Skirt", 6: "Pants", 7: "Dress", 8: "Belt",
    9: "Left-shoe", 10: "Right-shoe", 11: "Face", 12: "Left-leg",
    13: "Right-leg", 14: "Left-arm", 15: "Right-arm", 16: "Bag", 17: "Scarf",
}


class HumanParser:
    """Single-image ATR parser with persistent, explicitly CPU-only inference."""

    def __init__(self, model_path: Path = MODEL_PATH, num_threads: int = 2):
        if not model_path.is_file():
            raise FileNotFoundError(f"Human-parsing model is missing: {model_path}")
        options = ort.SessionOptions()
        options.intra_op_num_threads = num_threads
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(model_path), options, providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        self.lock = threading.Lock()

    def infer(self, image: np.ndarray) -> tuple[np.ndarray, float]:
        """Return original-size uint8 class IDs and elapsed inference/preprocess ms."""
        started = time.perf_counter()
        h, w = image.shape[:2]
        rgb = cv2.cvtColor(cv2.resize(image, (512, 512), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
        tensor = rgb.astype(np.float32) / 255.0
        # Match the published SCHP ATR processor configuration.
        tensor = (tensor - np.array([0.406, 0.456, 0.485], np.float32)) / np.array([0.225, 0.224, 0.229], np.float32)
        tensor = np.transpose(tensor, (2, 0, 1))[None]
        with self.lock:
            logits = self.session.run([self.output_name], {self.input_name: tensor})[0][0]
        resized = np.stack([cv2.resize(logits[c], (w, h), interpolation=cv2.INTER_LINEAR)
                            for c in range(logits.shape[0])], axis=-1)
        class_map = np.argmax(resized, axis=-1).astype(np.uint8)
        return class_map, (time.perf_counter() - started) * 1000.0


_parser: HumanParser | None = None
_parser_lock = threading.Lock()


def get_human_parser() -> HumanParser:
    global _parser
    if _parser is None:
        with _parser_lock:
            if _parser is None:
                _parser = HumanParser()
    return _parser
