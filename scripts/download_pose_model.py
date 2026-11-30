"""Download the LiteRT pose_landmarker_lite.task bundle used for person segmentation."""
from __future__ import annotations

from pathlib import Path
from urllib.request import urlopen

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
)
DEST = Path(__file__).resolve().parents[1] / "backend" / "models" / "pose_landmarker_lite.task"


def main() -> None:
    DEST.parent.mkdir(parents=True, exist_ok=True)
    temporary = DEST.with_suffix(".task.part")
    with urlopen(MODEL_URL, timeout=60) as response, temporary.open("wb") as output:
        while chunk := response.read(1024 * 1024):
            output.write(chunk)
    if temporary.stat().st_size < 1_000_000:
        temporary.unlink(missing_ok=True)
        raise RuntimeError("Downloaded model file is unexpectedly small.")
    temporary.replace(DEST)
    print(f"Saved {DEST} ({DEST.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
