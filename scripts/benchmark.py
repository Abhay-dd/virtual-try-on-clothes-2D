"""Run repeatable smoke benchmarks on a person + garment image pair."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.cv_pipeline import decode_image, try_on


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark the 2D virtual try-on pipeline.")
    parser.add_argument("--person", required=True, help="Path to the person image.")
    parser.add_argument("--garment", required=True, help="Path to the garment product image.")
    parser.add_argument("--runs", type=int, default=3, help="Number of timed runs.")
    args = parser.parse_args()

    person = decode_image(Path(args.person).read_bytes())
    garment = decode_image(Path(args.garment).read_bytes())

    rows = []
    for _ in range(args.runs):
        _, report = try_on(person, garment)
        rows.append(report["timings"])

    report = {
        "resolution": {
            "person": [person.shape[1], person.shape[0]],
            "garment": [garment.shape[1], garment.shape[0]],
        },
        "runs": rows,
        "mean_ms": {
            key: round(sum(row[key] for row in rows) / len(rows), 2)
            for key in rows[0]
        },
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
