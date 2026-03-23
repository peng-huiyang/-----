from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run YOLOv8n inference.")
    parser.add_argument("source", help="Image, video, folder, camera index, or URL.")
    parser.add_argument("--model", default="yolov8n.pt", help="Model weight path.")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold.")
    parser.add_argument("--device", default="cpu", help="Device, e.g. cpu or 0.")
    parser.add_argument("--save", action="store_true", help="Save prediction outputs.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model = YOLO(args.model)
    results = model.predict(
        source=args.source,
        conf=args.conf,
        device=args.device,
        save=args.save,
    )

    for result in results:
        print(f"source={Path(result.path).name}, boxes={len(result.boxes)}") # type: ignore


if __name__ == "__main__":
    main()
