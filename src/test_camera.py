from __future__ import annotations

import argparse
import time

import cv2
from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run real-time YOLOv8n detection on the local webcam."
    )
    parser.add_argument("--camera", type=int, default=0, help="Camera index.")
    parser.add_argument(
        "--backend",
        choices=["auto", "dshow", "msmf"],
        default="auto",
        help="Capture backend on Windows.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Stop automatically after N frames. 0 means no limit.",
    )
    parser.add_argument(
        "--no-preview",
        action="store_true",
        help="Do not open a preview window. Useful for quick smoke tests.",
    )
    parser.add_argument("--model", default="yolov8n.pt", help="Model weight path.")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold.")
    parser.add_argument("--device", default="cpu", help="Device, e.g. cpu or 0.")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size.")
    return parser.parse_args()


def resolve_backend(name: str) -> int:
    if name == "dshow":
        return cv2.CAP_DSHOW
    if name == "msmf":
        return cv2.CAP_MSMF
    return cv2.CAP_ANY


def main() -> int:
    args = parse_args()
    model = YOLO(args.model)
    backend = resolve_backend(args.backend)
    cap = cv2.VideoCapture(args.camera, backend)

    if not cap.isOpened():
        print(
            f"Failed to open camera {args.camera}. "
            "If another application is using it, close that app and try again."
        )
        return 1

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    print(f"Camera opened: index={args.camera}, size={width}x{height}, fps={fps:.2f}")
    print(
        f"YOLO loaded: model={args.model}, conf={args.conf}, device={args.device}, imgsz={args.imgsz}"
    )

    frame_count = 0
    start_time = time.time()

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                print("Camera opened, but failed to read a frame.")
                return 2

            results = model.predict(
                source=frame,
                conf=args.conf,
                device=args.device,
                imgsz=args.imgsz,
                verbose=False,
            )
            result = results[0]
            rendered_frame = result.plot()
            detection_count = len(result.boxes) # type: ignore

            frame_count += 1
            elapsed = max(time.time() - start_time, 1e-6)
            current_fps = frame_count / elapsed

            label = (
                f"camera={args.camera} frame={frame_count} "
                f"fps={current_fps:.2f} detections={detection_count}"
            )
            cv2.putText(
                rendered_frame,
                label,
                (20, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

            if not args.no_preview:
                cv2.imshow("YOLOv8n Camera Detection", rendered_frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            if args.no_preview:
                print(label)

            if args.max_frames > 0 and frame_count >= args.max_frames:
                break

        print(f"Detection test passed. Frames processed: {frame_count}")
        return 0
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    raise SystemExit(main())