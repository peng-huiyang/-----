from __future__ import annotations

import argparse
from pathlib import Path

import torch
from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Minimal YOLO trainer with auto-resume from last checkpoint."
    )
    parser.add_argument("--model", required=True, help="Initial model path, e.g. yolov8n.pt")
    parser.add_argument("--data", required=True, help="Dataset yaml path")
    parser.add_argument(
        "--output",
        required=True,
        help="Run output directory, e.g. runs/train/swimmer_v2_auto",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="auto, cpu, 0, 0,1 ...; auto prefers CUDA when available",
    )
    parser.add_argument("--batch", type=int, default=8, help="Batch size (lower to reduce VRAM)")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size")
    parser.add_argument(
        "--workers",
        type=int,
        default=0,
        help="Dataloader workers. 0 is safest on Windows low-memory machines.",
    )
    parser.add_argument(
        "--cache",
        action="store_true",
        help="Cache images for training (faster but uses much more RAM).",
    )
    parser.add_argument(
        "--amp",
        action="store_true",
        help="Enable AMP. Keep off when debugging OOM/network AMP checks.",
    )
    return parser.parse_args()


def resolve_device(device_arg: str) -> str:
    if device_arg.lower() != "auto":
        return device_arg
    return "0" if torch.cuda.is_available() else "cpu"


def split_output_dir(output_dir: Path) -> tuple[str, str]:
    output_dir = output_dir.resolve()
    project = str(output_dir.parent)
    name = output_dir.name
    return project, name


def main() -> int:
    args = parse_args()
    device = resolve_device(args.device)

    model_path = Path(args.model).resolve()
    data_path = Path(args.data).resolve()
    output_dir = Path(args.output).resolve()

    if not data_path.exists():
        print(f"Dataset yaml not found: {data_path}")
        return 1

    if not model_path.exists():
        print(f"Initial model not found: {model_path}")
        return 2

    project, name = split_output_dir(output_dir)
    last_pt = output_dir / "weights" / "last.pt"

    print(f"Device: {device}")
    print(f"Data: {data_path}")
    print(f"Output: {output_dir}")
    print(f"Batch: {args.batch} | Imgsz: {args.imgsz} | Workers: {args.workers}")
    print(f"Cache: {args.cache} | AMP: {args.amp}")

    try:
        if last_pt.exists():
            print(f"Found checkpoint, resuming: {last_pt}")
            model = YOLO(str(last_pt))
            model.train(
                resume=True,
                device=device,
                batch=args.batch,
                imgsz=args.imgsz,
                workers=args.workers,
                cache=args.cache,
                amp=args.amp,
            )
        else:
            print(f"No checkpoint found, starting new training from: {model_path}")
            model = YOLO(str(model_path))
            model.train(
                data=str(data_path),
                device=device,
                project=project,
                name=name,
                exist_ok=True,
                batch=args.batch,
                imgsz=args.imgsz,
                workers=args.workers,
                cache=args.cache,
                amp=args.amp,
            )
    except RuntimeError as exc:
        msg = str(exc).lower()
        if "out of memory" in msg or "cuda" in msg and "memory" in msg:
            print("CUDA OOM detected. Try: --batch 4 (or 2), --imgsz 512, --workers 0, and keep AMP off.")
        raise

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
