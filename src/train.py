from __future__ import annotations

import argparse
from pathlib import Path

import torch
from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train YOLOv8n on a custom dataset.")
    parser.add_argument("--data", required=True, help="Path to dataset yaml.")
    parser.add_argument("--model", default="yolov8n.pt", help="Base model weight path.")
    parser.add_argument("--epochs", type=int, default=100, help="Training epochs.")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size.")
    parser.add_argument("--batch", type=int, default=16, help="Batch size.")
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
        help="Enable AMP training (may run online checks on first use).",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Device: auto, cpu, 0, 0,1, etc. auto will prefer CUDA if available.",
    )
    parser.add_argument("--project", default="runs/train", help="Output project directory.")
    parser.add_argument("--name", default="exp", help="Experiment name.")
    parser.add_argument(
        "--allow-download",
        action="store_true",
        help="Allow Ultralytics to download model when local file is missing.",
    )
    return parser.parse_args()


def resolve_device(device_arg: str) -> str:
    if device_arg.lower() != "auto":
        return device_arg
    return "0" if torch.cuda.is_available() else "cpu"


def resolve_model_path(model_arg: str, allow_download: bool) -> str:
    model_path = Path(model_arg)

    if model_path.is_absolute():
        if model_path.exists():
            return str(model_path)
        if not allow_download:
            raise FileNotFoundError(
                f"Model not found: {model_path}. Please provide local yolov8n.pt or use --allow-download."
            )
        return model_arg

    repo_root = Path(__file__).resolve().parents[1]
    repo_candidate = (repo_root / model_path).resolve()
    cwd_candidate = (Path.cwd() / model_path).resolve()

    if repo_candidate.exists():
        return str(repo_candidate)
    if cwd_candidate.exists():
        return str(cwd_candidate)

    if not allow_download:
        raise FileNotFoundError(
            f"Local model not found: {model_arg}. Please place yolov8n.pt in project root or pass absolute path."
        )
    return model_arg


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    model_path = resolve_model_path(args.model, args.allow_download)
    print(f"Using device: {device}")
    print(f"Using model: {model_path}")
    model = YOLO(model_path)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        cache=args.cache,
        amp=args.amp,
        device=device,
        project=args.project,
        name=args.name,
    )


if __name__ == "__main__":
    main()
