from __future__ import annotations

import argparse
import random
from pathlib import Path

import torch
import yaml
from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="One-click training: train on dataset and run val prediction visualization."
    )
    parser.add_argument(
        "--data",
        default="v2/dataset.yaml",
        help="Path to dataset yaml.",
    )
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
    parser.add_argument("--name", default="swimmer_v2", help="Experiment name.")
    parser.add_argument(
        "--vis-samples",
        type=int,
        default=30,
        help="How many val images to run prediction visualization after training.",
    )
    parser.add_argument(
        "--vis-seed",
        type=int,
        default=42,
        help="Random seed for prediction visualization sampling.",
    )
    parser.add_argument(
        "--pred-conf",
        type=float,
        default=0.25,
        help="Confidence threshold for post-training prediction visualization.",
    )
    parser.add_argument(
        "--pred-project",
        default="runs/predict",
        help="Output directory for prediction visualization images.",
    )
    parser.add_argument(
        "--skip-vis",
        action="store_true",
        help="Skip post-training prediction visualization step.",
    )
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


def resolve_model_path(model_arg: str, repo_root: Path, allow_download: bool) -> str:
    model_path = Path(model_arg)

    if model_path.is_absolute():
        if model_path.exists():
            return str(model_path)
        if not allow_download:
            raise FileNotFoundError(
                f"Model not found: {model_path}. Please provide local yolov8n.pt or use --allow-download."
            )
        return model_arg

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


def resolve_dataset_root(data_yaml: Path) -> Path:
    data = yaml.safe_load(data_yaml.read_text(encoding="utf-8")) or {}
    path_value = data.get("path", "")
    if not path_value:
        return data_yaml.parent.resolve()

    path_candidate = Path(str(path_value))
    if path_candidate.is_absolute():
        return path_candidate

    repo_root = Path(__file__).resolve().parents[1]
    root_from_repo = (repo_root / path_candidate).resolve()
    if root_from_repo.exists():
        return root_from_repo

    return (data_yaml.parent / path_candidate).resolve()


def build_runtime_dataset_yaml(data_yaml: Path) -> Path:
    """Build a runtime dataset yaml with absolute path to avoid ultralytics datasets_dir side effects."""
    data = yaml.safe_load(data_yaml.read_text(encoding="utf-8")) or {}

    root_from_yaml = str(data.get("path", "")).strip()
    if root_from_yaml:
        p = Path(root_from_yaml)
        if p.is_absolute():
            dataset_root = p
        else:
            repo_root = Path(__file__).resolve().parents[1]
            candidate_repo = (repo_root / p).resolve()
            candidate_yaml = (data_yaml.parent / p).resolve()
            if candidate_repo.exists():
                dataset_root = candidate_repo
            elif candidate_yaml.exists():
                dataset_root = candidate_yaml
            else:
                dataset_root = candidate_repo
    else:
        dataset_root = data_yaml.parent.resolve()

    data["path"] = dataset_root.as_posix()
    runtime_yaml = data_yaml.with_name(f"{data_yaml.stem}.runtime.yaml")
    runtime_yaml.write_text(
        yaml.safe_dump(data, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    return runtime_yaml


def sample_split_images(dataset_root: Path, split: str, num_samples: int, seed: int) -> list[Path]:
    image_dir = dataset_root / "images" / split
    if not image_dir.exists():
        return []

    candidates = sorted(
        [p for p in image_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    )
    if not candidates:
        return []

    k = min(num_samples, len(candidates))
    random.seed(seed)
    return random.sample(candidates, k)


def run_prediction_visualization(
    model_path: Path,
    dataset_root: Path,
    vis_samples: int,
    vis_seed: int,
    pred_conf: float,
    pred_project: str,
    pred_name: str,
    device: str,
) -> tuple[int, Path]:
    sampled = sample_split_images(dataset_root, "val", vis_samples, vis_seed)
    if not sampled:
        print("No validation images found for prediction visualization.")
        return 1, Path(pred_project) / pred_name

    print("\n[Post] Running model prediction visualization on val split...")
    print(f"Sampled images: {len(sampled)}")

    model = YOLO(str(model_path))
    results = model.predict(
        source=[str(p) for p in sampled],
        conf=pred_conf,
        device=device,
        save=True,
        project=pred_project,
        name=pred_name,
        exist_ok=True,
        verbose=False,
    )

    for idx, result in enumerate(results, start=1):
        source_name = Path(result.path).name
        box_count = len(result.boxes)  # type: ignore[arg-type]
        print(f"[{idx}/{len(sampled)}] {source_name} -> boxes={box_count}")

    return 0, Path(pred_project) / pred_name


def main() -> int:
    args = parse_args()
    device = resolve_device(args.device)
    repo_root = Path(__file__).resolve().parents[1]

    data_yaml = Path(args.data)
    if not data_yaml.is_absolute():
        data_yaml = (repo_root / data_yaml).resolve()

    if not data_yaml.exists():
        print(f"Dataset yaml not found: {data_yaml}")
        return 1

    runtime_data_yaml = build_runtime_dataset_yaml(data_yaml)
    dataset_root = resolve_dataset_root(runtime_data_yaml)

    try:
        model_path = resolve_model_path(args.model, repo_root, args.allow_download)
    except FileNotFoundError as exc:
        print(exc)
        return 3

    print("[1/2] Training model...")
    print(f"Dataset yaml (runtime): {runtime_data_yaml}")
    print(f"Dataset root: {dataset_root}")
    print(f"Using device: {device}")
    print(f"Using model: {model_path}")
    print(f"Workers: {args.workers} | Cache: {args.cache}")
    model = YOLO(model_path)
    train_result = model.train(
        data=str(runtime_data_yaml),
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

    save_dir = Path(getattr(train_result, "save_dir", Path(args.project) / args.name))
    if not save_dir.is_absolute():
        save_dir = (Path(__file__).resolve().parents[1] / save_dir).resolve()

    best_pt = save_dir / "weights" / "best.pt"
    print("\nTraining finished.")
    print(f"Run dir: {save_dir}")
    print(f"Best weights: {best_pt}")

    if args.skip_vis:
        print("Visualization skipped by --skip-vis")
        return 0

    print("[2/2] Visualizing model predictions on val split...")
    pred_name = f"{args.name}_val_pred"
    vis_code, vis_dir = run_prediction_visualization(
        model_path=best_pt,
        dataset_root=dataset_root,
        vis_samples=args.vis_samples,
        vis_seed=args.vis_seed,
        pred_conf=args.pred_conf,
        pred_project=args.pred_project,
        pred_name=pred_name,
        device=device,
    )

    if not vis_dir.is_absolute():
        vis_dir = (repo_root / vis_dir).resolve()
    print(f"Visualization directory: {vis_dir}")

    if vis_code != 0:
        print("Visualization step failed.")
        return 2

    print("All done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
