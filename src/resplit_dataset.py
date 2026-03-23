from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path

import yaml

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Resplit a merged dataset into train/val/test with custom ratios."
    )
    parser.add_argument(
        "--source-root",
        default="v1",
        help="Source merged dataset root.",
    )
    parser.add_argument(
        "--output-root",
        default="v2",
        help="Output merged dataset root after resplit.",
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.7,
        help="Proportion for train split.",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.2,
        help="Proportion for val split.",
    )
    parser.add_argument(
        "--test-ratio",
        type=float,
        default=0.1,
        help="Proportion for test split.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility.",
    )
    return parser.parse_args()


def collect_image_label_pairs(dataset_root: Path) -> list[tuple[Path, Path]]:
    """Collect all image-label pairs from all splits."""
    pairs: list[tuple[Path, Path]] = []
    for split in ("train", "val", "test"):
        image_dir = dataset_root / "images" / split
        label_dir = dataset_root / "labels" / split
        if not image_dir.exists():
            continue
        for image_path in sorted(image_dir.iterdir()):
            if image_path.suffix.lower() not in IMAGE_EXTS:
                continue
            label_path = label_dir / f"{image_path.stem}.txt"
            pairs.append((image_path, label_path))
    return pairs


def clear_splits(dataset_root: Path) -> None:
    """Clear all split directories."""
    for split in ("train", "val", "test"):
        image_dir = dataset_root / "images" / split
        label_dir = dataset_root / "labels" / split
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)

        for p in image_dir.glob("*"):
            if p.is_file():
                p.unlink()
        for p in label_dir.glob("*.txt"):
            p.unlink()


def resplit_pairs(
    pairs: list[tuple[Path, Path]],
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> dict[str, list[tuple[Path, Path]]]:
    """Split pairs according to given ratios."""
    ratio_sum = train_ratio + val_ratio + test_ratio
    if abs(ratio_sum - 1.0) > 1e-6:
        raise ValueError(f"Ratios must sum to 1.0, got {ratio_sum}")

    shuffled = pairs[:]
    random.Random(seed).shuffle(shuffled)

    n = len(shuffled)
    train_n = int(n * train_ratio)
    val_n = int(n * val_ratio)
    test_n = n - train_n - val_n

    return {
        "train": shuffled[:train_n],
        "val": shuffled[train_n : train_n + val_n],
        "test": shuffled[train_n + val_n :],
    }


def write_split_list(dataset_root: Path, split: str) -> None:
    """Generate the split list file."""
    txt_path = dataset_root / f"{split}.txt"
    image_dir = dataset_root / "images" / split

    with txt_path.open("w", encoding="utf-8") as f:
        for image_path in sorted(image_dir.iterdir()):
            if image_path.suffix.lower() in IMAGE_EXTS:
                rel = image_path.relative_to(dataset_root).as_posix()
                f.write(f"{dataset_root.as_posix()}/{rel}\n")


def copy_metadata_files(source_root: Path, output_root: Path) -> None:
    """Copy metadata files from source merged dataset to output merged dataset."""
    for name in ("classes.yaml", "dataset.yaml", "manifest.csv"):
        src = source_root / name
        dst = output_root / name
        if src.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)


def update_dataset_yaml_path(output_root: Path) -> None:
    """Update dataset.yaml path field to current output root."""
    dataset_yaml = output_root / "dataset.yaml"
    if not dataset_yaml.exists():
        return

    data = yaml.safe_load(dataset_yaml.read_text(encoding="utf-8")) or {}
    data["path"] = output_root.as_posix()
    dataset_yaml.write_text(
        yaml.safe_dump(data, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )


def main() -> int:
    args = parse_args()
    source_root = Path(args.source_root)
    output_root = Path(args.output_root)

    if not source_root.exists():
        print(f"Source root not found: {source_root}")
        return 1

    print("正在收集图片与标签对...")
    pairs = collect_image_label_pairs(source_root)
    print(f"总计找到 {len(pairs)} 对 image/label")

    print(
        f"正在按 {args.train_ratio:.1%}/{args.val_ratio:.1%}/{args.test_ratio:.1%} 重新分配..."
    )
    split_map = resplit_pairs(pairs, args.train_ratio, args.val_ratio, args.test_ratio, args.seed)

    print(f"正在写入新版本目录: {output_root}")
    clear_splits(output_root)
    copy_metadata_files(source_root, output_root)
    update_dataset_yaml_path(output_root)

    copied = 0
    for split, items in split_map.items():
        image_dir = output_root / "images" / split
        label_dir = output_root / "labels" / split
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)

        for image_path, label_path in items:
            dst_image = image_dir / image_path.name
            dst_label = label_dir / f"{image_path.stem}.txt"
            shutil.copy2(image_path, dst_image)
            if label_path.exists():
                shutil.copy2(label_path, dst_label)
            copied += 1

        write_split_list(output_root, split)
        print(f"{split}: {len(items)} 张")

    print(f"重新分配完成，总计处理 {copied} 对 image/label")
    print(f"V1 保持不变，V2 输出目录: {output_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
