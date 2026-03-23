from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path

import yaml

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert swimmer_img raw dataset to standardized processed layout."
    )
    parser.add_argument(
        "--source-root",
        default="datasets/sources/swimmer_img/raw/swimmer_img_v0",
        help="Raw source root of swimmer_img dataset.",
    )
    parser.add_argument(
        "--processed-root",
        default="datasets/sources/swimmer_img/processed",
        help="Output processed dataset root.",
    )
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def ensure_dirs(processed_root: Path) -> None:
    for split in ("train", "val", "test"):
        (processed_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (processed_root / "labels" / split).mkdir(parents=True, exist_ok=True)


def clear_old_outputs(processed_root: Path) -> None:
    for split in ("train", "val", "test"):
        image_dir = processed_root / "images" / split
        label_dir = processed_root / "labels" / split
        for path in image_dir.glob("*"):
            if path.is_file():
                path.unlink()
        for path in label_dir.glob("*.txt"):
            path.unlink()


def read_class_names(source_root: Path) -> list[str]:
    classes_file = source_root / "my_labelImg" / "classes.txt"
    if classes_file.exists():
        names = [line.strip() for line in classes_file.read_text(encoding="utf-8").splitlines() if line.strip()]
        if names:
            return names
    return ["swimmer", "water"]


def collect_pairs(source_root: Path) -> list[tuple[Path, Path]]:
    # 优先使用 my_labelImg，通常这里是标注校正后的配对数据
    my_label_img = source_root / "my_labelImg"
    pairs: list[tuple[Path, Path]] = []

    if my_label_img.exists():
        for image_path in sorted(my_label_img.iterdir()):
            if image_path.suffix.lower() not in IMAGE_EXTS:
                continue
            label_path = my_label_img / f"{image_path.stem}.txt"
            if label_path.exists():
                pairs.append((image_path, label_path))

    # 如果 my_labelImg 不可用，则尝试 images + labels 目录
    if not pairs:
        images_root = source_root / "images"
        labels_root = source_root / "labels"
        for split in ("train", "val", "test"):
            split_images = images_root / split
            if not split_images.exists():
                continue
            for image_path in sorted(split_images.iterdir()):
                if image_path.suffix.lower() not in IMAGE_EXTS:
                    continue
                label_path = labels_root / f"{image_path.stem}.txt"
                if label_path.exists():
                    pairs.append((image_path, label_path))

    return pairs


def split_pairs(
    pairs: list[tuple[Path, Path]], train_ratio: float, val_ratio: float, seed: int
) -> dict[str, list[tuple[Path, Path]]]:
    if not pairs:
        return {"train": [], "val": [], "test": []}

    shuffled = pairs[:]
    random.Random(seed).shuffle(shuffled)

    n = len(shuffled)
    train_n = int(n * train_ratio)
    val_n = int(n * val_ratio)
    test_n = n - train_n - val_n

    return {
        "train": shuffled[:train_n],
        "val": shuffled[train_n : train_n + val_n],
        "test": shuffled[train_n + val_n : train_n + val_n + test_n],
    }


def write_split_list(processed_root: Path, split: str) -> None:
    split_image_dir = processed_root / "images" / split
    split_txt = processed_root / f"{split}.txt"

    with split_txt.open("w", encoding="utf-8") as f:
        for image_path in sorted(split_image_dir.iterdir()):
            if image_path.suffix.lower() in IMAGE_EXTS:
                f.write(f"datasets/sources/swimmer_img/processed/images/{split}/{image_path.name}\n")


def write_dataset_configs(processed_root: Path, class_names: list[str]) -> None:
    classes_yaml = processed_root / "classes.yaml"
    dataset_yaml = processed_root / "dataset.yaml"

    classes_yaml.write_text(
        yaml.safe_dump({"names": class_names}, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )

    dataset_obj = {
        "path": "datasets/sources/swimmer_img/processed",
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {idx: name for idx, name in enumerate(class_names)},
    }
    dataset_yaml.write_text(
        yaml.safe_dump(dataset_obj, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )


def main() -> int:
    args = parse_args()
    source_root = Path(args.source_root)
    processed_root = Path(args.processed_root)

    ratio_sum = args.train_ratio + args.val_ratio + args.test_ratio
    if abs(ratio_sum - 1.0) > 1e-6:
        print(f"train/val/test 比例之和必须为 1，当前为 {ratio_sum}")
        return 1

    if not source_root.exists():
        print(f"源目录不存在: {source_root}")
        return 2

    ensure_dirs(processed_root)
    clear_old_outputs(processed_root)

    class_names = read_class_names(source_root)
    pairs = collect_pairs(source_root)
    split_map = split_pairs(pairs, args.train_ratio, args.val_ratio, args.seed)

    copied = 0
    for split, items in split_map.items():
        for image_path, label_path in items:
            dst_image = processed_root / "images" / split / image_path.name
            dst_label = processed_root / "labels" / split / f"{image_path.stem}.txt"
            shutil.copy2(image_path, dst_image)
            shutil.copy2(label_path, dst_label)
            copied += 1

        write_split_list(processed_root, split)
        print(f"{split}: {len(items)} 对 image/label")

    write_dataset_configs(processed_root, class_names)

    print(f"转换完成，总计复制 {copied} 对 image/label")
    print(f"输出目录: {processed_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
