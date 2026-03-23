from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path

import yaml

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
SPLITS = ("train", "val", "test")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Merge multiple processed datasets into one swimmer-only dataset."
    )
    parser.add_argument(
        "--sources",
        nargs="+",
        default=[
            "datasets/sources/compressed/processed",
            "datasets/sources/swimmer_img/processed",
        ],
        help="Processed dataset roots to merge.",
    )
    parser.add_argument(
        "--output-root",
        default="v1",
        help="Output merged dataset root.",
    )
    parser.add_argument(
        "--target-class-name",
        default="swimmer",
        help="Only keep this class in final merged dataset.",
    )
    return parser.parse_args()


def load_names(dataset_root: Path) -> list[str]:
    # 优先 classes.yaml
    classes_yaml = dataset_root / "classes.yaml"
    if classes_yaml.exists():
        data = yaml.safe_load(classes_yaml.read_text(encoding="utf-8")) or {}
        names = data.get("names", [])
        if isinstance(names, list):
            return [str(x) for x in names]

    # 回退 dataset.yaml
    dataset_yaml = dataset_root / "dataset.yaml"
    if dataset_yaml.exists():
        data = yaml.safe_load(dataset_yaml.read_text(encoding="utf-8")) or {}
        names = data.get("names", {})
        if isinstance(names, list):
            return [str(x) for x in names]
        if isinstance(names, dict):
            ordered = sorted((int(k), str(v)) for k, v in names.items())
            return [name for _, name in ordered]

    return []


def clear_output(output_root: Path) -> None:
    for split in SPLITS:
        image_dir = output_root / "images" / split
        label_dir = output_root / "labels" / split
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)

        for p in image_dir.glob("*"):
            if p.is_file():
                p.unlink()
        for p in label_dir.glob("*.txt"):
            p.unlink()


def parse_label_file(label_path: Path) -> list[tuple[int, float, float, float, float]]:
    rows: list[tuple[int, float, float, float, float]] = []
    if not label_path.exists():
        return rows

    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        try:
            cls_id = int(float(parts[0]))
            x, y, w, h = map(float, parts[1:])
            rows.append((cls_id, x, y, w, h))
        except ValueError:
            continue
    return rows


def write_split_txt(output_root: Path, split: str) -> None:
    txt_path = output_root / f"{split}.txt"
    image_dir = output_root / "images" / split
    with txt_path.open("w", encoding="utf-8") as f:
        for image_path in sorted(image_dir.iterdir()):
            if image_path.suffix.lower() in IMAGE_EXTS:
                rel = image_path.relative_to(output_root).as_posix()
                f.write(f"{output_root.as_posix()}/{rel}\n")


def write_dataset_yaml(output_root: Path, target_class_name: str) -> None:
    classes_yaml = output_root / "classes.yaml"
    dataset_yaml = output_root / "dataset.yaml"

    classes_yaml.write_text(
        yaml.safe_dump({"names": [target_class_name]}, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )

    dataset_obj = {
        "path": output_root.as_posix(),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {0: target_class_name},
    }
    dataset_yaml.write_text(
        yaml.safe_dump(dataset_obj, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )


def main() -> int:
    args = parse_args()
    output_root = Path(args.output_root)
    target_name = args.target_class_name.strip().lower()

    clear_output(output_root)

    manifest_path = output_root / "manifest.csv"
    manifest_rows: list[dict[str, str]] = []

    stats = {split: 0 for split in SPLITS}

    for source in args.sources:
        source_root = Path(source)
        source_name = source_root.parent.name
        names = load_names(source_root)
        if not names:
            print(f"跳过 {source_root}: 未找到类别映射")
            continue

        name_to_id = {n.strip().lower(): idx for idx, n in enumerate(names)}
        if target_name not in name_to_id:
            print(f"跳过 {source_root}: 不包含类别 {args.target_class_name}")
            continue

        target_id = name_to_id[target_name]

        for split in SPLITS:
            image_dir = source_root / "images" / split
            label_dir = source_root / "labels" / split
            if not image_dir.exists() or not label_dir.exists():
                continue

            for image_path in sorted(image_dir.iterdir()):
                if image_path.suffix.lower() not in IMAGE_EXTS:
                    continue

                label_path = label_dir / f"{image_path.stem}.txt"
                rows = parse_label_file(label_path)
                if not rows:
                    continue

                swimmer_rows = [r for r in rows if r[0] == target_id]
                if not swimmer_rows:
                    continue

                merged_name = f"{source_name}_{image_path.stem}{image_path.suffix.lower()}"
                merged_image_path = output_root / "images" / split / merged_name
                merged_label_path = output_root / "labels" / split / f"{source_name}_{image_path.stem}.txt"

                shutil.copy2(image_path, merged_image_path)
                with merged_label_path.open("w", encoding="utf-8") as f:
                    for _, x, y, w, h in swimmer_rows:
                        f.write(f"0 {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n")

                manifest_rows.append(
                    {
                        "source": source_name,
                        "split": split,
                        "source_image": str(image_path).replace("\\", "/"),
                        "merged_image": str(merged_image_path).replace("\\", "/"),
                        "source_label": str(label_path).replace("\\", "/"),
                        "merged_label": str(merged_label_path).replace("\\", "/"),
                        "kept_boxes": str(len(swimmer_rows)),
                    }
                )
                stats[split] += 1

    for split in SPLITS:
        write_split_txt(output_root, split)

    write_dataset_yaml(output_root, args.target_class_name)

    with manifest_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "source",
                "split",
                "source_image",
                "merged_image",
                "source_label",
                "merged_label",
                "kept_boxes",
            ],
        )
        writer.writeheader()
        writer.writerows(manifest_rows)

    print("合并完成（仅保留 swimmer 类）")
    print(f"输出目录: {output_root}")
    print(f"train: {stats['train']} images")
    print(f"val: {stats['val']} images")
    print(f"test: {stats['test']} images")
    print(f"manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
