from __future__ import annotations

import argparse
import random
from pathlib import Path

import cv2
import yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Visual check for YOLO labels by drawing boxes on images."
    )
    parser.add_argument(
        "--dataset-root",
        default="datasets/sources/compressed/processed",
        help="Processed dataset root containing images/ and labels/.",
    )
    parser.add_argument(
        "--split",
        choices=["train", "val", "test"],
        default="train",
        help="Which split to visualize.",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=20,
        help="How many images to sample for visualization.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Show images in a window while saving outputs.",
    )
    return parser.parse_args()


def load_yolo_labels(label_path: Path) -> list[tuple[int, float, float, float, float]]:
    if not label_path.exists():
        return []

    labels: list[tuple[int, float, float, float, float]] = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        cls_id = int(float(parts[0]))
        x_c, y_c, w, h = map(float, parts[1:])
        labels.append((cls_id, x_c, y_c, w, h))
    return labels


def load_class_names(dataset_root: Path) -> dict[int, str]:
    classes_yaml = dataset_root / "classes.yaml"
    if classes_yaml.exists():
        data = yaml.safe_load(classes_yaml.read_text(encoding="utf-8")) or {}
        names = data.get("names", [])
        if isinstance(names, list):
            return {idx: str(name) for idx, name in enumerate(names)}

    dataset_yaml = dataset_root / "dataset.yaml"
    if dataset_yaml.exists():
        data = yaml.safe_load(dataset_yaml.read_text(encoding="utf-8")) or {}
        names = data.get("names", {})
        if isinstance(names, dict):
            mapped: dict[int, str] = {}
            for k, v in names.items():
                try:
                    mapped[int(k)] = str(v)
                except (TypeError, ValueError):
                    continue
            return mapped
        if isinstance(names, list):
            return {idx: str(name) for idx, name in enumerate(names)}

    return {}


def yolo_to_xyxy(
    x_center: float, y_center: float, width: float, height: float, image_w: int, image_h: int
) -> tuple[int, int, int, int]:
    x_c = x_center * image_w
    y_c = y_center * image_h
    box_w = width * image_w
    box_h = height * image_h

    x1 = int(max(0, round(x_c - box_w / 2)))
    y1 = int(max(0, round(y_c - box_h / 2)))
    x2 = int(min(image_w - 1, round(x_c + box_w / 2)))
    y2 = int(min(image_h - 1, round(y_c + box_h / 2)))
    return x1, y1, x2, y2


def draw_labels(
    image,
    labels: list[tuple[int, float, float, float, float]],
    class_names: dict[int, str],
):
    h, w = image.shape[:2]
    for cls_id, x_c, y_c, bw, bh in labels:
        x1, y1, x2, y2 = yolo_to_xyxy(x_c, y_c, bw, bh, w, h)
        cls_name = class_names.get(cls_id, f"class_{cls_id}")
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            image,
            f"{cls_id}:{cls_name}",
            (x1, max(18, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )
    return image


def main() -> int:
    args = parse_args()
    dataset_root = Path(args.dataset_root)
    images_dir = dataset_root / "images" / args.split
    labels_dir = dataset_root / "labels" / args.split
    out_dir = dataset_root / "vis_check" / args.split
    out_dir.mkdir(parents=True, exist_ok=True)
    class_names = load_class_names(dataset_root)

    if not images_dir.exists():
        print(f"Images directory not found: {images_dir}")
        return 1

    image_paths = sorted(
        [p for p in images_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    )
    if not image_paths:
        print(f"No images found under: {images_dir}")
        return 2

    random.seed(args.seed)
    sample_count = min(args.num_samples, len(image_paths))
    sampled = random.sample(image_paths, sample_count)

    print(f"Split: {args.split}")
    print(f"Total images: {len(image_paths)}")
    print(f"Sampled images: {sample_count}")
    print(f"Output directory: {out_dir}")
    print(f"Loaded class names: {len(class_names)}")

    for i, image_path in enumerate(sampled, start=1):
        image = cv2.imread(str(image_path))
        if image is None:
            print(f"[{i}/{sample_count}] Failed to read image: {image_path.name}")
            continue

        label_path = labels_dir / f"{image_path.stem}.txt"
        labels = load_yolo_labels(label_path)
        vis = draw_labels(image, labels, class_names)

        save_path = out_dir / image_path.name
        cv2.imwrite(str(save_path), vis)
        print(
            f"[{i}/{sample_count}] Saved: {save_path.name} | "
            f"boxes={len(labels)} | label_exists={label_path.exists()}"
        )

        if args.show:
            cv2.imshow("Label Visualization", vis)
            key = cv2.waitKey(0) & 0xFF
            if key == ord("q"):
                break

    if args.show:
        cv2.destroyAllWindows()

    print("Visualization check finished.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
