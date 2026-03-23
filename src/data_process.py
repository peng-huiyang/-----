import json
import os
import shutil

from PIL import Image
from tqdm import tqdm
import yaml


SOURCE_NAME = "compressed"
SOURCE_ROOT = os.path.join("datasets", "sources", SOURCE_NAME)
RAW_ROOT = os.path.join(SOURCE_ROOT, "raw", "compressed_v0")
RAW_IMAGES_ROOT = os.path.join(RAW_ROOT, "images")
RAW_ANNOTATIONS_ROOT = os.path.join(RAW_ROOT, "annotations")

PROCESSED_ROOT = os.path.join(SOURCE_ROOT, "processed")
PROCESSED_IMAGES_ROOT = os.path.join(PROCESSED_ROOT, "images")
PROCESSED_LABELS_ROOT = os.path.join(PROCESSED_ROOT, "labels")

SPLITS = ("train", "val", "test")
IMAGE_EXTS = (".jpg", ".jpeg", ".png")


def ensure_base_dirs():
    for split in SPLITS:
        os.makedirs(os.path.join(PROCESSED_IMAGES_ROOT, split), exist_ok=True)
        os.makedirs(os.path.join(PROCESSED_LABELS_ROOT, split), exist_ok=True)


def is_image_file(filename):
    return filename.lower().endswith(IMAGE_EXTS)


def sync_images(split):
    src_dir = os.path.join(RAW_IMAGES_ROOT, split)
    dst_dir = os.path.join(PROCESSED_IMAGES_ROOT, split)

    if not os.path.isdir(src_dir):
        print(f"跳过 {split}: 未找到目录 {src_dir}")
        return 0

    copied = 0
    for filename in sorted(os.listdir(src_dir)):
        if not is_image_file(filename):
            continue
        src_path = os.path.join(src_dir, filename)
        dst_path = os.path.join(dst_dir, filename)

        # 文件不存在或大小不一致时才复制，避免重复全量拷贝
        if (not os.path.exists(dst_path)) or (os.path.getsize(src_path) != os.path.getsize(dst_path)):
            shutil.copy2(src_path, dst_path)
            copied += 1

    print(f"{split} 图片同步完成: 新增/更新 {copied} 张")
    return copied


def find_processed_image_path(split, image_id):
    split_dir = os.path.join(PROCESSED_IMAGES_ROOT, split)
    for ext in IMAGE_EXTS:
        candidate = os.path.join(split_dir, f"{image_id}{ext}")
        if os.path.exists(candidate):
            return candidate
    return None


def generate_split_txt(split):
    folder_path = os.path.join(PROCESSED_IMAGES_ROOT, split)
    txt_file_path = os.path.join(PROCESSED_ROOT, f"{split}.txt")

    os.makedirs(os.path.dirname(txt_file_path), exist_ok=True)
    with open(txt_file_path, "w", encoding="utf-8") as txt_file:
        for file_name in sorted(os.listdir(folder_path)):
            if is_image_file(file_name):
                txt_file.write(f"datasets/sources/{SOURCE_NAME}/processed/images/{split}/{file_name}\n")
    print(f"已生成文件: {txt_file_path}")


def json_to_txt(split, annotation_path):
    labels_dir = os.path.join(PROCESSED_LABELS_ROOT, split)
    os.makedirs(labels_dir, exist_ok=True)

    # 每次转换前清理旧标签，避免重复执行时出现框数量翻倍
    for filename in os.listdir(labels_dir):
        if filename.lower().endswith(".txt"):
            os.remove(os.path.join(labels_dir, filename))

    if not os.path.isfile(annotation_path):
        print(f"跳过 {split}: 未找到标注文件 {annotation_path}")
        return

    with open(annotation_path, "r", encoding="utf-8") as file:
        data = json.load(file)

    print("正在处理：" + annotation_path)
    annotations = data.get("annotations", [])
    for annotation in tqdm(annotations):
        category_id = annotation["category_id"]
        image_id = annotation["image_id"]

        if category_id == 0:
            continue

        image_path = find_processed_image_path(split, image_id)
        if image_path is None:
            print(f"警告：未找到图片 {split}/{image_id}，已跳过")
            continue

        with Image.open(image_path) as img:
            width, height = img.size

        bbox = annotation["bbox"]
        yolo_class_id = category_id - 1

        x = (float(bbox[0]) + float(bbox[2]) / 2.0) / float(width)
        y = (float(bbox[1]) + float(bbox[3]) / 2.0) / float(height)
        w = float(bbox[2]) / float(width)
        h = float(bbox[3]) / float(height)

        content = f"{yolo_class_id} {x:.6f} {y:.6f} {w:.6f} {h:.6f}"
        label_path = os.path.join(labels_dir, f"{image_id}.txt")

        if os.path.exists(label_path):
            with open(label_path, "a", encoding="utf-8") as file:
                file.write("\n" + content)
        else:
            with open(label_path, "w", encoding="utf-8") as file:
                file.write(content)


def build_name_map_from_coco(annotation_path):
    """从 COCO categories 读取类别名，并映射为 YOLO 连续编号。"""
    if not os.path.isfile(annotation_path):
        return {}

    with open(annotation_path, "r", encoding="utf-8") as file:
        data = json.load(file)

    categories = data.get("categories", [])
    yolo_name_map = {}
    for category in categories:
        coco_id = int(category.get("id", -1))
        if coco_id <= 0:
            # 0 为 ignored，不进入 YOLO 类别
            continue
        yolo_id = coco_id - 1
        yolo_name_map[yolo_id] = str(category.get("name", f"class_{yolo_id}"))
    return yolo_name_map


def write_class_files(name_map):
    ordered_names = [name_map[idx] for idx in sorted(name_map.keys())]

    classes_yaml = os.path.join(PROCESSED_ROOT, "classes.yaml")
    with open(classes_yaml, "w", encoding="utf-8") as file:
        yaml.safe_dump({"names": ordered_names}, file, allow_unicode=True, sort_keys=False)

    dataset_yaml = os.path.join(PROCESSED_ROOT, "dataset.yaml")
    dataset_obj = {
        "path": "datasets/sources/compressed/processed",
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {idx: name for idx, name in enumerate(ordered_names)},
    }
    with open(dataset_yaml, "w", encoding="utf-8") as file:
        yaml.safe_dump(dataset_obj, file, allow_unicode=True, sort_keys=False)

    print(f"已生成类别映射: {classes_yaml}")
    print(f"已生成训练配置: {dataset_yaml}")


def main():
    ensure_base_dirs()

    print("步骤一：同步 raw 图片到 processed/images")
    for split in SPLITS:
        sync_images(split)

    print("步骤二：生成 processed 下的 split 列表文件")
    for split in SPLITS:
        generate_split_txt(split)

    print("步骤三：将 COCO JSON 标注转换为 YOLO 标签")
    json_to_txt("train", os.path.join(RAW_ANNOTATIONS_ROOT, "instances_train.json"))
    json_to_txt("val", os.path.join(RAW_ANNOTATIONS_ROOT, "instances_val.json"))
    json_to_txt("test", os.path.join(RAW_ANNOTATIONS_ROOT, "instances_test_nogt.json"))

    print("步骤四：导出类别名映射与数据集配置")
    name_map = build_name_map_from_coco(os.path.join(RAW_ANNOTATIONS_ROOT, "instances_train.json"))
    if name_map:
        write_class_files(name_map)
    else:
        print("警告：未读取到 categories，跳过 classes.yaml 和 dataset.yaml 生成")

    print("处理完成")


if __name__ == "__main__":
    main()
