"""Convert a YOLO dataset (train/valid/test) to character-detection JSON.

Usage:
    python convert_yolo_dataset_json.py \
      --dataset-root /mnt/f/QuanPM/ocr.v1i.yolov8 \
      --output-dir /mnt/f/QuanPM/ocr.v1i.yolov8_annotations

Class IDs are mapped by the names in data.yaml to the global model order:
0-9, A-Z. Non-character classes such as ``license plates`` are ignored.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from PIL import Image


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
GLOBAL_CLASSES = tuple("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ")
GLOBAL_CLASS_TO_ID = {name: index for index, name in enumerate(GLOBAL_CLASSES)}


def read_names_from_yaml(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8")
    match = re.search(r"^names\s*:\s*\[(.*?)\]", text, flags=re.MULTILINE | re.DOTALL)
    if not match:
        raise ValueError(f"Không tìm thấy names: [...] trong {path}")
    return [item.strip().strip("'\"") for item in match.group(1).split(",")]


def find_dirs(root: Path, split: str) -> tuple[Path, Path] | None:
    source_split = "valid" if split == "val" else split
    candidates = [
        (root / source_split / "images", root / source_split / "labels"),
        (root / "images" / source_split, root / "labels" / source_split),
    ]
    return next(
        ((images, labels) for images, labels in candidates if images.is_dir() and labels.is_dir()),
        None,
    )


def convert_split(root: Path, split: str, source_names: list[str]) -> list[dict[str, Any]]:
    directories = find_dirs(root, split)
    if directories is None:
        return []
    image_dir, label_dir = directories
    samples: list[dict[str, Any]] = []

    for image_path in sorted(image_dir.rglob("*")):
        if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        relative_path = image_path.relative_to(image_dir)
        label_path = (label_dir / relative_path).with_suffix(".txt")
        with Image.open(image_path) as image:
            width, height = image.size

        boxes: list[list[float]] = []
        labels: list[int] = []
        if label_path.exists():
            for line_number, raw_line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), 1):
                values = raw_line.split()
                if not values:
                    continue
                if len(values) != 5:
                    raise ValueError(f"{label_path}:{line_number}: cần 5 giá trị YOLO")
                source_id = int(values[0])
                if not 0 <= source_id < len(source_names):
                    raise ValueError(f"{label_path}:{line_number}: class ID không hợp lệ: {source_id}")

                class_name = source_names[source_id].strip().upper()
                if class_name not in GLOBAL_CLASS_TO_ID:
                    continue

                xc, yc, bw, bh = map(float, values[1:])
                if not all(0.0 <= value <= 1.0 for value in (xc, yc, bw, bh)):
                    raise ValueError(f"{label_path}:{line_number}: tọa độ phải nằm trong [0, 1]")

                boxes.append([
                    max(0.0, min(float(width), (xc - bw / 2) * width)),
                    max(0.0, min(float(height), (yc - bh / 2) * height)),
                    max(0.0, min(float(width), (xc + bw / 2) * width)),
                    max(0.0, min(float(height), (yc + bh / 2) * height)),
                ])
                labels.append(GLOBAL_CLASS_TO_ID[class_name])

        samples.append({
            "image": str(image_path.resolve()),
            "boxes": boxes,
            "labels": labels,
            "split": split,
        })
    return samples


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--yaml", default=None, help="Mặc định: dataset-root/data.yaml")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    root = Path(args.dataset_root).resolve()
    yaml_path = Path(args.yaml).resolve() if args.yaml else root / "data.yaml"
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    source_names = read_names_from_yaml(yaml_path)

    print(f"Source classes ({len(source_names)}): {source_names}")
    for split in ("train", "val", "test"):
        samples = convert_split(root, split, source_names)
        if not samples:
            print(f"{split}: không tìm thấy thư mục, bỏ qua")
            continue
        output_path = output_dir / f"{split}.json"
        output_path.write_text(json.dumps(samples, ensure_ascii=False, indent=2), encoding="utf-8")
        box_count = sum(len(sample["boxes"]) for sample in samples)
        print(f"{split}: {len(samples)} ảnh, {box_count} boxes -> {output_path}")


if __name__ == "__main__":
    main()
