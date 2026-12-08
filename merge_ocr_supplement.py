"""Convert and merge the supplementary OCR YOLO dataset.

The supplementary dataset uses ``data.yaml`` class names, while the model uses
the global 36-class order ``0-9,A-Z``.  Classes are therefore mapped by name,
not by the source numeric ID.  The ``license plates`` class is ignored because
this model detects characters only.

Outputs (inside ``--output-dir``):

    ocr_bosung_train.json / val.json / test.json  # converted supplement
    train_merged.json / val_merged.json / test_merged.json

All ``image`` fields in the output JSON files are absolute paths.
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


def load_yaml_names(yaml_path: Path) -> list[str]:
    """Read the names list without requiring PyYAML."""
    text = yaml_path.read_text(encoding="utf-8")
    match = re.search(r"^names\s*:\s*\[(.*?)\]", text, flags=re.MULTILINE | re.DOTALL)
    if not match:
        raise ValueError(f"Could not find inline 'names: [...]' in {yaml_path}")
    return [item.strip().strip("'\"") for item in match.group(1).split(",")]


def find_split_dirs(root: Path, split: str) -> tuple[Path, Path]:
    source_split = "valid" if split == "val" else split
    candidates = [
        (root / source_split / "images", root / source_split / "labels"),
        (root / "images" / source_split, root / "labels" / source_split),
    ]
    for image_dir, label_dir in candidates:
        if image_dir.is_dir() and label_dir.is_dir():
            return image_dir, label_dir
    tried = "; ".join(f"{image} + {label}" for image, label in candidates)
    raise FileNotFoundError(f"Cannot find {split} directories. Tried: {tried}")


def read_yolo_label(
    label_path: Path,
    width: int,
    height: int,
    source_names: list[str],
) -> tuple[list[list[float]], list[int], int]:
    boxes: list[list[float]] = []
    labels: list[int] = []
    skipped_license_boxes = 0
    if not label_path.exists():
        return boxes, labels, skipped_license_boxes

    for line_number, raw_line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), 1):
        values = raw_line.split()
        if not values:
            continue
        if len(values) != 5:
            raise ValueError(f"{label_path}:{line_number}: expected 5 values, got {len(values)}")

        source_id = int(values[0])
        if not 0 <= source_id < len(source_names):
            raise ValueError(
                f"{label_path}:{line_number}: class {source_id} outside source range"
            )

        class_name = source_names[source_id].strip().upper()
        if class_name == "LICENSE PLATES":
            skipped_license_boxes += 1
            continue
        if class_name not in GLOBAL_CLASS_TO_ID:
            raise ValueError(
                f"{label_path}:{line_number}: unsupported class name {class_name!r}"
            )

        xc, yc, bw, bh = map(float, values[1:])
        if not all(0.0 <= value <= 1.0 for value in (xc, yc, bw, bh)):
            raise ValueError(f"{label_path}:{line_number}: YOLO values must be in [0, 1]")

        x1 = max(0.0, min(float(width), (xc - bw / 2.0) * width))
        y1 = max(0.0, min(float(height), (yc - bh / 2.0) * height))
        x2 = max(0.0, min(float(width), (xc + bw / 2.0) * width))
        y2 = max(0.0, min(float(height), (yc + bh / 2.0) * height))
        boxes.append([x1, y1, x2, y2])
        labels.append(GLOBAL_CLASS_TO_ID[class_name])

    return boxes, labels, skipped_license_boxes


def convert_split(root: Path, split: str, source_names: list[str]) -> tuple[list[dict[str, Any]], int]:
    image_dir, label_dir = find_split_dirs(root, split)
    samples: list[dict[str, Any]] = []
    skipped_license_boxes = 0

    for image_path in sorted(image_dir.rglob("*")):
        if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        relative_path = image_path.relative_to(image_dir)
        label_path = (label_dir / relative_path).with_suffix(".txt")
        with Image.open(image_path) as image:
            width, height = image.size
        boxes, labels, skipped = read_yolo_label(label_path, width, height, source_names)
        skipped_license_boxes += skipped
        samples.append({
            "image": str(image_path.resolve()),
            "boxes": boxes,
            "labels": labels,
            "source": "ocr_bosung",
            "split": split,
        })
    return samples, skipped_license_boxes


def load_json_samples(path: Path, existing_root: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        data = data.get("samples", data.get("annotations", data))
    if not isinstance(data, list):
        raise ValueError(f"Expected a list of samples in {path}")

    result = []
    for sample in data:
        sample = dict(sample)
        image_value = Path(str(sample["image"]))
        if not image_value.is_absolute():
            candidates = [existing_root / image_value, path.parent / image_value]
            image_value = next((candidate for candidate in candidates if candidate.exists()), candidates[0])
        sample["image"] = str(image_value.resolve())
        result.append(sample)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--supplement-root", default="/mnt/f/QuanPM/dataocrbosung")
    parser.add_argument("--yaml", default="/mnt/f/QuanPM/dataocrbosung/data.yaml")
    parser.add_argument("--existing-dir", default="/mnt/f/QuanPM/databienso/y11_annotations")
    parser.add_argument("--existing-root", default="/mnt/f/QuanPM/databienso/y11")
    parser.add_argument("--output-dir", default="/mnt/f/QuanPM/dataocrbosung/merged_annotations")
    args = parser.parse_args()

    supplement_root = Path(args.supplement_root).resolve()
    yaml_path = Path(args.yaml).resolve()
    existing_dir = Path(args.existing_dir).resolve()
    existing_root = Path(args.existing_root).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    source_names = load_yaml_names(yaml_path)
    if len(source_names) != 33 or source_names[-1].lower() != "license plates":
        print(f"Warning: read {len(source_names)} source names: {source_names}")

    for split in ("train", "val", "test"):
        supplement, skipped = convert_split(supplement_root, split, source_names)
        supplement_path = output_dir / f"ocr_bosung_{split}.json"
        supplement_path.write_text(json.dumps(supplement, ensure_ascii=False, indent=2), encoding="utf-8")

        existing_path = existing_dir / f"{split}.json"
        existing = load_json_samples(existing_path, existing_root) if existing_path.exists() else []
        merged = existing + supplement
        merged_path = output_dir / f"{split}_merged.json"
        merged_path.write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")

        print(
            f"{split}: existing={len(existing)}, supplement={len(supplement)}, "
            f"merged={len(merged)}, skipped_license_boxes={skipped}"
        )
        print(f"  supplement: {supplement_path}")
        print(f"  merged:     {merged_path}")


if __name__ == "__main__":
    main()
