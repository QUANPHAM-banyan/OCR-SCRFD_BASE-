"""Convert a YOLO character-detection dataset to this project's JSON format.

YOLO label rows are:
    class_id x_center_norm y_center_norm width_norm height_norm

The generated JSON rows are:
    {"image": "images/train/example.jpg",
     "boxes": [[x1, y1, x2, y2]],
     "labels": [class_id]}

Class IDs follow the supplied YAML exactly: 0-9, then A-Z.
"""

import argparse
import json
from pathlib import Path
from typing import Iterable, List

from PIL import Image


DEFAULT_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
NUM_CLASSES = 36


def find_images(image_dir: Path, extensions: Iterable[str]) -> List[Path]:
    allowed = {extension.lower() for extension in extensions}
    return sorted(
        path for path in image_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in allowed
    )


def convert_split(
    dataset_root: Path,
    split: str,
    extensions: Iterable[str],
    include_empty: bool = True,
) -> List[dict]:
    image_dir = dataset_root / "images" / split
    label_dir = dataset_root / "labels" / split
    if not image_dir.is_dir():
        raise FileNotFoundError(f"Image directory does not exist: {image_dir}")
    if not label_dir.is_dir():
        raise FileNotFoundError(f"Label directory does not exist: {label_dir}")

    samples = []
    for image_path in find_images(image_dir, extensions):
        relative_image_path = image_path.relative_to(image_dir)
        label_path = (label_dir / relative_image_path).with_suffix(".txt")
        if not label_path.exists():
            if include_empty:
                rows = []
            else:
                continue
        else:
            rows = label_path.read_text(encoding="utf-8").splitlines()

        with Image.open(image_path) as image:
            image_width, image_height = image.size

        boxes = []
        labels = []
        for line_number, line in enumerate(rows, start=1):
            line = line.strip()
            if not line:
                continue
            values = line.split()
            if len(values) != 5:
                raise ValueError(
                    f"{label_path}:{line_number}: expected 5 values, got {len(values)}"
                )

            class_id = int(values[0])
            if not 0 <= class_id < NUM_CLASSES:
                raise ValueError(
                    f"{label_path}:{line_number}: class ID must be in [0, 35]"
                )
            x_center, y_center, box_width, box_height = map(float, values[1:])
            if not all(0.0 <= value <= 1.0 for value in (x_center, y_center, box_width, box_height)):
                raise ValueError(
                    f"{label_path}:{line_number}: YOLO coordinates must be normalized to [0, 1]"
                )

            x1 = (x_center - box_width / 2.0) * image_width
            y1 = (y_center - box_height / 2.0) * image_height
            x2 = (x_center + box_width / 2.0) * image_width
            y2 = (y_center + box_height / 2.0) * image_height
            boxes.append([
                max(0.0, min(float(image_width), x1)),
                max(0.0, min(float(image_height), y1)),
                max(0.0, min(float(image_width), x2)),
                max(0.0, min(float(image_height), y2)),
            ])
            labels.append(class_id)

        # Store paths relative to dataset_root so the JSON works with --image-root.
        samples.append({
            "image": image_path.relative_to(dataset_root).as_posix(),
            "boxes": boxes,
            "labels": labels,
        })

    return samples


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        default="/mnt/f/JacksonTran/CamAI/Data/OCR",
        help="Dataset root containing images/{train,val} and labels/{train,val}",
    )
    parser.add_argument(
        "--output-dir",
        default=".",
        help="Directory for generated train.json and val.json",
    )
    parser.add_argument(
        "--skip-missing-labels",
        action="store_true",
        help="Skip images without a matching label file instead of writing empty annotations",
    )
    args = parser.parse_args()

    dataset_root = Path(args.data_root).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    for split in ("train", "val"):
        samples = convert_split(
            dataset_root,
            split,
            DEFAULT_EXTENSIONS,
            include_empty=not args.skip_missing_labels,
        )
        output_path = output_dir / f"{split}.json"
        output_path.write_text(
            json.dumps(samples, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"Wrote {len(samples)} samples to {output_path}")


if __name__ == "__main__":
    main()