#!/usr/bin/env python3
"""Rename YOLO images and labels using character annotations.

Expected dataset layout:
    dataset/
      data.yaml
      train/images, train/labels
      valid/images, valid/labels
      test/images,  test/labels

Run once in dry-run mode, then use --apply to rename files.
"""

from __future__ import annotations

import argparse
import re
import uuid
from pathlib import Path
 
try:
    import yaml
except ImportError as exc:
    raise SystemExit("Thiếu PyYAML. Cài bằng: pip install pyyaml") from exc


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def load_names(yaml_path: Path) -> list[str]:
    with yaml_path.open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file)

    names = data.get("names")
    if isinstance(names, dict):
        return [names[i] for i in sorted(names, key=lambda key: int(key))]
    if isinstance(names, list):
        return names
    raise ValueError(f"Không tìm thấy names trong {yaml_path}")


def read_characters(label_path: Path, names: list[str]) -> str:
    characters = []

    if not label_path.exists():
        return "unknown"

    for line_number, line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), 1):
        fields = line.split()
        if len(fields) < 5:
            print(f"Cảnh báo: bỏ dòng lỗi {label_path}:{line_number}")
            continue

        try:
            class_id = int(float(fields[0]))
            x_center = float(fields[1])
            y_center = float(fields[2])
            height = float(fields[4])
        except ValueError:
            print(f"Cảnh báo: bỏ dòng không hợp lệ {label_path}:{line_number}")
            continue

        if not 0 <= class_id < len(names):
            print(f"Cảnh báo: class_id {class_id} ngoài phạm vi trong {label_path}")
            continue

        class_name = str(names[class_id]).strip()

        # Class 32 trong dataset này là bbox toàn bộ biển số, không phải ký tự.
        if class_name.lower() in {"license plates", "license plate"}:
            continue

        # Lưu cả x/y để xử lý biển số hai dòng.
        characters.append((x_center, y_center, height, class_name))

    if not characters:
        return "unknown"

    # Tách hai hàng bằng khoảng cách y lớn nhất giữa các ký tự.
    # Các ký tự cùng hàng thường có y_center gần nhau.
    y_values = sorted(item[1] for item in characters)
    median_height = sorted(item[2] for item in characters)[len(characters) // 2]
    gaps = [y_values[index + 1] - y_values[index] for index in range(len(y_values) - 1)]

    split_index = -1
    if gaps:
        largest_gap = max(gaps)
        largest_gap_index = gaps.index(largest_gap)
        if largest_gap >= max(0.05, median_height * 0.75):
            split_index = largest_gap_index

    if split_index >= 0:
        top_y = y_values[split_index]
        top_row = [item for item in characters if item[1] <= top_y]
        bottom_row = [item for item in characters if item[1] > top_y]
        rows = [top_row, bottom_row]
    else:
        rows = [characters]

    # Biển hai dòng: đọc trái -> phải ở dòng trên, sau đó dòng dưới.
    ordered = []
    for row in rows:
        ordered.extend(sorted(row, key=lambda item: item[0]))

    plate_text = "".join(item[3] for item in ordered)
    plate_text = re.sub(r"[^A-Za-z0-9]+", "", plate_text).upper()
    return plate_text or "unknown"


def image_for_stem(images_dir: Path, stem: str) -> Path | None:
    matches = [path for path in images_dir.iterdir()
               if path.is_file() and path.stem == stem and path.suffix.lower() in IMAGE_EXTENSIONS]
    return sorted(matches)[0] if matches else None


def collect_items(dataset_root: Path) -> list[tuple[Path, Path, str]]:
    items = []
    for split in ("train", "valid", "test"):
        images_dir = dataset_root / split / "images"
        labels_dir = dataset_root / split / "labels"
        if not images_dir.is_dir():
            print(f"Bỏ qua, không có thư mục: {images_dir}")
            continue

        for image_path in sorted(images_dir.iterdir()):
            if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            label_path = labels_dir / f"{image_path.stem}.txt"
            items.append((image_path, label_path, split))
    return items


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path, help="Ví dụ: /mnt/f/QuanPM/testocr")
    parser.add_argument("--apply", action="store_true", help="Thực sự đổi tên; mặc định chỉ xem trước")
    args = parser.parse_args()

    dataset_root = args.dataset.resolve()
    yaml_path = dataset_root / "data.yaml"
    names = load_names(yaml_path)
    items = collect_items(dataset_root)

    planned: list[tuple[Path, Path, Path, Path]] = []
    counters: dict[tuple[str, str], int] = {}
    planned_names: set[tuple[str, str]] = set()

    for image_path, label_path, split in items:
        plate_text = read_characters(label_path, names)
        key = (split, plate_text)
        counters[key] = counters.get(key, 0) + 1
        suffix = image_path.suffix.lower()
        # Không dùng dấu "_" trong tên file.
        new_stem = f"{plate_text}{counters[key]:04d}"
        # Biển duy nhất giữ nguyên tên; chỉ thêm -2, -3... nếu bị trùng.
        occurrence = counters[key]
        new_stem = plate_text if occurrence == 1 else f"{plate_text}-{occurrence}"

        # Tránh trùng tên khi tên đích đã xuất hiện trong kế hoạch.
        while (split, new_stem) in planned_names:
            occurrence += 1
            counters[key] = occurrence
            new_stem = f"{plate_text}-{occurrence}"
        planned_names.add((split, new_stem))

        new_image_path = image_path.with_name(new_stem + suffix)
        new_label_path = label_path.with_name(new_stem + ".txt")
        planned.append((image_path, label_path, new_image_path, new_label_path))

    for old_image, old_label, new_image, new_label in planned:
        print(f"[{old_image.parent.parent.name}] {old_image.name} -> {new_image.name}")

    if not args.apply:
        print(f"\nDry-run: {len(planned)} ảnh. Dùng thêm --apply để đổi tên thật.")
        return

    # Đổi sang tên tạm trước để tránh va chạm với file đã tồn tại.
    temporary: list[tuple[Path, Path, Path, Path]] = []
    for old_image, old_label, new_image, new_label in planned:
        token = uuid.uuid4().hex
        temp_image = old_image.with_name(f".__rename_{token}{old_image.suffix}")
        temp_label = old_label.with_name(f".__rename_{token}.txt")
        old_image.rename(temp_image)
        if old_label.exists():
            old_label.rename(temp_label)
        temporary.append((temp_image, temp_label, new_image, new_label))

    for temp_image, temp_label, new_image, new_label in temporary:
        temp_image.rename(new_image)
        if temp_label.exists():
            temp_label.rename(new_label)

    print(f"\nĐã đổi tên {len(planned)} ảnh và label.")


if __name__ == "__main__":
    main()