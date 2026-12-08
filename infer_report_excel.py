"""Run directory inference and export an Excel accuracy report.

The ground-truth plate text is read from each image filename, for example::

    89A07379.jpg -> ground truth: 89A07379

The workbook contains the columns ``Hình ảnh``, ``Biển gốc``, ``Dự đoán`` and
``Đúng/Sai``.  The image name is a hyperlink to the original file.  A summary
with the overall exact-plate accuracy is written at the bottom and on a
separate ``Summary`` sheet.

Requires the ``openpyxl`` package on the inference machine.
"""

import argparse
import re
from pathlib import Path

import torch

try:
    from openpyxl import Workbook
    from openpyxl.drawing.image import Image as ExcelImage
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter
except ImportError as exc:
    raise ImportError("Install openpyxl to export Excel reports: pip install openpyxl") from exc

try:
    from .main import build_scrfd_char
    from .process import (
        decode_plate_text,
        draw_detections,
        preprocess_image,
        scale_boxes_to_original,
        suppress_overlapping_detections,
    )
except ImportError:
    from main import build_scrfd_char
    from process import (
        decode_plate_text,
        draw_detections,
        preprocess_image,
        scale_boxes_to_original,
        suppress_overlapping_detections,
    )


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def normalize_text(value: str) -> str:
    return re.sub(r"[^0-9A-Z]", "", value.upper())


def load_checkpoint(model: torch.nn.Module, checkpoint: str, device: torch.device) -> None:
    try:
        state = torch.load(checkpoint, map_location=device, weights_only=True)
    except TypeError:
        state = torch.load(checkpoint, map_location=device)
    if isinstance(state, dict):
        state = state.get("model_state_dict", state.get("state_dict", state))
    model.load_state_dict(state, strict=False)


def write_workbook(rows: list[dict], output_path: Path) -> None:
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Results"

    headers = ["Hình ảnh", "Biển gốc", "Dự đoán", "Đúng/Sai"]
    sheet.append(headers)
    header_fill = PatternFill("solid", fgColor="1F4E78")
    for cell in sheet[1]:
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = header_fill
        cell.alignment = Alignment(horizontal="center")

    for row_index, row in enumerate(rows, start=2):
        image_path = Path(row["image_path"])
        image_cell = sheet.cell(row=row_index, column=1)
        try:
            embedded_image = ExcelImage(str(image_path))
            max_width, max_height = 110, 65
            scale = min(max_width / embedded_image.width, max_height / embedded_image.height, 1.0)
            embedded_image.width = int(embedded_image.width * scale)
            embedded_image.height = int(embedded_image.height * scale)
            sheet.add_image(embedded_image, f"A{row_index}")
            sheet.row_dimensions[row_index].height = max(52, embedded_image.height * 0.75)
        except Exception:
            # Keep the report usable if one image cannot be embedded.
            image_cell.value = row["image"]
            image_cell.hyperlink = image_path.resolve().as_uri()
            image_cell.style = "Hyperlink"
        sheet.cell(row=row_index, column=2, value=row["ground_truth"])
        sheet.cell(row=row_index, column=3, value=row["prediction"])
        correct_cell = sheet.cell(row=row_index, column=4, value="Đúng" if row["correct"] else "Sai")
        correct_cell.fill = PatternFill(
            "solid", fgColor="C6EFCE" if row["correct"] else "FFC7CE"
        )

    first_data_row = 2
    last_data_row = len(rows) + 1
    summary_row = last_data_row + 2
    sheet.cell(row=summary_row, column=1, value="Tỷ lệ đúng").font = Font(bold=True)
    if rows:
        formula = f'=COUNTIF(D{first_data_row}:D{last_data_row},"Đúng")/COUNTA(B{first_data_row}:B{last_data_row})'
        accuracy_cell = sheet.cell(row=summary_row, column=2, value=formula)
        accuracy_cell.number_format = "0.00%"
        accuracy_cell.font = Font(bold=True)
    else:
        sheet.cell(row=summary_row, column=2, value=0).number_format = "0.00%"

    widths = {1: 18, 2: 18, 3: 18, 4: 12}
    for column_index, width in widths.items():
        sheet.column_dimensions[get_column_letter(column_index)].width = width
    sheet.freeze_panes = "A2"

    summary = workbook.create_sheet("Summary")
    summary.append(["Chỉ số", "Giá trị"])
    summary["A1"].font = summary["B1"].font = Font(bold=True, color="FFFFFF")
    summary["A1"].fill = summary["B1"].fill = header_fill
    summary.append(["Tổng số ảnh", len(rows)])
    summary.append(["Số ảnh đúng", sum(row["correct"] for row in rows)])
    summary.append(["Tỷ lệ đúng", "=B3/B2" if rows else 0])
    summary["B4"].number_format = "0.00%"
    summary.column_dimensions["A"].width = 20
    summary.column_dimensions["B"].width = 16

    output_path.parent.mkdir(parents=True, exist_ok=True)
    workbook.save(output_path)


@torch.no_grad()
def run(args: argparse.Namespace) -> None:
    input_dir = Path(args.input_dir).resolve()
    images = sorted(
        path for path in input_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not images:
        raise FileNotFoundError(f"No supported images found in {input_dir}")

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = build_scrfd_char().to(device)
    load_checkpoint(model, args.checkpoint, device)
    model.eval()

    rows = []
    for index, image_path in enumerate(images, start=1):
        tensor, original_image, meta_scale, original_size = preprocess_image(
            str(image_path), image_size=args.size, device=device
        )
        detections = model.predict(
            tensor,
            score_threshold=args.score,
            nms_threshold=args.nms,
            max_detections=args.max_detections,
        )[0]
        scale, pad_x, pad_y = meta_scale
        detections = scale_boxes_to_original(
            detections, scale, pad_x, pad_y, original_size[0], original_size[1]
        ).cpu()
        detections = suppress_overlapping_detections(detections, args.overlap)
        prediction = decode_plate_text(detections.tolist())
        ground_truth = normalize_text(image_path.stem)
        correct = prediction == ground_truth

        if args.annotated_dir:
            annotated_path = Path(args.annotated_dir) / image_path.relative_to(input_dir)
            annotated_path.parent.mkdir(parents=True, exist_ok=True)
            draw_detections(original_image, detections.tolist(), str(annotated_path))

        rows.append({
            "image": str(image_path.relative_to(input_dir)),
            "image_path": str(image_path),
            "ground_truth": ground_truth,
            "prediction": prediction,
            "correct": correct,
        })
        print(
            f"[{index:>4}/{len(images)}] {image_path.name} -> "
            f"{prediction or '[no characters]'} | {'Đúng' if correct else 'Sai'}"
        )

    write_workbook(rows, Path(args.output_xlsx))
    correct_count = sum(row["correct"] for row in rows)
    accuracy = correct_count / len(rows) if rows else 0.0
    print(f"Excel: {args.output_xlsx}")
    print(f"Exact accuracy: {correct_count}/{len(rows)} = {accuracy:.2%}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-xlsx", default="inference_report.xlsx")
    parser.add_argument("--annotated-dir", default="")
    parser.add_argument("--size", type=int, default=640)
    parser.add_argument("--score", type=float, default=0.35)
    parser.add_argument("--nms", type=float, default=0.45)
    parser.add_argument("--overlap", type=float, default=0.50)
    parser.add_argument("--max-detections", type=int, default=100)
    parser.add_argument("--device", default="")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
