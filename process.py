import argparse
from pathlib import Path
from typing import Iterable, Optional, Tuple, List, Sequence
import numpy as np
import torch
from PIL import Image, ImageDraw

try:
    from .main import build_scrfd_traffic_model
except ImportError:
    from main import build_scrfd_traffic_model


IMAGE_SIZE = 640

# IDs must match the training annotations/YAML: 0-9 -> 0-9, A-Z -> 10-35.
try:
    from .main import CHARACTER_CLASSES
except ImportError:
    from main import CHARACTER_CLASSES
CLASS_NAMES = list(CHARACTER_CLASSES)
DIGIT_NAMES = set("0123456789")
LETTER_NAMES = set("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
DIGIT_FROM_LOOKALIKE = {
    "O": "0",
    "D": "0",
    "Q": "0",
    "I": "1",
    "L": "1",
    "Z": "2",
    "S": "5",
    "G": "6",
    "T": "7",
    "B": "8",
}
LETTER_FROM_LOOKALIKE = {
    "0": "O",
    "1": "I",
    "2": "Z",
    "5": "S",
    "6": "G",
    "8": "B",
}


def suppress_overlapping_detections(
    detections: torch.Tensor,
    overlap_threshold: float = 0.50,
) -> torch.Tensor:
    """Keep the highest-confidence box when duplicate boxes overlap too much."""
    if detections.numel() == 0 or detections.shape[0] < 2:
        return detections
    if not 0.0 < overlap_threshold <= 1.0:
        raise ValueError("overlap_threshold must be in (0, 1]")

    order = detections[:, 4].argsort(descending=True)
    keep = []
    for index in order.tolist():
        x1, y1, x2, y2 = detections[index, :4].tolist()
        area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        duplicate = False
        for kept_index in keep:
            kx1, ky1, kx2, ky2 = detections[kept_index, :4].tolist()
            kept_area = max(0.0, kx2 - kx1) * max(0.0, ky2 - ky1)
            ix1, iy1 = max(x1, kx1), max(y1, ky1)
            ix2, iy2 = min(x2, kx2), min(y2, ky2)
            intersection = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            if min(area, kept_area) > 0.0 and intersection / min(area, kept_area) > overlap_threshold:
                duplicate = True
                break
        if not duplicate:
            keep.append(index)
    return detections[keep]


def decode_plate_text(
    detections: Iterable[Sequence[float]],
    row_tolerance: float = 1.0,
) -> str:
    """Convert character detections into left-to-right plate text.

    For a two-line plate, detections are grouped by vertical center and the
    returned text concatenates the rows without adding a separator. The plate format
    constraints are applied while decoding: first two characters are digits,
    third character is a letter, and the lower row is numeric.
    """
    characters = []
    for detection in detections:
        if len(detection) < 6:
            continue
        x1, y1, x2, y2, score, class_id = [float(value) for value in detection[:6]]
        class_idx = int(class_id)
        if not 0 <= class_idx < len(CLASS_NAMES):
            continue
        characters.append({
            "x": (x1 + x2) * 0.5,
            "y": (y1 + y2) * 0.5,
            "height": max(1.0, y2 - y1),
            "char": CLASS_NAMES[class_idx],
            "score": score,
        })

    if not characters:
        return ""

    # Tách dòng bằng khoảng cách lớn nhất giữa các tâm box theo trục y.
    # Cách gom greedy với ngưỡng 1.0 * chiều cao ký tự có thể gộp nhầm hai
    # dòng của biển số nhỏ, sau đó thứ tự x sẽ làm ký tự hai dòng bị đan xen.
    median_height = sorted(item["height"] for item in characters)[len(characters) // 2]
    sorted_by_y = sorted(characters, key=lambda value: value["y"])
    rows = [sorted_by_y]

    if len(sorted_by_y) >= 4:
        y_values = [item["y"] for item in sorted_by_y]
        gaps = [y_values[index + 1] - y_values[index] for index in range(len(y_values) - 1)]
        split_index = max(range(len(gaps)), key=gaps.__getitem__)
        minimum_row_gap = max(8.0, 0.45 * row_tolerance * median_height)
        left_count = split_index + 1
        right_count = len(sorted_by_y) - left_count
        if gaps[split_index] >= minimum_row_gap and left_count >= 2 and right_count >= 2:
            rows = [sorted_by_y[:left_count], sorted_by_y[left_count:]]

    rows.sort(key=lambda row: sum(item["y"] for item in row) / len(row))

    decoded_rows = []
    for row_index, row in enumerate(rows):
        ordered_row = sorted(row, key=lambda value: value["x"])
        filtered_row = []
        for item in ordered_row:
            character = item["char"]
            if row_index > 0:
                # The lower row is numeric. Convert characters that visually
                # resemble digits before applying the constraint.
                character = DIGIT_FROM_LOOKALIKE.get(character, character)
                allowed = DIGIT_NAMES
            elif len(filtered_row) < 2:
                # The first two positions are numeric, so B/O/D/I/etc. are
                # interpreted as their digit equivalents.
                character = DIGIT_FROM_LOOKALIKE.get(character, character)
                allowed = DIGIT_NAMES
            elif len(filtered_row) == 2:
                # The third position is alphabetic, so convert common digit
                # lookalikes back to letters when needed.
                character = LETTER_FROM_LOOKALIKE.get(character, character)
                allowed = LETTER_NAMES
            else:
                allowed = set(CHARACTER_CLASSES)

            if character in allowed:
                filtered_row.append(character)
        if filtered_row:
            decoded_rows.append("".join(filtered_row))

    return "".join(decoded_rows)


def load_model(
    checkpoint: Optional[str] = None,
    device: Optional[str] = None,
) -> torch.nn.Module:
    """Create the multi-class detector and optionally load trained weights."""
    runtime_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = build_scrfd_traffic_model().to(runtime_device)

    if checkpoint:
        try:
            state = torch.load(
                checkpoint,
                map_location=runtime_device,
                weights_only=True,
            )
        except TypeError:  # Older PyTorch versions do not support weights_only.
            state = torch.load(checkpoint, map_location=runtime_device)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        model.load_state_dict(state, strict=False)

    model.eval()
    return model


def preprocess_image(
    image_path: str,
    image_size: int = IMAGE_SIZE,
    device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, Image.Image, Tuple[float, float, float], Tuple[int, int]]:
    """Load an image and convert it to a model input tensor using Letterbox."""
    # Match training preprocessing: grayscale replicated across 3 channels.
    image = Image.open(image_path).convert("L").convert("RGB")
    original_width, original_height = image.size

    # Tính toán tỷ lệ Letterbox (giữ nguyên aspect ratio)
    scale = min(image_size / original_width, image_size / original_height)
    new_width = int(original_width * scale)
    new_height = int(original_height * scale)

    resized_image = image.resize((new_width, new_height), Image.BILINEAR)

    # Tạo canvas vuông màu xám nền làm đệm
    padded_image = Image.new("RGB", (image_size, image_size), (128, 128, 128))
    pad_x = (image_size - new_width) // 2
    pad_y = (image_size - new_height) // 2
    padded_image.paste(resized_image, (pad_x, pad_y))

    # Đưa về Tensor định dạng chuẩn [1, 3, H, W]
    image_data = np.array(padded_image, dtype=np.uint8)
    tensor = torch.from_numpy(image_data).permute(2, 0, 1).float()
    tensor = tensor / 255.0
    tensor = tensor.unsqueeze(0)  # Thêm chiều batch_size = 1

    if device is not None:
        tensor = tensor.to(device)

    meta_scale = (scale, float(pad_x), float(pad_y))
    meta_orig_size = (original_width, original_height)

    return tensor, image, meta_scale, meta_orig_size


def scale_boxes_to_original(
    detections: torch.Tensor,
    scale: float,
    pad_x: float,
    pad_y: float,
    original_width: int,
    original_height: int,
) -> torch.Tensor:
    """Transform predicted bounding boxes from canvas coordinates back to original image size."""
    if detections.numel() == 0:
        return detections

    scaled = detections.clone()
    # Trừ đi khoảng đệm (padding) và chia lại cho scale gốc
    scaled[:, [0, 2]] = (scaled[:, [0, 2]] - pad_x) / scale
    scaled[:, [1, 3]] = (scaled[:, [1, 3]] - pad_y) / scale

    # Gờ giới hạn tọa độ nằm trong biên ảnh gốc
    scaled[:, [0, 2]] = scaled[:, [0, 2]].clamp(0, original_width)
    scaled[:, [1, 3]] = scaled[:, [1, 3]].clamp(0, original_height)

    return scaled


def detect_traffic_objects(
    image_path: str,
    checkpoint: Optional[str] = None,
    image_size: int = IMAGE_SIZE,
    score_threshold: float = 0.35,
    nms_threshold: float = 0.45,
    device: Optional[str] = None,
) -> Tuple[List[List[float]], Image.Image]:
    """Run end-to-end multi-class inference on a single image file."""
    model = load_model(checkpoint, device)
    runtime_device = next(model.parameters()).device

    tensor, original_image, meta_scale, meta_orig = preprocess_image(
        image_path,
        image_size=image_size,
        device=runtime_device
    )

    # Dự đoán từ mô hình (kết quả đã qua Multi-class NMS)
    detections_batch = model.predict(
        tensor,
        score_threshold=score_threshold,
        nms_threshold=nms_threshold
    )
    detections = detections_batch[0]  # Lấy kết quả của ảnh đầu tiên (và duy nhất trong batch)

    scale, pad_x, pad_y = meta_scale
    orig_w, orig_h = meta_orig
    
    # Khôi phục tọa độ về kích thước ảnh ban đầu
    scaled_detections = scale_boxes_to_original(
        detections, scale, pad_x, pad_y, orig_w, orig_h
    )
    scaled_detections = suppress_overlapping_detections(scaled_detections)

    plate_text = decode_plate_text(scaled_detections.tolist())
    print(f"Detected plate: {plate_text or '[no characters]'}")

    return scaled_detections.tolist(), original_image


def draw_detections(
    image: Image.Image,
    detections: Iterable[Sequence[float]],
    output_path: str,
) -> None:
    """Draw predicted multi-class bounding boxes and labels on the image and save it."""
    canvas = image.copy()
    draw = ImageDraw.Draw(canvas)

    for detection in detections:
        # Bóc tách 6 thuộc tính: x1, y1, x2, y2, score, class_id
        x1, y1, x2, y2, score, class_id = [float(value) for value in detection]
        
        # Lấy tên nhãn tương ứng dựa vào class_id
        class_idx = int(class_id)
        class_name = CLASS_NAMES[class_idx] if class_idx < len(CLASS_NAMES) else "unknown"
        
        label_text = f"{class_name} {score:.2f}"
        
        # Vẽ khung hình chữ nhật và viết chữ nhãn lên ảnh
        draw.rectangle((x1, y1, x2, y2), outline="red", width=1)
        draw.text((x1, max(0.0, y1 - 14.0)), label_text, fill="red")

    canvas.save(output_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run multi-class traffic object detection.")
    parser.add_argument("image", help="Path to an input image")
    parser.add_argument("--checkpoint", help="Path to trained model weights")
    parser.add_argument("--output", default="traffic_result.jpg", help="Path for drawn result")
    parser.add_argument("--size", type=int, default=IMAGE_SIZE, help="Model input size")
    parser.add_argument("--score", type=float, default=0.35, help="Score threshold")
    parser.add_argument("--nms", type=float, default=0.45, help="NMS IoU threshold")
    parser.add_argument("--device", help="Device, for example cpu or cuda")
    args = parser.parse_args()

    detections, image = detect_traffic_objects(
        args.image,
        checkpoint=args.checkpoint,
        image_size=args.size,
        score_threshold=args.score,
        nms_threshold=args.nms,
        device=args.device,
    )

    draw_detections(image, detections, args.output)
    print(f"Done! Found {len(detections)} objects. Result saved to {args.output}")


if __name__ == "__main__":
    main()
