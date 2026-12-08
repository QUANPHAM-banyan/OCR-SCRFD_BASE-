"""Inspect which detection stride contributes most on one input image.

Example:
    python3 infer_by_stride.py \
        --image /path/to/image.jpg \
        --checkpoint runs/char_detector/best.pt \
        --output-dir stride_debug
"""

import argparse
from pathlib import Path

import torch
from PIL import Image, ImageDraw

try:
    from torchvision.ops import nms
except ImportError as exc:
    raise ImportError("torchvision with the nms operator is required") from exc

try:
    from .main import CHARACTER_CLASSES, build_scrfd_char, distance_to_bbox, make_grid_points
    from .process import (
        decode_plate_text,
        preprocess_image,
        scale_boxes_to_original,
        suppress_overlapping_detections,
    )
except ImportError:
    from main import CHARACTER_CLASSES, build_scrfd_char, distance_to_bbox, make_grid_points
    from process import (
        decode_plate_text,
        preprocess_image,
        scale_boxes_to_original,
        suppress_overlapping_detections,
    )


def load_checkpoint(model: torch.nn.Module, checkpoint: str, device: torch.device) -> None:
    try:
        state = torch.load(checkpoint, map_location=device, weights_only=True)
    except TypeError:  # Older PyTorch versions do not support weights_only.
        state = torch.load(checkpoint, map_location=device)
    if isinstance(state, dict):
        state = state.get("model_state_dict", state.get("state_dict", state))
    model.load_state_dict(state)


def class_aware_nms(
    boxes: torch.Tensor,
    scores: torch.Tensor,
    labels: torch.Tensor,
    threshold: float,
    max_detections: int,
) -> torch.Tensor:
    if boxes.numel() == 0:
        return torch.empty(0, dtype=torch.long, device=boxes.device)
    max_coordinate = boxes.max()
    offsets = labels.float() * (max_coordinate + 1.0)
    keep = nms(boxes + offsets[:, None], scores, threshold)
    return keep[:max_detections]


@torch.no_grad()
def inspect_image(
    image_path: str,
    checkpoint: str,
    output_dir: Path,
    score_threshold: float,
    nms_threshold: float,
    max_detections: int,
    device_name: str,
) -> None:
    device = torch.device(
        device_name or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    model = build_scrfd_char().to(device)
    load_checkpoint(model, checkpoint, device)
    model.eval()

    tensor, original_image, meta_scale, original_size = preprocess_image(
        image_path, image_size=640, device=device
    )
    cls_scores, box_preds = model(tensor)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"image={image_path}")
    print(f"device={device}, input_size=640, score_threshold={score_threshold}")
    print(
        "stride | points | candidates | after_nms | max_score | mean_positive_score"
    )
    print("-------|--------|------------|-----------|-----------|-------------------")

    for cls_score, box_pred, stride in zip(cls_scores, box_preds, model.head.strides):
        _, _, height, width = cls_score.shape
        points = make_grid_points(height, width, stride, device)
        scores = (
            cls_score[0]
            .sigmoid()
            .permute(1, 2, 0)
            .reshape(-1, model.head.num_classes)
        )
        best_scores, labels = scores.max(dim=1)
        distances = torch.nn.functional.softplus(
            box_pred[0].permute(1, 2, 0).reshape(-1, 4)
        ) * stride
        boxes = distance_to_bbox(points, distances)

        candidate_mask = best_scores >= score_threshold
        candidate_count = int(candidate_mask.sum())
        positive_scores = best_scores[candidate_mask]
        keep = class_aware_nms(
            boxes[candidate_mask],
            best_scores[candidate_mask],
            labels[candidate_mask],
            nms_threshold,
            max_detections,
        )

        max_score = float(best_scores.max())
        mean_score = (
            float(positive_scores.mean()) if positive_scores.numel() else 0.0
        )
        print(
            f"{stride:>6} | {points.shape[0]:>6} | {candidate_count:>10} | "
            f"{keep.numel():>9} | {max_score:>9.4f} | {mean_score:>17.4f}"
        )

        if keep.numel() == 0:
            continue

        selected_boxes = boxes[candidate_mask][keep]
        selected_scores = best_scores[candidate_mask][keep]
        selected_labels = labels[candidate_mask][keep]
        scale, pad_x, pad_y = meta_scale
        selected = torch.cat(
            (
                selected_boxes,
                selected_scores[:, None],
                selected_labels.float()[:, None],
            ),
            dim=1,
        )
        selected = scale_boxes_to_original(
            selected,
            scale,
            pad_x,
            pad_y,
            original_size[0],
            original_size[1],
        ).cpu()
        selected = suppress_overlapping_detections(selected, 0.50)

        print(f"         decoded_plate[{stride}]={decode_plate_text(selected.tolist()) or '[none]'}")

        canvas = original_image.copy()
        draw = ImageDraw.Draw(canvas)
        for x1, y1, x2, y2, score, class_id in selected.tolist():
            class_name = CHARACTER_CLASSES[int(class_id)]
            draw.rectangle((x1, y1, x2, y2), outline="red", width=1)
        canvas.save(output_dir / f"stride_{stride}.jpg")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, help="Input image")
    parser.add_argument("--checkpoint", required=True, help="36-class checkpoint")
    parser.add_argument("--output-dir", default="stride_debug")
    parser.add_argument("--score", type=float, default=0.35)
    parser.add_argument("--nms", type=float, default=0.45)
    parser.add_argument("--max-detections", type=int, default=100)
    parser.add_argument("--device", default="")
    args = parser.parse_args()

    inspect_image(
        args.image,
        args.checkpoint,
        Path(args.output_dir),
        args.score,
        args.nms,
        args.max_detections,
        args.device,
    )


if __name__ == "__main__":
    main()
