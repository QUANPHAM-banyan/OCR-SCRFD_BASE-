"""Run character detection and plate-text decoding on every image in a directory."""

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from torchvision.ops import nms

try:
    from .main import build_scrfd_char, distance_to_bbox, make_grid_points
    from .process import (
        CLASS_NAMES,
        CHARACTER_CLASSES,
        decode_plate_text,
        draw_detections,
        preprocess_image,
        scale_boxes_to_original,
        suppress_overlapping_detections,
    )
except ImportError:
    from main import build_scrfd_char, distance_to_bbox, make_grid_points
    from process import (
        CLASS_NAMES,
        decode_plate_text,
        draw_detections,
        preprocess_image,
        scale_boxes_to_original,
        suppress_overlapping_detections,
    )


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@torch.no_grad()
def summarize_strides(
    model: torch.nn.Module,
    tensor: torch.Tensor,
    score_threshold: float,
    nms_threshold: float,
) -> tuple[int | None, dict[int, tuple[int, int, float]]]:
    """Return the strongest stride and per-stride detection statistics."""
    cls_scores, box_preds = model(tensor)
    summary = {}
    strongest_stride = None
    strongest_key = (-1, -1.0)

    for cls_score, box_pred, stride in zip(cls_scores, box_preds, model.head.strides):
        _, _, height, width = cls_score.shape
        points = make_grid_points(height, width, stride, tensor.device)
        scores = (
            cls_score[0]
            .sigmoid()
            .permute(1, 2, 0)
            .reshape(-1, model.head.num_classes)
        )
        best_scores, labels = scores.max(dim=1)
        mask = best_scores >= score_threshold
        candidates = int(mask.sum())
        if candidates == 0:
            summary[stride] = (0, 0, 0.0)
            continue

        distances = F.softplus(
            box_pred[0].permute(1, 2, 0).reshape(-1, 4)
        ) * stride
        boxes = distance_to_bbox(points, distances)[mask]
        selected_scores = best_scores[mask]
        selected_labels = labels[mask]
        max_coordinate = boxes.max()
        offsets = selected_labels.float() * (max_coordinate + 1.0)
        keep = nms(boxes + offsets[:, None], selected_scores, nms_threshold)
        mean_score = float(selected_scores.mean())
        summary[stride] = (candidates, int(keep.numel()), mean_score)
        key = (int(keep.numel()), mean_score)
        if key > strongest_key:
            strongest_key = key
            strongest_stride = stride

    return strongest_stride, summary


def load_checkpoint(model: torch.nn.Module, checkpoint: str, device: torch.device) -> None:
    try:
        state = torch.load(checkpoint, map_location=device, weights_only=True)
    except TypeError:  # Older PyTorch versions do not support weights_only.
        state = torch.load(checkpoint, map_location=device)
    if isinstance(state, dict):
        state = state.get("model_state_dict", state.get("state_dict", state))
    model.load_state_dict(state)


@torch.no_grad()
def run_directory(args: argparse.Namespace) -> None:
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    images = sorted(
        path for path in input_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not images:
        raise FileNotFoundError(f"No supported images found in {input_dir}")

    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    model = build_scrfd_char().to(device)
    load_checkpoint(model, args.checkpoint, device)
    model.eval()

    print(f"Found {len(images)} images; device={device}")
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
        strongest_stride, stride_summary = summarize_strides(
            model, tensor, args.score, args.nms
        )
        scale, pad_x, pad_y = meta_scale
        detections = scale_boxes_to_original(
            detections,
            scale,
            pad_x,
            pad_y,
            original_size[0],
            original_size[1],
        ).cpu()
        detections = suppress_overlapping_detections(detections, args.overlap)
        plate_text = decode_plate_text(detections.tolist()) or "[no characters]"

        relative_path = image_path.relative_to(input_dir)
        result_path = output_dir / relative_path
        result_path.parent.mkdir(parents=True, exist_ok=True)
        draw_detections(original_image, detections.tolist(), str(result_path))
        stride_text = ", ".join(
            f"s{s}:cand={stats[0]},nms={stats[1]},avg={stats[2]:.3f}"
            for s, stats in stride_summary.items()
        )
        print(
            f"[{index:>5}/{len(images)}] {relative_path} -> {plate_text} | "
            f"strongest_stride={strongest_stride} | {stride_text}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, help="Directory containing input images")
    parser.add_argument("--output-dir", default="results", help="Directory for annotated images")
    parser.add_argument("--checkpoint", required=True, help="36-class model checkpoint")
    parser.add_argument("--size", type=int, default=640)
    parser.add_argument("--score", type=float, default=0.35)
    parser.add_argument("--nms", type=float, default=0.45)
    parser.add_argument("--overlap", type=float, default=0.50,
                        help="Suppress boxes overlapping more than this ratio")
    parser.add_argument("--max-detections", type=int, default=100)
    parser.add_argument("--device", default="")
    run_directory(parser.parse_args())


if __name__ == "__main__":
    main()
