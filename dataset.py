import json
import random
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import torch
from PIL import Image, ImageEnhance
from PIL import ImageFilter
from torch.utils.data import Dataset


class TrafficDataset(Dataset):
    """Character detection dataset with 36 classes.

    Expected JSON format:

    [
      {
        "image": "images/traffic_001.jpg",
        "boxes": [[x1, y1, x2, y2], [x1, y1, x2, y2]],
        "labels": [0, 27]  # 0=0, ..., 9=9, A=10, ..., Z=35
      }
    ]

    Image paths can be absolute or relative to ``image_root``.
    """

    def __init__(
        self,
        annotation_file: str,
        image_root: str = ".",
        image_size: int = 640,
        indices: Optional[Sequence[int]] = None,
        augment: bool = False,
        hflip_prob: float = 0.0,
        color_jitter: float = 0.2,
        scale_jitter: float = 0.2,
        perspective_prob: float = 0.35,
        perspective_distortion: float = 0.08,
        shear_prob: float = 0.30,
        shear_degrees: float = 5.0,
        blur_prob: float = 0.25,
        blur_radius: float = 1.2,
        noise_prob: float = 0.25,
        noise_std: float = 0.025,
    ):
        self.annotation_file = Path(annotation_file)
        self.image_root = Path(image_root)
        self.image_size = image_size
        self.augment = augment
        self.hflip_prob = hflip_prob
        self.color_jitter = color_jitter
        self.scale_jitter = scale_jitter
        self.perspective_prob = perspective_prob
        self.perspective_distortion = perspective_distortion
        self.shear_prob = shear_prob
        self.shear_degrees = shear_degrees
        self.blur_prob = blur_prob
        self.blur_radius = blur_radius
        self.noise_prob = noise_prob
        self.noise_std = noise_std

        with self.annotation_file.open("r", encoding="utf-8") as handle:
            self.samples = json.load(handle)

        if not isinstance(self.samples, list):
            raise ValueError("annotation_file must contain a list of samples")
        if indices is not None:
            self.samples = [self.samples[index] for index in indices]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        sample = self.samples[index]
        image_path = Path(sample["image"])
        if not image_path.is_absolute():
            image_path = self.image_root / image_path

        # 1. Đọc ảnh gốc
        image = Image.open(image_path).convert("RGB")
        orig_w, orig_h = image.size
        boxes = torch.tensor(sample.get("boxes", []), dtype=torch.float32).reshape(-1, 4)
        labels = torch.tensor(sample.get("labels", []), dtype=torch.long).reshape(-1)
        if boxes.shape[0] != labels.shape[0]:
            raise ValueError(f"Sample {index} has different numbers of boxes and labels")
        if ((labels < 0) | (labels >= 36)).any():
            raise ValueError(f"Sample {index} contains a label outside [0, 35]")

        if self.augment:
            image, boxes, labels = self._apply_train_augmentations(image, boxes, labels)

        # 2. Tính toán tỷ lệ Letterbox (giữ nguyên aspect ratio)
        aug_w, aug_h = image.size
        scale = min(self.image_size / aug_w, self.image_size / aug_h)
        new_w = int(aug_w * scale)
        new_h = int(aug_h * scale)
        
        # Resize ảnh theo tỷ lệ chuẩn
        resized_img = image.resize((new_w, new_h), Image.BILINEAR)

        # Tạo một canvas trống hình vuông kích thước target_size 
        new_image = Image.new("RGB", (self.image_size, self.image_size), (128, 128, 128))
        
        # Tính toán khoảng đệm (padding) để đưa ảnh vào giữa canvas
        pad_x = (self.image_size - new_w) // 2
        pad_y = (self.image_size - new_h) // 2
        new_image.paste(resized_img, (pad_x, pad_y))

        # Chuyển đổi thành Tensor
        # Use bytearray so torch does not receive a read-only buffer from bytes().
        data = torch.frombuffer(bytearray(new_image.tobytes()), dtype=torch.uint8)
        image_tensor = data.reshape(self.image_size, self.image_size, 3).permute(2, 0, 1).float()
        image_tensor = image_tensor / 255.0
        if self.augment and self.noise_prob > 0 and random.random() < self.noise_prob:
            noise = torch.randn_like(image_tensor) * self.noise_std
            image_tensor = (image_tensor + noise).clamp(0.0, 1.0)

        # 3. Cập nhật lại tọa độ Bounding Box theo Letterbox
        if boxes.numel() > 0:
            # Tọa độ mới = (Tọa độ cũ * scale) + khoảng pad tương ứng
            boxes[:, [0, 2]] = boxes[:, [0, 2]] * scale + pad_x
            boxes[:, [1, 3]] = boxes[:, [1, 3]] * scale + pad_y
            
            # Gờ giới hạn tránh box vượt biên
            boxes[:, [0, 2]] = boxes[:, [0, 2]].clamp(0, self.image_size)
            boxes[:, [1, 3]] = boxes[:, [1, 3]].clamp(0, self.image_size)

        return {
            "image": image_tensor,
            "boxes": boxes,
            "labels": labels,
            "path": str(image_path),
            "original_size": torch.tensor([orig_w, orig_h], dtype=torch.float32),
        }

    def _apply_train_augmentations(
        self,
        image: Image.Image,
        boxes: torch.Tensor,
        labels: torch.Tensor,
    ) -> Tuple[Image.Image, torch.Tensor, torch.Tensor]:
        width, height = image.size

        if boxes.numel() > 0 and random.random() < self.hflip_prob:
            image = image.transpose(Image.FLIP_LEFT_RIGHT)
            x1 = boxes[:, 0].clone()
            x2 = boxes[:, 2].clone()
            boxes[:, 0] = width - x2
            boxes[:, 2] = width - x1

        if self.scale_jitter > 0:
            scale = random.uniform(1.0 - self.scale_jitter, 1.0 + self.scale_jitter)
            image, boxes, labels = self._scale_jitter_image(image, boxes, labels, scale)

        if self.perspective_prob > 0 and random.random() < self.perspective_prob:
            image, boxes = self._perspective_transform(
                image, boxes, self.perspective_distortion
            )

        if self.shear_prob > 0 and random.random() < self.shear_prob:
            image, boxes = self._shear_transform(image, boxes, self.shear_degrees)

        if self.color_jitter > 0:
            image = self._color_jitter_image(image)

        if self.blur_prob > 0 and random.random() < self.blur_prob:
            radius = random.uniform(0.15, max(0.15, self.blur_radius))
            image = image.filter(ImageFilter.GaussianBlur(radius=radius))

        return image, boxes, labels

    @staticmethod
    def _transform_box_corners(boxes: torch.Tensor, transform) -> torch.Tensor:
        if boxes.numel() == 0:
            return boxes
        corners = torch.stack(
            (
                boxes[:, [0, 1]],
                boxes[:, [2, 1]],
                boxes[:, [2, 3]],
                boxes[:, [0, 3]],
            ),
            dim=1,
        )
        transformed = transform(corners)
        x_min = transformed[..., 0].min(dim=1).values
        y_min = transformed[..., 1].min(dim=1).values
        x_max = transformed[..., 0].max(dim=1).values
        y_max = transformed[..., 1].max(dim=1).values
        return torch.stack((x_min, y_min, x_max, y_max), dim=1)

    def _shear_transform(
        self,
        image: Image.Image,
        boxes: torch.Tensor,
        max_degrees: float,
    ) -> Tuple[Image.Image, torch.Tensor]:
        width, height = image.size
        degrees = random.uniform(-max_degrees, max_degrees)
        shear = torch.tan(torch.tensor(degrees * torch.pi / 180.0)).item()

        # PIL's affine transform uses the inverse mapping. This matrix gives
        # the forward mapping x' = x + shear*y.
        image = image.transform(
            image.size,
            Image.Transform.AFFINE,
            (1.0, -shear, 0.0, 0.0, 1.0, 0.0),
            resample=Image.Resampling.BILINEAR,
            fillcolor=(128, 128, 128),
        )
        boxes = self._transform_box_corners(
            boxes,
            lambda points: torch.stack(
                (points[..., 0] + shear * points[..., 1], points[..., 1]), dim=-1
            ),
        )
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clamp(0, width)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clamp(0, height)
        return image, boxes

    def _perspective_transform(
        self,
        image: Image.Image,
        boxes: torch.Tensor,
        distortion: float,
    ) -> Tuple[Image.Image, torch.Tensor]:
        width, height = image.size
        dx = distortion * width
        dy = distortion * height
        start = [
            [0.0, 0.0],
            [float(width - 1), 0.0],
            [float(width - 1), float(height - 1)],
            [0.0, float(height - 1)],
        ]
        end = [
            [random.uniform(0.0, dx), random.uniform(0.0, dy)],
            [float(width - 1) - random.uniform(0.0, dx), random.uniform(0.0, dy)],
            [float(width - 1) - random.uniform(0.0, dx), float(height - 1) - random.uniform(0.0, dy)],
            [random.uniform(0.0, dx), float(height - 1) - random.uniform(0.0, dy)],
        ]

        image = image.transform(
            image.size,
            Image.Transform.PERSPECTIVE,
            self._perspective_coefficients(start, end),
            resample=Image.Resampling.BILINEAR,
            fillcolor=(128, 128, 128),
        )

        start_tensor = torch.tensor(start, dtype=torch.float32)
        end_tensor = torch.tensor(end, dtype=torch.float32)
        homography = self._homography(start_tensor, end_tensor)
        boxes = self._transform_box_corners(
            boxes,
            lambda points: self._apply_homography(points, homography),
        )
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clamp(0, width)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clamp(0, height)
        return image, boxes

    @staticmethod
    def _homography(start: torch.Tensor, end: torch.Tensor) -> torch.Tensor:
        rows = []
        targets = []
        for (x, y), (u, v) in zip(start.tolist(), end.tolist()):
            rows.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
            targets.append(u)
            rows.append([0, 0, 0, x, y, 1, -v * x, -v * y])
            targets.append(v)
        solution = torch.linalg.solve(
            torch.tensor(rows, dtype=torch.float32),
            torch.tensor(targets, dtype=torch.float32),
        )
        return torch.cat((solution, torch.ones(1))).reshape(3, 3)

    @staticmethod
    def _apply_homography(points: torch.Tensor, matrix: torch.Tensor) -> torch.Tensor:
        ones = torch.ones_like(points[..., :1])
        homogeneous = torch.cat((points, ones), dim=-1)
        mapped = homogeneous @ matrix.T
        return mapped[..., :2] / mapped[..., 2:].clamp(min=1e-6)

    @staticmethod
    def _perspective_coefficients(start, end):
        matrix = TrafficDataset._homography(
            torch.tensor(end, dtype=torch.float32),
            torch.tensor(start, dtype=torch.float32),
        )
        return tuple(float(value) for value in matrix.flatten()[:8])

    def _scale_jitter_image(
        self,
        image: Image.Image,
        boxes: torch.Tensor,
        labels: torch.Tensor,
        scale: float,
    ) -> Tuple[Image.Image, torch.Tensor, torch.Tensor]:
        width, height = image.size
        scaled_w = max(1, int(width * scale))
        scaled_h = max(1, int(height * scale))
        image = image.resize((scaled_w, scaled_h), Image.BILINEAR)

        if boxes.numel() > 0:
            boxes = boxes * scale

        if scale >= 1.0:
            max_left = max(0, scaled_w - width)
            max_top = max(0, scaled_h - height)
            left = random.randint(0, max_left) if max_left > 0 else 0
            top = random.randint(0, max_top) if max_top > 0 else 0
            image = image.crop((left, top, left + width, top + height))
            if boxes.numel() > 0:
                boxes[:, [0, 2]] -= left
                boxes[:, [1, 3]] -= top
        else:
            canvas = Image.new("RGB", (width, height), (128, 128, 128))
            max_left = width - scaled_w
            max_top = height - scaled_h
            left = random.randint(0, max_left) if max_left > 0 else 0
            top = random.randint(0, max_top) if max_top > 0 else 0
            canvas.paste(image, (left, top))
            image = canvas
            if boxes.numel() > 0:
                boxes[:, [0, 2]] += left
                boxes[:, [1, 3]] += top

        if boxes.numel() > 0:
            boxes[:, [0, 2]] = boxes[:, [0, 2]].clamp(0, width)
            boxes[:, [1, 3]] = boxes[:, [1, 3]].clamp(0, height)
            box_w = boxes[:, 2] - boxes[:, 0]
            box_h = boxes[:, 3] - boxes[:, 1]
            keep = (box_w > 2.0) & (box_h > 2.0)
            boxes = boxes[keep]
            labels = labels[keep]

        return image, boxes, labels

    def _color_jitter_image(self, image: Image.Image) -> Image.Image:
        min_factor = 1.0 - self.color_jitter
        max_factor = 1.0 + self.color_jitter
        enhancers = (ImageEnhance.Brightness, ImageEnhance.Contrast, ImageEnhance.Color)
        for enhancer_class in enhancers:
            factor = random.uniform(min_factor, max_factor)
            image = enhancer_class(image).enhance(factor)
        return image


def collate_traffic_batch(batch: Sequence[Dict[str, torch.Tensor]]) -> Dict[str, object]:
    images = torch.stack([item["image"] for item in batch], dim=0)
    return {
        "images": images,
        "boxes": [item["boxes"] for item in batch],
        "labels": [item["labels"] for item in batch],
        "paths": [item["path"] for item in batch],
        "original_sizes": torch.stack([item["original_size"] for item in batch], dim=0),
    }
