import argparse
from typing import List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# Class IDs used by the annotation files and by inference output.
# Keep this order identical to the Ultralytics YAML:
# digits are 0-9 and uppercase letters are 10-35.
CHARACTER_CLASSES = tuple("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ")
NUM_CHARACTER_CLASSES = len(CHARACTER_CLASSES)

# Đảm bảo import hàm nms của torchvision cho quá trình hậu xử lý
try:
    from torchvision.ops import nms
    from torchvision.models import (
        MobileNet_V2_Weights,
        MobileNet_V3_Large_Weights,
        MobileNet_V3_Small_Weights,
        mobilenet_v2,
        mobilenet_v3_large,
        mobilenet_v3_small,
    )
except ImportError:
    raise ImportError("Please install torchvision to use the nms operator.")


class ConvBNReLU(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int,
                 stride: int = 1, padding: int = 0, groups: int = 1):
        super().__init__(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size,
                stride=stride,
                padding=padding,
                groups=groups,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )


class SqueezeExcite(nn.Module):
    """Cheap channel-attention block (MobileNetV3-style)."""

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        hidden = max(1, channels // reduction)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(channels, hidden, kernel_size=1)
        self.act = nn.ReLU(inplace=True)
        self.fc2 = nn.Conv2d(hidden, channels, kernel_size=1)
        self.gate = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = self.pool(x)
        scale = self.act(self.fc1(scale))
        scale = self.gate(self.fc2(scale))
        return x * scale


class DepthwiseSeparableConv(nn.Module):
    """Depthwise-separable block with SE attention and a residual skip
    whenever stride == 1 and channels match (closer to a MobileNetV2-style
    inverted residual, without the expansion-ratio complexity)."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1, use_se: bool = True):
        super().__init__()
        self.use_residual = (stride == 1 and in_channels == out_channels)

        self.depthwise = ConvBNReLU(
            in_channels,
            in_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            groups=in_channels,
        )
        self.se = SqueezeExcite(in_channels) if use_se else nn.Identity()
        self.pointwise = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.depthwise(x)
        out = self.se(out)
        out = self.pointwise(out)
        if self.use_residual:
            out = out + x
        return out


class MobileNetV1(nn.Module):
    out_channels = [64, 128, 256, 384]

    def __init__(self) -> None:
        super().__init__()
        # Stem: stride 2
        self.stem = nn.Sequential(
            ConvBNReLU(3, 16, kernel_size=3, stride=2, padding=1),
            DepthwiseSeparableConv(16, 32, stride=1, use_se=False),
        )
        # stride 4 -> returned as c0 (new: feeds the small-object detection level)
        self.stage1 = nn.Sequential(
            DepthwiseSeparableConv(32, 64, stride=2),
            DepthwiseSeparableConv(64, 64, stride=1),
        )
        # stride 8  -> returned as c1
        self.stage2 = nn.Sequential(
            DepthwiseSeparableConv(64, 128, stride=2),
            DepthwiseSeparableConv(128, 128, stride=1),
            DepthwiseSeparableConv(128, 128, stride=1),
        )
        # stride 16 -> returned as c2
        self.stage3 = nn.Sequential(
            DepthwiseSeparableConv(128, 256, stride=2),
            DepthwiseSeparableConv(256, 256, stride=1),
            DepthwiseSeparableConv(256, 256, stride=1),
        )
        # stride 32 -> returned as c3
        self.stage4 = nn.Sequential(
            DepthwiseSeparableConv(256, 384, stride=2),
            DepthwiseSeparableConv(384, 384, stride=1),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.stem(x)
        c0 = self.stage1(x)    # stride 4,  64 ch
        c1 = self.stage2(c0)   # stride 8,  128 ch
        c2 = self.stage3(c1)   # stride 16, 256 ch
        c3 = self.stage4(c2)   # stride 32, 384 ch
        return c0, c1, c2, c3


class MobileNetV3SmallBackbone(nn.Module):
    """ImageNet-pretrained MobileNetV3-Small feature extractor.

    The selected torchvision feature blocks produce maps at strides 4, 8, 16
    and 32, matching the detector's existing FPN levels.
    """

    out_channels = [16, 24, 40, 96]

    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        self.model = mobilenet_v3_small(weights=weights)
        self.features = self.model.features
        # stem, stride-4 block, stride-8 block, stride-16 block, stride-32 block
        self.feature_indices = (1, 2, 4, 9)

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        outputs = []
        for index, layer in enumerate(self.features):
            x = layer(x)
            if index in self.feature_indices:
                outputs.append(x)
        if len(outputs) != 4:
            raise RuntimeError(
                f"Expected 4 MobileNetV3 feature maps, got {len(outputs)}"
            )
        return tuple(outputs)


class MobileNetV3LargeBackbone(nn.Module):
    """ImageNet-pretrained MobileNetV3-Large feature extractor."""

    out_channels = [24, 40, 80, 160]

    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        weights = MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
        self.features = mobilenet_v3_large(weights=weights).features
        self.feature_indices = (2, 4, 7, 13)

    def forward(self, x: torch.Tensor):
        outputs = []
        for index, layer in enumerate(self.features):
            x = layer(x)
            if index in self.feature_indices:
                outputs.append(x)
        if len(outputs) != 4:
            raise RuntimeError(f"Expected 4 MobileNetV3-Large maps, got {len(outputs)}")
        return tuple(outputs)


class MobileNetV2Backbone(nn.Module):
    """ImageNet-pretrained MobileNetV2 feature extractor."""

    out_channels = [24, 32, 64, 160]

    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        weights = MobileNet_V2_Weights.DEFAULT if pretrained else None
        self.features = mobilenet_v2(weights=weights).features
        self.feature_indices = (2, 4, 8, 16)

    def forward(self, x: torch.Tensor):
        outputs = []
        for index, layer in enumerate(self.features):
            x = layer(x)
            if index in self.feature_indices:
                outputs.append(x)
        if len(outputs) != 4:
            raise RuntimeError(f"Expected 4 MobileNetV2 maps, got {len(outputs)}")
        return tuple(outputs)


class MobileNetV4Backbone(nn.Module):
    """Pretrained MobileNetV4-Conv-Small backbone from timm."""

    model_name = "mobilenetv4_conv_small.e2400_r224_in1k"

    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        try:
            import timm
        except ImportError as exc:
            raise ImportError(
                "MobileNetV4 requires timm. Install it with: pip install timm"
            ) from exc

        self.model = timm.create_model(
            self.model_name,
            pretrained=pretrained,
            features_only=True,
            out_indices=(1, 2, 3, 4),
        )
        self.out_channels = self.model.feature_info.channels()
        reductions = list(self.model.feature_info.reduction())
        if reductions != [4, 8, 16, 32]:
            raise RuntimeError(
                f"Expected MobileNetV4 reductions [4, 8, 16, 32], got {reductions}"
            )

    def forward(self, x: torch.Tensor):
        outputs = self.model(x)
        if len(outputs) != 4:
            raise RuntimeError(f"Expected 4 MobileNetV4 maps, got {len(outputs)}")
        return tuple(outputs)


class MobileNetV4MediumBackbone(MobileNetV4Backbone):
    """Pretrained MobileNetV4-Conv-Medium backbone from timm."""

    model_name = "mobilenetv4_conv_medium.e500_r224_in1k"


class LFPN(nn.Module):
    def __init__(self, in_channels_list: Sequence[int], out_channels: int) -> None:
        super().__init__()
        self.lateral_convs = nn.ModuleList([
            nn.Conv2d(in_channels, out_channels, kernel_size=1)
            for in_channels in in_channels_list
        ])
        self.fpn_convs = nn.ModuleList([
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
            for _ in in_channels_list
        ])

    def forward(self, inputs: Sequence[torch.Tensor]) -> List[torch.Tensor]:
        laterals = [conv(x) for conv, x in zip(self.lateral_convs, inputs)]
        for i in range(len(laterals) - 1, 0, -1):
            size = laterals[i - 1].shape[2:]
            laterals[i - 1] = laterals[i - 1] + F.interpolate(laterals[i], size=size, mode="nearest")
        outputs = [conv(x) for conv, x in zip(self.fpn_convs, laterals)]
        return outputs


class ConvHead(nn.Module):
    def __init__(self, in_channels: int):
        super().__init__()

        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(in_channels, in_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(in_channels, in_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.layers(x)

class ClassificationHead(nn.Module):
    def __init__(self, in_channels: int, num_classes: int):
        super().__init__()

        self.conv = ConvHead(in_channels)

        self.pred = nn.Conv2d(
            in_channels,
            num_classes,
            kernel_size=1,
        )

    def forward(self, x):
        x = self.conv(x)
        return self.pred(x)

class RegressionHead(nn.Module):
    def __init__(self, in_channels: int):
        super().__init__()

        self.conv = ConvHead(in_channels)

        self.pred = nn.Conv2d(
            in_channels,
            4,
            kernel_size=1,
        )

    def forward(self, x):
        x = self.conv(x)
        return self.pred(x)

class DetectionHead(nn.Module):
    def __init__(
        self,
        num_classes: int,
        in_channels: int,
        anchors_per_level: int = 1,
    ):
        super().__init__()

        self.num_classes = num_classes
        self.anchors_per_level = anchors_per_level
        self.strides = [4, 8, 16, 32]

        self.cls_heads = nn.ModuleList([
            ClassificationHead(
                in_channels,
                num_classes * anchors_per_level,
            )
            for _ in self.strides
        ])

        self.reg_heads = nn.ModuleList([
            RegressionHead(in_channels)
            for _ in self.strides
        ])

    def forward(
        self,
        features: List[torch.Tensor],
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:

        cls_scores = [
            head(feature)
            for head, feature in zip(self.cls_heads, features)
        ]

        box_preds = [
            head(feature)
            for head, feature in zip(self.reg_heads, features)
        ]

        return cls_scores, box_preds


class SCRFDCharDetector(nn.Module):
    def __init__(
        self,
        num_classes: int = NUM_CHARACTER_CLASSES,
        backbone: str = "v3_small",
    ) -> None:
        super().__init__()
        backbone_classes = {
            "v1": MobileNetV1,
            "v3_small": MobileNetV3SmallBackbone,
            "v3_large": MobileNetV3LargeBackbone,
            "v2": MobileNetV2Backbone,
            "v4": MobileNetV4Backbone,
            "v4_medium": MobileNetV4MediumBackbone,
        }
        if backbone not in backbone_classes:
            raise ValueError(f"Unsupported backbone: {backbone}")
        self.backbone_name = backbone
        backbone_class = backbone_classes[backbone]
        self.backbone = (
            backbone_class()
            if backbone == "v1"
            else backbone_class(pretrained=True)
        )
        self.neck = LFPN(
            in_channels_list=self.backbone.out_channels,
            out_channels=64,
        )
        self.head = DetectionHead(num_classes=num_classes, in_channels=64, anchors_per_level=1)

    def forward(self, x: torch.Tensor) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        features = self.backbone(x)
        features = self.neck(features)
        cls_scores, box_preds = self.head(features)
        return cls_scores, box_preds

    @torch.no_grad()
    def predict(
        self,
        images: torch.Tensor,
        score_threshold: float = 0.35,
        nms_threshold: float = 0.45,
        max_detections: int = 100,
    ) -> List[torch.Tensor]:
        self.eval()
        cls_scores, box_preds = self(images)
        batch_size = images.shape[0]
        results = []

        for batch_idx in range(batch_size):
            image_boxes = []
            image_scores = []
            image_labels = []

            for cls_score, box_pred, stride in zip(cls_scores, box_preds, self.head.strides):
                _, _, height, width = cls_score.shape
                points = make_grid_points(height, width, stride, images.device)

                # Biến đổi scores về dạng: [H * W, num_classes]
                scores = cls_score[batch_idx].sigmoid().permute(1, 2, 0).reshape(-1, self.head.num_classes)
                # Biến đổi khoảng cách box về dạng: [H * W, 4]
                distances = F.softplus(box_pred[batch_idx].permute(1, 2, 0).reshape(-1, 4)) * stride

                # Duyệt qua từng class để lọc ngưỡng score
                for class_idx in range(self.head.num_classes):
                    cls_scores_per_class = scores[:, class_idx]
                    keep = cls_scores_per_class >= score_threshold
                    if keep.any():
                        image_scores.append(cls_scores_per_class[keep])
                        image_boxes.append(distance_to_bbox(points[keep], distances[keep]))
                        image_labels.append(torch.full_like(cls_scores_per_class[keep], class_idx, dtype=torch.long))

            if not image_boxes:
                # Trả về tensor rỗng kích thước [0, 6] (x1, y1, x2, y2, score, class_id)
                results.append(images.new_zeros((0, 6)))
                continue

            boxes = torch.cat(image_boxes, dim=0)
            scores = torch.cat(image_scores, dim=0)
            labels = torch.cat(image_labels, dim=0)

            # Thực hiện Multi-class NMS bằng kỹ thuật dịch tọa độ (offset) theo class_id
            max_coordinate = boxes.max()
            offsets = labels * (max_coordinate + 1)
            boxes_for_nms = boxes + offsets[:, None]

            keep = nms(boxes_for_nms, scores, nms_threshold)[:max_detections]

            # Kết quả trả về gồm 6 cột: x1, y1, x2, y2, score, class_id
            results.append(torch.cat((boxes[keep], scores[keep, None], labels[keep, None].float()), dim=1))

        return results


def build_scrfd_char(
    num_classes: int = NUM_CHARACTER_CLASSES,
    backbone: str = "v3_small",
) -> SCRFDCharDetector:
    return SCRFDCharDetector(num_classes=num_classes, backbone=backbone)


# Backward-compatible names used by older package/inference code.
SCRFDTrafficDetector = SCRFDCharDetector
build_scrfd_traffic_model = build_scrfd_char


def make_grid_points(height: int, width: int, stride: int, device: torch.device) -> torch.Tensor:
    shift_x = torch.arange(0, width, device=device) * stride + stride // 2
    shift_y = torch.arange(0, height, device=device) * stride + stride // 2
    y, x = torch.meshgrid(shift_y, shift_x, indexing="ij")
    return torch.stack((x.reshape(-1), y.reshape(-1)), dim=1).float()


def distance_to_bbox(points: torch.Tensor, distance: torch.Tensor) -> torch.Tensor:
    x1 = points[:, 0] - distance[:, 0]
    y1 = points[:, 1] - distance[:, 1]
    x2 = points[:, 0] + distance[:, 2]
    y2 = points[:, 1] + distance[:, 3]
    return torch.stack((x1, y1, x2, y2), dim=1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--height", type=int, default=640)
    parser.add_argument("--width", type=int, default=640)
    args = parser.parse_args()

    model = build_scrfd_char()
    dummy = torch.randn(1, 3, args.height, args.width)
    cls_scores, box_preds = model(dummy)
    detections = model.predict(dummy, score_threshold=0.01)

    print("classification outputs:", [tuple(x.shape) for x in cls_scores])
    print("regression outputs:", [tuple(x.shape) for x in box_preds])
    print("detections shape (batch 0):", detections[0].shape)


if __name__ == "__main__":
    main()
