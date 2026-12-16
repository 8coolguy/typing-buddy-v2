"""Heatmap keypoint model: MobileNetV3 backbone + light FPN decoder to stride 4."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models import (
    MobileNet_V3_Large_Weights,
    MobileNet_V3_Small_Weights,
    mobilenet_v3_large,
    mobilenet_v3_small,
)

from .data import NUM_JOINTS

BACKBONES = {
    "mnv3_large": (mobilenet_v3_large, MobileNet_V3_Large_Weights.IMAGENET1K_V1),
    "mnv3_small": (mobilenet_v3_small, MobileNet_V3_Small_Weights.IMAGENET1K_V1),
}


def conv_bn(cin: int, cout: int, k: int = 3) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cout, k, padding=k // 2, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class HeatmapNet(nn.Module):
    """Outputs (N, 21, H/4, W/4) heatmaps.

    The decoder merges backbone features at strides 32, 16, 8 and 4 (FPN style), so the
    stride-4 output keeps the fine detail fingertips need."""

    stride = 4

    def __init__(self, backbone: str = "mnv3_large", pretrained: bool = True, width: int = 96, joints: int = NUM_JOINTS):
        super().__init__()
        ctor, weights = BACKBONES[backbone]
        self.features = ctor(weights=weights if pretrained else None).features
        self.backbone_name = backbone

        # Find the last layer at each stride with a dummy pass.
        self.taps: list[int] = []
        chans: list[int] = []
        with torch.no_grad():
            x = torch.zeros(1, 3, 64, 64)
            sizes = []
            for i, layer in enumerate(self.features):
                x = layer(x)
                sizes.append((x.shape[-1], x.shape[1]))
            for s in (16, 8, 4, 2):  # 64/stride for strides 4, 8, 16, 32
                i = max(k for k, (w, _) in enumerate(sizes) if w == s)
                self.taps.append(i)
                chans.append(sizes[i][1])
        self.lateral = nn.ModuleList(nn.Conv2d(c, width, 1) for c in chans)
        self.smooth = nn.ModuleList(conv_bn(width, width) for _ in chans[:-1])
        self.head = nn.Sequential(conv_bn(width, width), nn.Conv2d(width, joints, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = []
        for i, layer in enumerate(self.features):
            x = layer(x)
            if i in self.taps:
                feats.append(x)
            if i == self.taps[-1]:
                break
        # feats: strides 4, 8, 16, 32 -> merge top-down
        y = self.lateral[3](feats[3])
        for lvl in (2, 1, 0):
            y = F.interpolate(y, size=feats[lvl].shape[-2:], mode="bilinear", align_corners=False)
            y = self.smooth[lvl](y + self.lateral[lvl](feats[lvl]))
        return self.head(y)


def heatmap_loss(pred: torch.Tensor, target: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Per-joint MSE, masked by visibility. Scaled so typical values sit around 1."""
    per_joint = ((pred - target) ** 2).mean(dim=(2, 3))
    return (per_joint * weights).sum() / weights.sum().clamp(min=1) * 1000
