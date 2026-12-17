"""PuddleMix-Seg architecture for binary road-puddle segmentation."""

from torch import nn
from torch.nn import functional as F

import ddrnet23_slim_upstream as upstream
from mix_attention import LightMixAttention


class PuddleContextPyramid(nn.Module):
    def __init__(self):
        super().__init__()
        self.stages = nn.ModuleList(
            nn.Sequential(
                nn.AdaptiveAvgPool2d(size),
                nn.Conv2d(512, 128, 1, bias=False),
                upstream.BatchNorm2d(128),
                nn.ReLU(inplace=True),
            )
            for size in (1, 2, 7)
        )
        self.conv_out = nn.Sequential(
            nn.Conv2d(128, 128, 3, padding=1, bias=False),
            upstream.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        a, b, c = (
            F.interpolate(stage(x), size=x.shape[-2:], mode="bilinear", align_corners=False)
            for stage in self.stages
        )
        return self.conv_out(a + b + c)


class PuddleMixSeg(nn.Module):
    """Return two-class segmentation logits at the input resolution."""

    def __init__(self):
        super().__init__()
        self.model = upstream.DualResNet(
            upstream.BasicBlock, [2, 2, 2, 2], num_classes=2, planes=32,
            head_planes=64, context_pyramid=PuddleContextPyramid(),
            attention=LightMixAttention(),
        )

    def forward(self, image):
        logits = self.model(image)
        return F.interpolate(logits, size=image.shape[-2:], mode="bilinear", align_corners=False)
