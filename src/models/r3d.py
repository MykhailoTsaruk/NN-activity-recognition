"""3D CNN: r3d_18 pretrained on Kinetics-400, convolutions over space and time with partial freezing."""

import torch
import torch.nn as nn
from torchvision.models import video

from models.backbone import TRAINABLE

FEATURE_DIM = 512


class R3D(nn.Module):
    """(B, T, 3, H, W) -> logits (B, C).

    Every 3D convolution covers 3 neighboring frames, so motion is modeled inside the network
    from the first layer on, without a separate recurrent part. Global average pooling over
    time and space gives one 512-d vector per clip, followed by the same head as in the other models.

    trainable: "none" / "layer4" / "all", same meaning and same frozen-BatchNorm handling as ResNet18Backbone.
    """

    def __init__(self, num_classes: int, trainable: str = "layer4", dropout: float = 0.3, pretrained: bool = True):
        super().__init__()
        if trainable not in TRAINABLE:
            raise ValueError(f"Unknown trainable={trainable}, expected one of {TRAINABLE}")
        net = video.r3d_18(weights=video.R3D_18_Weights.KINETICS400_V1 if pretrained else None)
        self.stem = nn.Sequential(net.stem, net.layer1, net.layer2, net.layer3)
        self.layer4 = net.layer4
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.trainable = trainable
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(FEATURE_DIM, num_classes))

        for p in self.stem.parameters():
            p.requires_grad = trainable == "all"
        for p in self.layer4.parameters():
            p.requires_grad = trainable != "none"

    def train(self, mode: bool = True):
        super().train(mode)
        if self.trainable != "all":
            self.stem.eval()
        if self.trainable == "none":
            self.layer4.eval()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 2, 1, 3, 4)  # dataset gives (B, T, 3, H, W), Conv3d expects (B, 3, T, H, W)
        with torch.set_grad_enabled(torch.is_grad_enabled() and self.trainable == "all"):
            x = self.stem(x)
        with torch.set_grad_enabled(torch.is_grad_enabled() and self.trainable != "none"):
            x = self.layer4(x)
        return self.head(self.pool(x).flatten(1))
