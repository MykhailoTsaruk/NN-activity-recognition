"""ImageNet-pretrained ResNet18 as a per-frame feature extractor with partial freezing."""

import torch
import torch.nn as nn
from torchvision import models

FEATURE_DIM = 512
TRAINABLE = ("none", "layer4", "all")


class ResNet18Backbone(nn.Module):
    """Frame (B, 3, H, W) -> feature vector (B, 512).

    trainable:
        "none"   - the whole backbone is frozen, it only extracts features
        "layer4" - only the last residual block is fine-tuned
        "all"    - the whole backbone is fine-tuned

    Frozen parts run without autograd (less GPU memory) and stay in eval mode,
    so their BatchNorm statistics are not changed by model.train().
    """

    def __init__(self, trainable: str = "layer4", pretrained: bool = True):
        super().__init__()
        if trainable not in TRAINABLE:
            raise ValueError(f"Unknown trainable={trainable}, expected one of {TRAINABLE}")
        net = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool, net.layer1, net.layer2, net.layer3)
        self.layer4 = net.layer4
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.trainable = trainable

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
        with torch.set_grad_enabled(torch.is_grad_enabled() and self.trainable == "all"):
            x = self.stem(x)
        with torch.set_grad_enabled(torch.is_grad_enabled() and self.trainable != "none"):
            x = self.layer4(x)
        return self.pool(x).flatten(1)
