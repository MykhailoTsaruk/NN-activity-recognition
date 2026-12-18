"""Baseline without temporal information: ResNet18 classifies single frames."""

import torch
import torch.nn as nn

from models.backbone import FEATURE_DIM, ResNet18Backbone


class FrameCNN(nn.Module):
    """(B, 3, H, W) -> logits (B, C) for one frame.

    (B, T, 3, H, W) -> logits (B, C) averaged over the T frames. Frame order is ignored,
    so the model sees the same frames as CNN + LSTM but no motion between them.
    """

    def __init__(self, num_classes: int, trainable: str = "layer4", dropout: float = 0.3, pretrained: bool = True):
        super().__init__()
        self.backbone = ResNet18Backbone(trainable, pretrained)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(FEATURE_DIM, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4:
            return self.head(self.backbone(x))
        b, t = x.shape[:2]
        logits = self.head(self.backbone(x.flatten(0, 1)))
        return logits.view(b, t, -1).mean(1)
