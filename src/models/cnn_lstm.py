"""CNN + LSTM/GRU: ResNet18 extracts per-frame features, a recurrent layer models their change over time."""

import torch
import torch.nn as nn

from models.backbone import FEATURE_DIM, ResNet18Backbone

RNN_TYPES = {"lstm": nn.LSTM, "gru": nn.GRU}
POOLING = ("last", "mean")


class CNNLSTM(nn.Module):
    """(B, T, 3, H, W) -> logits (B, C).

    All T frames pass through the same CNN as one batch of B*T images, the features
    are reshaped back into sequences (B, T, 512) and read by the RNN in temporal order.

    pooling:
        "last" - the hidden state after the last frame (summary of the whole sequence)
        "mean" - mean of the hidden states over all time steps
    """

    def __init__(self, num_classes: int, trainable: str = "layer4", rnn: str = "lstm", hidden: int = 256,
                 layers: int = 1, pooling: str = "last", dropout: float = 0.3, pretrained: bool = True):
        super().__init__()
        if rnn not in RNN_TYPES:
            raise ValueError(f"Unknown rnn={rnn}, expected one of {tuple(RNN_TYPES)}")
        if pooling not in POOLING:
            raise ValueError(f"Unknown pooling={pooling}, expected one of {POOLING}")
        self.backbone = ResNet18Backbone(trainable, pretrained)
        self.rnn = RNN_TYPES[rnn](FEATURE_DIM, hidden, num_layers=layers, batch_first=True,
                                  dropout=dropout if layers > 1 else 0.0)
        self.pooling = pooling
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t = x.shape[:2]
        feats = self.backbone(x.flatten(0, 1)).view(b, t, -1)  # (B, T, 512)
        out, _ = self.rnn(feats)                                # (B, T, hidden)
        summary = out[:, -1] if self.pooling == "last" else out.mean(1)
        return self.head(summary)
