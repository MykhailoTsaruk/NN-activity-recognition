"""PyTorch Dataset over a split of the class cache."""

import random
from pathlib import Path

import torch
from torch.utils.data import Dataset

from dataset.split import SplitPart, read_split
from dataset.transforms import ClipTransform

MODES = ("clip", "frame")


class VideoDataset(Dataset):
    """One part (train / val / test) of a split as a torch Dataset.

    mode="clip":  sample -> (T, 3, H, W), label. For CNN + LSTM and 3D CNN.
    mode="frame": baseline without temporal information.
                  train: one random frame of the clip -> (3, H, W)
                  val/test: the whole clip (T, 3, H, W), the model averages per-frame predictions
    """

    def __init__(self, cache_dir: Path, split: dict | Path, part: str, transform: ClipTransform, mode: str = "clip"):
        if mode not in MODES:
            raise ValueError(f"Unknown mode {mode}, expected one of {MODES}")
        if not isinstance(split, dict):
            split = read_split(split)
        self.data = SplitPart(cache_dir, split, part)
        self.transform = transform
        self.mode = mode
        self.single_frame = mode == "frame" and part == "train"

    @property
    def classes(self) -> list[str]:
        return self.data.classes

    @property
    def labels(self):
        return self.data.labels

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int]:
        clip, label = self.data[i]
        if self.single_frame:
            t = random.randrange(len(clip))
            return self.transform(clip[t:t + 1])[0], label
        return self.transform(clip), label
