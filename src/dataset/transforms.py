"""Clip preprocessing: crop, resize, flip, normalization.

Random parameters are drawn once per clip and applied to every frame,
otherwise the crop would jump between frames and create fake motion.
"""

import random

import numpy as np
import torch
import torch.nn.functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
KINETICS_MEAN = (0.43216, 0.394666, 0.37645)
KINETICS_STD = (0.22803, 0.22145, 0.216989)


class ClipTransform:
    """uint8 clip (T, H, W, 3) -> normalized float tensor (T, 3, size, size).

    train: random square crop with side in [min_scale, 1] of the frame, random horizontal flip
    eval:  center crop of side `eval_crop` of the frame
    The crop is then resized to `size` (e.g. 224 for ResNet, 112 for r3d_18).

    full_frame=True (eval only): no crop, the whole frame of any aspect ratio is resized with the
    same scale factor as the eval crop, so people keep the size in pixels the model was trained on.
    Output: (T, 3, H', W') with the height size / eval_crop (249 for 224). Works with models that
    end in global average pooling (ResNet), which accept any input shape.
    """

    def __init__(self, size: int, train: bool, mean=IMAGENET_MEAN, std=IMAGENET_STD,
                 min_scale: float = 0.8, eval_crop: float = 0.9, flip: bool = True, full_frame: bool = False):
        if full_frame and train:
            raise ValueError("full_frame is for evaluation only, training uses square crops")
        self.size = size
        self.train = train
        self.min_scale = min_scale
        self.eval_crop = eval_crop
        self.flip = flip
        self.full_frame = full_frame
        self.mean = torch.tensor(mean).view(1, 3, 1, 1)
        self.std = torch.tensor(std).view(1, 3, 1, 1)

    def _crop_box(self, h: int, w: int) -> tuple[int, int, int]:
        short = min(h, w)
        if self.train:
            side = random.randint(round(short * self.min_scale), short)
            return random.randint(0, h - side), random.randint(0, w - side), side
        side = round(short * self.eval_crop)
        return (h - side) // 2, (w - side) // 2, side

    def _full_frame(self, clip: np.ndarray) -> torch.Tensor:
        h, w = clip.shape[1:3]
        # scale by the height, not the short side: all training clips are landscape, so their short side
        # is the height; matching the height keeps a standing person at the trained size in pixels
        # also for portrait videos, where the short side would be the width
        scale = self.size / (h * self.eval_crop)
        x = torch.from_numpy(np.array(clip)).permute(0, 3, 1, 2).float().div_(255.0)
        x = F.interpolate(x, size=(round(h * scale), round(w * scale)), mode="bilinear", align_corners=False,
                          antialias=True)
        return (x - self.mean) / self.std

    def __call__(self, clip: np.ndarray) -> torch.Tensor:
        if self.full_frame:
            return self._full_frame(clip)
        top, left, side = self._crop_box(*clip.shape[1:3])
        # np.array copies: the clip is a read-only memmap view, torch needs its own writable buffer
        x = torch.from_numpy(np.array(clip[:, top:top + side, left:left + side]))
        x = x.permute(0, 3, 1, 2).float().div_(255.0)
        if side != self.size:
            x = F.interpolate(x, size=(self.size, self.size), mode="bilinear", align_corners=False, antialias=True)
        if self.train and self.flip and random.random() < 0.5:
            x = x.flip(-1)
        return (x - self.mean) / self.std
