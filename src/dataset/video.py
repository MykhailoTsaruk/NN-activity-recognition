"""Reading a video and turning it into a fixed-size frame matrix."""

from pathlib import Path

import cv2
import numpy as np


def sample_indices(total: int, num_frames: int) -> np.ndarray:
    """Uniformly spaced frame indices over the whole video (repeats if the video is short)."""
    return np.linspace(0, max(total - 1, 0), num_frames).round().astype(int)


def resize_short_side(frame: np.ndarray, size: int) -> np.ndarray:
    """Resize the short side to `size` keeping the aspect ratio."""
    h, w = frame.shape[:2]
    scale = size / min(h, w)
    nh, nw = max(size, round(h * scale)), max(size, round(w * scale))
    return cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)


def resize_center_crop(frame: np.ndarray, size: int) -> np.ndarray:
    """Resize the short side to `size` keeping the aspect ratio, then crop the center square."""
    frame = resize_short_side(frame, size)
    nh, nw = frame.shape[:2]
    top, left = (nh - size) // 2, (nw - size) // 2
    return frame[top:top + size, left:left + size]


def video_to_matrix(path: Path, num_frames: int, size: int, crop: bool = True) -> np.ndarray:
    """Video file -> uint8 RGB array (num_frames, size, size, 3).

    crop=False keeps the whole frame: (num_frames, H, W, 3) with the short side equal to `size`.
    """
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video {path}")

    resize = resize_center_crop if crop else resize_short_side
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    wanted = sample_indices(total, num_frames)
    picked: dict[int, np.ndarray] = {}

    # grab() only decodes the stream position, retrieve() is called just for the needed frames
    i = 0
    while i <= wanted[-1] and cap.grab():
        if i in wanted:
            ok, frame = cap.retrieve()
            if ok:
                picked[i] = resize(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), size)
        i += 1
    cap.release()

    if not picked:
        raise RuntimeError(f"No frames decoded from {path}")

    # FRAME_COUNT of .avi can be larger than the real length: missing indices take the last read frame
    last = picked[min(picked)]
    out = np.empty((num_frames, *last.shape), dtype=np.uint8)
    for k, idx in enumerate(wanted):
        last = picked.get(idx, last)
        out[k] = last
    return out
