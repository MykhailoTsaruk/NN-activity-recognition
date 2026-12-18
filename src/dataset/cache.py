"""Per-class cache: every video of a class is decoded once into <cache_dir>/<class>.npy.

Files of one class:
    <class>.npy    uint8 (N, T, H, W, 3), RGB
    <class>.json   {"class", "num_frames", "size", "videos": [{"name", "group"}, ...]}

The .json is written last, so its presence means the class cache is complete.
"""

import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from tqdm import tqdm

from dataset.video import video_to_matrix

_GROUP_RE = re.compile(r"_g(\d+)_c\d+")


def group_of(video_name: str) -> int:
    """UCF101 group id from a name like v_PushUps_g03_c02."""
    match = _GROUP_RE.search(video_name)
    if match is None:
        raise ValueError(f"No group id in video name {video_name}")
    return int(match.group(1))


def class_info(cache_dir: Path, cls: str) -> dict | None:
    path = Path(cache_dir) / f"{cls}.json"
    return json.loads(path.read_text()) if path.exists() else None


def build_class_cache(videos_dir: Path, cache_dir: Path, cls: str, num_frames: int = 16, size: int = 128,
                      workers: int = 8, overwrite: bool = False) -> dict:
    """Decode all videos of one class into <cache_dir>/<cls>.npy. Skips the class if already cached."""
    cache_dir = Path(cache_dir)
    info = class_info(cache_dir, cls)
    if info is not None and not overwrite:
        if (info["num_frames"], info["size"]) != (num_frames, size):
            raise ValueError(f"{cls} is cached with num_frames={info['num_frames']}, size={info['size']}; "
                             f"use another cache_dir or overwrite=True")
        return info

    videos = sorted((Path(videos_dir) / cls).glob("*.avi"))
    if not videos:
        raise FileNotFoundError(f"No .avi videos in {Path(videos_dir) / cls}")
    cache_dir.mkdir(parents=True, exist_ok=True)

    # write into a temp file first, an interrupted run must not leave a half-filled cache
    tmp_path = cache_dir / f"{cls}.tmp.npy"
    X = np.lib.format.open_memmap(tmp_path, mode="w+", dtype=np.uint8, shape=(len(videos), num_frames, size, size, 3))
    # OpenCV releases the GIL while decoding, so threads give a real speedup
    with ThreadPoolExecutor(workers) as pool:
        matrices = pool.map(lambda path: video_to_matrix(path, num_frames, size), videos)
        for i, matrix in enumerate(tqdm(matrices, total=len(videos), desc=cls, leave=False)):
            X[i] = matrix
    X.flush()
    del X
    tmp_path.replace(cache_dir / f"{cls}.npy")

    info = {
        "class": cls,
        "num_frames": num_frames,
        "size": size,
        "videos": [{"name": p.stem, "group": group_of(p.stem)} for p in videos],
    }
    (cache_dir / f"{cls}.json").write_text(json.dumps(info, indent=2))
    return info


def build_cache(videos_dir: Path, cache_dir: Path, classes: list[str], num_frames: int = 16, size: int = 128,
                workers: int = 8, overwrite: bool = False) -> dict[str, dict]:
    """Build the cache for several classes, already cached ones are skipped."""
    return {cls: build_class_cache(videos_dir, cache_dir, cls, num_frames, size, workers, overwrite)
            for cls in tqdm(classes, desc="classes")}


def load_class(cache_dir: Path, cls: str, mmap: bool = True) -> tuple[np.ndarray, dict]:
    """(X (N, T, H, W, 3), info) of one cached class. mmap=True reads clips from disk only on indexing."""
    info = class_info(cache_dir, cls)
    if info is None:
        raise FileNotFoundError(f"Class {cls} is not cached in {cache_dir}")
    X = np.load(Path(cache_dir) / f"{cls}.npy", mmap_mode="r" if mmap else None)
    return X, info
