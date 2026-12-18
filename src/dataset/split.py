"""Train / val / test split over the class cache, by UCF101 group id.

A split is a small JSON with references [class, index in <class>.npy], the data is never copied.
All clips of one group (same actor, scene and source video) go to the same part, otherwise
near-identical clips would be in train and test at once.

Default: UCF101 official split 1 for test (groups 1-7), groups 8-10 for validation, 11-25 train.
"""

import json
from pathlib import Path

import numpy as np

from dataset.cache import class_info, load_class

PARTS = ("train", "val", "test")
OFFICIAL_TEST_GROUPS = tuple(range(1, 8))
DEFAULT_VAL_GROUPS = (8, 9, 10)


def make_split(cache_dir: Path, classes: list[str], test_groups=OFFICIAL_TEST_GROUPS,
               val_groups=DEFAULT_VAL_GROUPS) -> dict:
    """Assign every cached clip of the classes to train / val / test by its group."""
    test_groups, val_groups = set(test_groups), set(val_groups)
    if test_groups & val_groups:
        raise ValueError(f"Groups both in test and val: {sorted(test_groups & val_groups)}")

    split = {
        "classes": list(classes),
        "groups": {"test": sorted(test_groups), "val": sorted(val_groups)},
        **{part: [] for part in PARTS},
    }
    for cls in classes:
        info = class_info(cache_dir, cls)
        if info is None:
            raise FileNotFoundError(f"Class {cls} is not cached in {cache_dir}")
        for idx, video in enumerate(info["videos"]):
            group = video["group"]
            part = "test" if group in test_groups else "val" if group in val_groups else "train"
            split[part].append([cls, idx])
    return split


def save_split(split: dict, path: Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(split, indent=1))


def read_split(path: Path) -> dict:
    return json.loads(Path(path).read_text())


class SplitPart:
    """One part of a split as an indexable collection: part[i] -> (clip uint8 (T, H, W, 3), label).

    Class files are opened through memmap, so only the requested clips are read from disk.
    They are opened lazily and are not pickled: a DataLoader worker process gets only paths
    and opens its own memmaps (pickling a memmap would copy the whole array).
    """

    def __init__(self, cache_dir: Path, split: dict, part: str):
        if part not in PARTS:
            raise ValueError(f"Unknown part {part}, expected one of {PARTS}")
        self.cache_dir = Path(cache_dir)
        self.classes = split["classes"]
        self.items = split[part]
        label_of = {cls: i for i, cls in enumerate(self.classes)}
        self.labels = np.array([label_of[cls] for cls, _ in self.items], dtype=np.int64)
        missing = [cls for cls in self.classes if class_info(self.cache_dir, cls) is None]
        if missing:
            raise FileNotFoundError(f"Classes not cached in {self.cache_dir}: {missing}")
        self._arrays = None

    def __getstate__(self):
        return {**self.__dict__, "_arrays": None}

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i: int) -> tuple[np.ndarray, int]:
        if self._arrays is None:
            self._arrays = {cls: load_class(self.cache_dir, cls)[0] for cls in self.classes}
        cls, idx = self.items[i]
        return np.asarray(self._arrays[cls][idx]), int(self.labels[i])
