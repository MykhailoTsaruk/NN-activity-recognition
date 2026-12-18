"""Decode UCF101 videos into the per-class cache and save the group-based split.

    python scripts/prepare_dataset.py                          # all classes, 16 frames, size 240
    python scripts/prepare_dataset.py --classes PushUps Biking --size 128
"""

import argparse
from pathlib import Path

from dataset import build_cache, make_split, save_split

ROOT = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--videos-dir", type=Path, default=ROOT / "UCF-101")
    parser.add_argument("--cache-dir", type=Path, help="default: data/cache_<size>")
    parser.add_argument("--split-path", type=Path, help="default: data/splits/split1_<N>cls.json")
    parser.add_argument("--classes", nargs="+", help="default: every class folder in videos-dir")
    parser.add_argument("--num-frames", type=int, default=16)
    parser.add_argument("--size", type=int, default=240)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    classes = args.classes or sorted(p.name for p in args.videos_dir.iterdir() if p.is_dir())
    cache_dir = args.cache_dir or ROOT / "data" / f"cache_{args.size}"
    split_path = args.split_path or ROOT / "data" / "splits" / f"split1_{len(classes)}cls.json"

    build_cache(args.videos_dir, cache_dir, classes, args.num_frames, args.size, args.workers)
    split = make_split(cache_dir, classes)
    save_split(split, split_path)
    print(f"cache: {cache_dir}")
    print(f"split: {split_path}  train {len(split['train'])}  val {len(split['val'])}  test {len(split['test'])}")


if __name__ == "__main__":
    main()
