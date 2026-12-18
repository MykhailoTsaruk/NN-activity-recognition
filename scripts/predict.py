"""Predict the activity on new videos with a trained run.

    python scripts/predict.py

A trained run is chosen by number, then a video file or a folder of videos (default: new_videos/,
searched with all subfolders) and the frame area: the center square crop used in training, the whole
frame without cropping, or auto (crop for landscape, whole frame for portrait videos).

If a video lies in a folder named like a trained class (e.g. new_videos/PushUps/PushUps_1.mp4), that
class is taken as the true label: predictions are marked as correct or wrong and the accuracy is
reported. new_videos_results/<model>/t<frames>/<run>/<auto|crop|full>/ gets an image per video (sampled frames + top-3
probabilities), predictions.csv with all results, summary.json (top-1 / top-3 accuracy) and, as for the
UCF101 test set, metrics.json (accuracy, F1), classification_report.txt and confusion_matrix.csv/.png.
"""

import os

# must be set before NumPy is imported, see scripts/train.py
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import csv
import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no GUI, figures are only saved to files
import matplotlib.pyplot as plt
import numpy as np
import torch

from cli import ask_value, choose
from dataset import ClipTransform, video_to_matrix
from dataset.cache import class_info
from dataset.video import resize_center_crop
from evaluate import choose_run, load_run
from models import build_transform
from training import evaluate_labels, get_device

ROOT = Path(__file__).resolve().parent.parent
VIDEOS_DIR = ROOT / "new_videos"
RESULTS_DIR = ROOT / "new_videos_results"  # kept apart from runs/, which holds training and UCF101 test results
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
TOP_K = 3
SHOWN_FRAMES = 8  # frames drawn in the prediction image
FRAME_AREAS = {
    "auto": "auto: square crop for landscape videos, whole frame for portrait videos",
    "crop": "center square crop (as in training)",
    "full": "whole frame, no crop",
}


def find_videos(path: Path) -> list[Path]:
    """The file itself, or all videos in the folder and its subfolders."""
    if path.is_file():
        return [path]
    return sorted(p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS)


def true_class(video: Path, classes: list[str]) -> str | None:
    """Class given by the name of the video's folder, None if the folder is not a trained class."""
    return video.parent.name if video.parent.name in classes else None


def sampling_of(cfg: dict) -> tuple[int, int]:
    """(num_frames, size) the training cache was built with, new videos are sampled the same way."""
    info = class_info(cfg["cache_dir"], cfg["classes"][0])
    return info["num_frames"], info["size"]


def read_frames(video: Path, num_frames: int, size: int, area: str) -> tuple[np.ndarray, str]:
    """Sampled frames and the area actually used ("crop" or "full"; "auto" decides by orientation)."""
    frames = video_to_matrix(video, num_frames, size, crop=False)
    h, w = frames.shape[1:3]
    if area == "full" or (area == "auto" and h > w):
        return frames, "full"
    return np.stack([resize_center_crop(f, size) for f in frames]), "crop"


@torch.no_grad()
def predict_video(model, frames: np.ndarray, transform: ClipTransform, device) -> np.ndarray:
    """uint8 frames (T, H, W, 3) -> class probabilities (C,)."""
    clip = transform(frames).unsqueeze(0).to(device)  # (1, T, 3, size, size)
    return model(clip).softmax(-1)[0].cpu().numpy()


def save_prediction_image(frames: np.ndarray, probs: np.ndarray, classes: list[str], title: str, path: Path):
    idx = np.linspace(0, len(frames) - 1, SHOWN_FRAMES).round().astype(int)
    top = probs.argsort()[::-1][:TOP_K]

    fig = plt.figure(figsize=(8, 6.4))
    grid = fig.add_gridspec(3, SHOWN_FRAMES // 2, height_ratios=[1, 1, 0.9])
    for n, i in enumerate(idx):
        ax = fig.add_subplot(grid[n // (SHOWN_FRAMES // 2), n % (SHOWN_FRAMES // 2)])
        ax.imshow(frames[i])
        ax.set_title(f"frame {i + 1}/{len(frames)}", fontsize=8)
        ax.axis("off")

    ax = fig.add_subplot(grid[2, :])
    labels = [classes[i] for i in top][::-1]
    values = probs[top][::-1]
    bars = ax.barh(labels, values, color=["#9aa5b1"] * (TOP_K - 1) + ["#2f6fb0"])
    for bar, v in zip(bars, values):
        ax.text(min(v + 0.01, 0.9), bar.get_y() + bar.get_height() / 2, f"{v:.1%}", va="center", fontsize=9)
    ax.set_xlim(0, 1)
    ax.set_xlabel("probability")
    ax.spines[["top", "right"]].set_visible(False)

    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    try:
        run_dir = choose_run("Run to predict with:")
        if run_dir is None:
            return
        VIDEOS_DIR.mkdir(exist_ok=True)
        print(f"\nVideo file or folder (put new videos into {VIDEOS_DIR} to use the default)")
        path = Path(ask_value("Path", str(VIDEOS_DIR), str, lambda v: Path(v.strip('"')).exists(),
                              "file or folder must exist").strip('"'))
        labels = list(FRAME_AREAS.values())
        area = list(FRAME_AREAS)[labels.index(choose("Frame area:", labels))]
    except (EOFError, KeyboardInterrupt):
        print("\ncancelled")
        return

    videos = find_videos(path)
    if not videos:
        print(f"no videos ({', '.join(sorted(VIDEO_EXTENSIONS))}) in {path}")
        return

    device = get_device()
    model, cfg, _ = load_run(run_dir, device)
    classes = cfg["classes"]
    num_frames, size = sampling_of(cfg)
    transforms = {used: build_transform(cfg["model"], train=False, full_frame=used == "full")
                  for used in ("crop", "full")}
    out_dir = RESULTS_DIR / cfg["model"] / f"t{num_frames}" / run_dir.name / area  # sorted by network and frames
    if out_dir.exists():  # results of a previous prediction run with the same mode are replaced
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    print(f"\n{run_dir.name}: {len(videos)} video(s), {num_frames} frames, {FRAME_AREAS[area]}")
    rows = []
    for video in videos:
        name = video.relative_to(path).as_posix() if path.is_dir() else video.name
        try:
            frames, used = read_frames(video, num_frames, size, area)
        except RuntimeError as err:
            print(f"\n{name}: skipped, {err}")
            continue
        probs = predict_video(model, frames, transforms[used], device)
        top = probs.argsort()[::-1][:TOP_K]
        truth = true_class(video, classes)
        verdict = "" if truth is None else ("  correct" if classes[top[0]] == truth else f"  WRONG, true: {truth}")

        print(f"\n{name}  ({'whole frame' if used == 'full' else 'square crop'}){verdict}")
        for rank, i in enumerate(top, 1):
            print(f"  {rank}. {classes[i]:<18} {probs[i]:6.1%}")
        title = f"{video.name}  |  {run_dir.name}  |  {used}" + (f"\ntrue: {truth}" if truth else "")
        save_prediction_image(frames, probs, classes, title, out_dir / f"{video.stem}.png")
        rows.append([name, truth or "", used] + [x for i in top for x in (classes[i], f"{probs[i]:.4f}")]
                    + ["" if truth is None else int(classes[top[0]] == truth)])

    if not rows:
        return
    with open(out_dir / "predictions.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["video", "true", "frame_area"]
                        + [x for k in range(1, TOP_K + 1) for x in (f"top{k}", f"prob{k}")] + ["correct"])
        writer.writerows(rows)

    metrics = evaluate_predictions(out_dir, classes, f"{run_dir.name} | custom set | {area}")
    if metrics:
        n = metrics["num_samples"]
        print(f"\naccuracy on {n} labeled videos: top-1 {metrics['top1_correct']}/{n} = {metrics['accuracy']:.1%}, "
              f"top-3 {metrics['top3_correct']}/{n} = {metrics['top3_accuracy']:.1%}, F1 macro {metrics['f1_macro']:.3f}")
    print(f"images, predictions.csv{', metrics, report, confusion matrix' if metrics else ''} -> {out_dir}")


def evaluate_predictions(out_dir: Path, classes: list[str], title: str) -> dict | None:
    """Metrics of the labeled videos in <out_dir>/predictions.csv, saved next to it.

    Writes summary.json (top-1 / top-3 accuracy), metrics.json (accuracy, F1), classification_report.txt and
    confusion_matrix.csv/.png. Only classes that occur as true or predicted labels are shown and averaged:
    the custom set does not contain every trained class. None if no video has a true label.
    """
    with open(out_dir / "predictions.csv", newline="") as f:
        labeled = [r for r in csv.DictReader(f) if r["true"]]
    if not labeled:
        return None
    y_true = np.array([classes.index(r["true"]) for r in labeled])
    y_pred = np.array([classes.index(r["top1"]) for r in labeled])
    top3 = sum(r["true"] in (r["top1"], r["top2"], r["top3"]) for r in labeled)
    extra = {"top1_correct": int((y_true == y_pred).sum()), "top3_correct": top3, "top3_accuracy": top3 / len(labeled)}
    (out_dir / "summary.json").write_text(json.dumps(
        {"videos": len(labeled), "top1_correct": extra["top1_correct"], "top1_accuracy": extra["top1_correct"] / len(labeled),
         "top3_correct": top3, "top3_accuracy": top3 / len(labeled)}, indent=2))
    labels = sorted(set(y_true) | set(y_pred))
    return evaluate_labels(y_true, y_pred, classes, out_dir, title, labels=labels, extra=extra)


if __name__ == "__main__":
    main()
