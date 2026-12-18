"""Per-clip report of a trained run on the UCF101 test set.

    python scripts/report_ucf101_test.py

All test clips of the run's own split and cache are evaluated, for every class the run was trained on
(14 classes including Basketball and BasketballDunk, or 12 classes for the `_12cls` runs of the
frame-count experiment). Results go to ucf101_test_results/<run>/:
    <Class>/<clip>.png      8 of the sampled frames, the true class and the top-3 probabilities
    predictions.csv         every clip with its true class and top-3 predictions
    summary.json, metrics.json, classification_report.txt, confusion_matrix.csv/.png, metrics.png
                            computed over the whole set, as for the custom video set
The frames come from the training cache, which already holds the center square crop, so the input is
exactly the one of the test evaluation at the end of training.
"""

import os

# must be set before NumPy is imported, see scripts/train.py
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import csv
import re
import shutil
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from cli import choose
from dataset import SplitPart, read_split
from dataset.cache import class_info
from evaluate import choose_run, list_runs, load_run
from models import build_transform
from predict import TOP_K, evaluate_predictions, predict_video, save_prediction_image
from training import get_device

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "ucf101_test_results"
FINAL_RUN = re.compile(r"_s\d+$")  # final runs carry the seed in their name


def report_run(run_dir: Path) -> dict:
    device = get_device()
    model, cfg, _ = load_run(run_dir, device)
    classes = cfg["classes"]
    report_classes = classes  # every trained class, basketball included for the 14-class runs

    split = read_split(cfg["split"])
    part = SplitPart(cfg["cache_dir"], split, "test")
    names = {cls: [v["name"] for v in class_info(cfg["cache_dir"], cls)["videos"]] for cls in report_classes}
    keep = [i for i, (cls, _) in enumerate(part.items) if cls in report_classes]
    transform = build_transform(cfg["model"], train=False)

    out_dir = RESULTS_DIR / run_dir.name
    if out_dir.exists():  # a previous report of the same run is replaced
        shutil.rmtree(out_dir)
    for cls in report_classes:
        (out_dir / cls).mkdir(parents=True)

    rows = []
    for i in tqdm(keep, desc=run_dir.name):
        clip, label = part[i]
        cls, idx = part.items[i]
        probs = predict_video(model, clip, transform, device)
        top = probs.argsort()[::-1][:TOP_K]
        name = names[cls][idx]
        title = f"{name}  |  {run_dir.name}  |  UCF101 test\ntrue: {cls}"
        save_prediction_image(clip, probs, classes, title, out_dir / cls / f"{name}.png")
        rows.append([f"{cls}/{name}", cls, "crop"] + [x for j in top for x in (classes[j], f"{probs[j]:.4f}")]
                    + [int(classes[top[0]] == cls)])

    with open(out_dir / "predictions.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["video", "true", "frame_area"]
                        + [x for k in range(1, TOP_K + 1) for x in (f"top{k}", f"prob{k}")] + ["correct"])
        writer.writerows(rows)
    title = f"{run_dir.name} | UCF101 test, {len(report_classes)} classes"
    metrics = evaluate_predictions(out_dir, classes, title)
    print(f"{run_dir.name}: {len(rows)} clips, acc {metrics['accuracy']:.4f}, F1 macro {metrics['f1_macro']:.4f} "
          f"-> {out_dir}")
    return metrics


def main():
    try:
        what = choose("UCF101 test report (all test clips of the classes each run was trained on):",
                      ["one run", "all final runs (name ends with _s<seed>) without a report yet"])
        if what == "one run":
            run_dir = choose_run("Run:")
            runs = [run_dir] if run_dir else []
        else:
            # metrics.json in the run folder is written at the very end of training, so runs that are
            # still training (best.pt already exists after the first epoch) are skipped
            runs = [r for r in list_runs() if FINAL_RUN.search(r.name) and (r / "metrics.json").exists()
                    and not (RESULTS_DIR / r.name / "metrics.json").exists()]
            print(f"\n{len(runs)} run(s): {', '.join(r.name for r in runs) or '-'}")
    except (EOFError, KeyboardInterrupt):
        print("\ncancelled")
        return
    with torch.no_grad():
        for run_dir in runs:
            report_run(run_dir)


if __name__ == "__main__":
    main()
