"""Evaluate a trained run on test (or val) again from its saved checkpoint.

    python scripts/evaluate.py

The run and the split part are chosen by number. The model is rebuilt from the metadata stored in
best.pt and run_config.json, results go to runs/<run>/eval_<part>/: metrics.json,
classification_report.txt, confusion_matrix.csv/.png.
"""

import os

# must be set before NumPy is imported, see scripts/train.py
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import json
from pathlib import Path

from torch.utils.data import DataLoader

from cli import choose
from dataset import VideoDataset
from models import build_model, build_transform
from training import evaluate, get_device, load_checkpoint, predict

ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = ROOT / "runs"
EVAL_BATCH = 8


def list_runs() -> list[Path]:
    """Run folders that contain a finished checkpoint, newest first."""
    runs = [p for p in RUNS_DIR.iterdir() if (p / "best.pt").exists() and (p / "run_config.json").exists()] \
        if RUNS_DIR.exists() else []
    return sorted(runs, key=lambda p: (p / "best.pt").stat().st_mtime, reverse=True)


def run_label(run_dir: Path) -> str:
    metrics = run_dir / "metrics.json"
    if not metrics.exists():
        return run_dir.name
    m = json.loads(metrics.read_text())
    return f"{run_dir.name:<32} test acc {m['accuracy']:.4f}  F1 macro {m['f1_macro']:.4f}"


def choose_run(title: str) -> Path | None:
    """Numbered list of trained runs; None if there are none."""
    runs = list_runs()
    if not runs:
        print("no trained runs in runs/, train a model first")
        return None
    labels = [run_label(r) for r in runs]
    return runs[labels.index(choose(title, labels))]


def load_run(run_dir: Path, device) -> tuple:
    """(model in eval mode on device, run_config, checkpoint metadata) of a trained run."""
    cfg = json.loads((run_dir / "run_config.json").read_text())
    # pretrained=False: all weights come from the checkpoint, no ImageNet download is needed
    model = build_model(cfg["model"], len(cfg["classes"]), pretrained=False, **cfg["model_kwargs"])
    ckpt = load_checkpoint(run_dir / "best.pt", model, device)
    return model.to(device).eval(), cfg, ckpt


def evaluate_run(run_dir: Path, part: str) -> dict:
    device = get_device()
    model, cfg, ckpt = load_run(run_dir, device)

    mode = "frame" if cfg["model"] == "frame_cnn" else "clip"
    ds = VideoDataset(cfg["cache_dir"], cfg["split"], part, build_transform(cfg["model"], train=False), mode)
    if ds.classes != cfg["classes"]:
        raise ValueError(f"Classes of the split differ from the ones the model was trained on: {cfg['split']}")
    loader = DataLoader(ds, EVAL_BATCH, num_workers=0, pin_memory=True)

    print(f"\n{run_dir.name}: {cfg['model']} {cfg['model_kwargs']}, best epoch {ckpt['epoch']}, {part} {len(ds)} clips")
    out_dir = run_dir / f"eval_{part}"
    metrics = evaluate(predict(model, loader, device, desc=part), cfg["classes"], out_dir, f"{run_dir.name} ({part})")
    print(f"{part}  acc {metrics['accuracy']:.4f}  F1 macro {metrics['f1_macro']:.4f}  -> {out_dir}")
    return metrics


def main():
    try:
        run_dir = choose_run("Run to evaluate:")
        if run_dir is None:
            return
        part = choose("Split part:", ["test", "val"])
    except (EOFError, KeyboardInterrupt):
        print("\ncancelled")
        return
    evaluate_run(run_dir, part)


if __name__ == "__main__":
    main()
