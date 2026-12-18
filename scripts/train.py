"""Train a model on a split, keep the best epoch (lowest val loss), evaluate it on test.

    python scripts/train.py

The run is configured interactively: options are chosen by number, Enter keeps the default [in brackets].
Results go to runs/<run-name>/: best.pt, history.json, learning_curves.png, run_config.json,
metrics.json, classification_report.txt, confusion_matrix.csv/.png (test set).
"""

import os

# must be set before NumPy is imported: each DataLoader worker then allocates one BLAS thread, not one per core
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import json
import shutil
from pathlib import Path

from torch.utils.data import DataLoader

from cli import ask_value, choose
from dataset import VideoDataset, read_split
from dataset.cache import class_info
from models import INPUT, build_model, build_transform
from training import (TrainConfig, evaluate, fit, get_device, load_checkpoint, plot_learning_curves, predict,
                      set_seed)

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
DEFAULT_SPLIT = "split1_14cls.json"
DEFAULT_FRAMES = 16
WORKERS = 4      # train loader workers, val/test run in the main process
# Long clips make every batch large (8 clips x 64 frames x 3 x 224 x 224 float32 = ~620 MB), and each worker keeps
# prefetched batches in RAM: from this many frames on, fewer workers and a shorter prefetch queue are used.
LONG_CLIP_FRAMES = 32
LONG_CLIP_WORKERS = 2
LONG_CLIP_PREFETCH = 1
EVAL_BATCH = 8   # evaluation always takes whole clips
SEED = 42      # default, can be changed in the custom training settings

MODELS = ["frame_cnn", "cnn_lstm", "r3d"]
DEFAULT_BATCH = {"frame_cnn": 32, "cnn_lstm": 8, "r3d": 8}


# ---------------- Run configuration ----------------

def list_splits() -> list[tuple[Path, list[str]]]:
    """(split file, its classes) for every split in data/splits/."""
    return [(p, read_split(p)["classes"]) for p in sorted((DATA_DIR / "splits").glob("*.json"))]


def list_caches(classes: list[str]) -> list[tuple[Path, int, int]]:
    """(cache dir, frames per clip, frame size) of every cache in data/ that holds all given classes."""
    caches = []
    for d in sorted(DATA_DIR.glob("cache_*")):
        infos = [class_info(d, cls) for cls in classes]
        if all(infos):
            caches.append((d, infos[0]["num_frames"], infos[0]["size"]))
    return sorted(caches, key=lambda c: c[1])


def ask_data() -> tuple[Path, list[str], Path, int]:
    """Split, its classes, cache and frames per clip, chosen by number."""
    splits = list_splits()
    labels = [f"{p.name} ({len(c)} classes)" for p, c in splits]
    default = next((i for i, (p, _) in enumerate(splits, 1) if p.name == DEFAULT_SPLIT), 1)
    split, classes = splits[labels.index(choose("Split:", labels, default))]

    caches = list_caches(classes)
    if not caches:
        raise SystemExit(f"no cache in {DATA_DIR} holds all classes of {split.name}, run prepare_dataset.py first")
    labels = [f"{t} frames, {s}x{s} ({d.name})" for d, t, s in caches]
    default = next((i for i, (_, t, _) in enumerate(caches, 1) if t == DEFAULT_FRAMES), 1)
    cache_dir, num_frames, _ = caches[labels.index(choose("Frames per clip:", labels, default))]
    return split, classes, cache_dir, num_frames


def ask_config() -> dict:
    model = choose("Model:", MODELS)
    split, classes, cache_dir, num_frames = ask_data()
    backbone = "r3d_18" if model == "r3d" else "ResNet18"
    trainable = choose(f"Trainable part of {backbone}:", ["none", "layer4", "all"], default=2)

    kwargs = {"trainable": trainable, "dropout": 0.3}
    if model == "cnn_lstm":
        kwargs["rnn"] = choose("Recurrent layer:", ["lstm", "gru"])
        kwargs["pooling"] = choose("Sequence summary for the classifier:", ["last", "mean"])
        kwargs.update(hidden=256, layers=1)

    train = {"epochs": 20, "batch_size": DEFAULT_BATCH[model], "lr": 1e-4, "weight_decay": 1e-4,
             "grad_clip": 1.0, "patience": 10, "lr_schedule": "cosine"}
    seed = SEED
    defaults = (f"defaults: {train['epochs']} epochs, batch {train['batch_size']}, "
                f"lr {train['lr']:g} {train['lr_schedule']}, patience {train['patience']}, seed {seed}")
    if choose("Training settings:", [defaults, "custom"]) == "custom":
        print()
        train["epochs"] = ask_value("Epochs", train["epochs"], int, lambda v: v > 0, "integer > 0")
        train["batch_size"] = ask_value("Batch size", train["batch_size"], int, lambda v: v > 0, "integer > 0")
        train["lr"] = ask_value("Learning rate", train["lr"], float, lambda v: v > 0, "e.g. 1e-4")
        train["lr_schedule"] = choose("Learning-rate schedule:",
                                      ["cosine (decays to ~0 at the last epoch)", "constant (no decay)"]).split()[0]
        print()
        train["patience"] = ask_value("Early stopping patience (0 = off)", train["patience"], int,
                                      lambda v: v >= 0, "integer >= 0")
        seed = ask_value("Seed", seed, int, lambda v: v >= 0, "integer >= 0")

    parts = ([model, trainable] + ([kwargs["rnn"], kwargs["pooling"]] if model == "cnn_lstm" else [])
             + [f"t{num_frames}", f"{len(classes)}cls", f"s{seed}"])
    run_name = ask_value("\nRun name", "_".join(parts), str, lambda v: v and not set(v) & set('\\/:*?"<>|'),
                         "no \\ / : * ? \" < > |")
    return {"model": model, "model_kwargs": kwargs, "train": train, "seed": seed, "run_name": run_name,
            "split": split, "cache_dir": cache_dir, "num_frames": num_frames}


def resolve_out_dir(run_name: str) -> tuple[Path | None, bool]:
    """(runs/<run_name>, overwrite) asking what to do if it already holds results. None means cancel.

    Nothing is deleted here: the old run is removed only after the final confirmation.
    """
    while True:
        out_dir = ROOT / "runs" / run_name
        if not (out_dir.exists() and any(out_dir.iterdir())):
            return out_dir, False
        action = choose(f"runs/{run_name} already exists:", ["enter another name", "overwrite", "cancel"])
        if action == "cancel":
            return None, False
        if action == "overwrite":
            return out_dir, True
        run_name = ask_value("Run name", run_name + "_2", str, lambda v: bool(v))


def print_summary(cfg: dict, out_dir: Path, overwrite: bool):
    print("\n" + "-" * 50)
    print(f"model      {cfg['model']}  {cfg['model_kwargs']}")
    print(f"training   {cfg['train']}")
    print(f"data       {cfg['split'].name}, {cfg['num_frames']} frames ({cfg['cache_dir'].name}), "
          f"image {INPUT[cfg['model']][0]}, seed {cfg['seed']}")
    print(f"output     {out_dir}{'  (existing results will be DELETED)' if overwrite else ''}")
    print("-" * 50)


# ---------------- Training ----------------

def run(cfg: dict, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    set_seed(cfg["seed"])
    device = get_device()
    model_name, kwargs, train = cfg["model"], cfg["model_kwargs"], cfg["train"]

    mode = "frame" if model_name == "frame_cnn" else "clip"
    eval_tf = build_transform(model_name, train=False)
    image_size = INPUT[model_name][0]
    cache_dir, split = cfg["cache_dir"], cfg["split"]
    train_ds = VideoDataset(cache_dir, split, "train", build_transform(model_name, train=True), mode)
    val_ds = VideoDataset(cache_dir, split, "val", eval_tf, mode)
    test_ds = VideoDataset(cache_dir, split, "test", eval_tf, mode)
    classes = train_ds.classes

    long_clips = cfg["num_frames"] >= LONG_CLIP_FRAMES and mode == "clip"
    workers = LONG_CLIP_WORKERS if long_clips else WORKERS
    prefetch = LONG_CLIP_PREFETCH if long_clips else 2
    train_loader = DataLoader(train_ds, train["batch_size"], shuffle=True, drop_last=True, num_workers=workers,
                              prefetch_factor=prefetch if workers > 0 else None, pin_memory=True,
                              persistent_workers=workers > 0)
    val_loader = DataLoader(val_ds, EVAL_BATCH, num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_ds, EVAL_BATCH, num_workers=0, pin_memory=True)

    model = build_model(model_name, len(classes), **kwargs)
    config = TrainConfig(epochs=train["epochs"], lr=train["lr"], weight_decay=train["weight_decay"],
                         grad_clip=train["grad_clip"], patience=train["patience"] or None,
                         lr_schedule=train["lr_schedule"])

    run_config = {
        "run_name": out_dir.name, "model": model_name, "model_kwargs": kwargs, "train": train,
        "classes": classes, "split": str(split), "cache_dir": str(cache_dir), "num_frames": cfg["num_frames"],
        "loader_workers": workers, "loader_prefetch": prefetch,
        "image_size": image_size,
        "seed": cfg["seed"], "device": str(device),
        "num_train": len(train_ds), "num_val": len(val_ds), "num_test": len(test_ds),
    }
    (out_dir / "run_config.json").write_text(json.dumps(run_config, indent=2))
    print(f"\ndevice {device}  train {len(train_ds)}  val {len(val_ds)}  test {len(test_ds)}  classes {len(classes)}")

    history = fit(model, train_loader, val_loader, out_dir, config, device,
                  extra_checkpoint={"model_name": model_name, "model_kwargs": kwargs, "classes": classes,
                                    "image_size": image_size})
    plot_learning_curves(history, out_dir / "learning_curves.png", out_dir.name)

    ckpt = load_checkpoint(out_dir / "best.pt", model, device)
    metrics = evaluate(predict(model, test_loader, device, desc="test"), classes, out_dir, out_dir.name)
    print(f"best epoch {ckpt['epoch']}  val loss {ckpt['val_loss']:.4f}  val acc {ckpt['val_acc']:.4f}")
    print(f"test  acc {metrics['accuracy']:.4f}  F1 macro {metrics['f1_macro']:.4f}  -> {out_dir}")


def main():
    try:
        cfg = ask_config()
        out_dir, overwrite = resolve_out_dir(cfg["run_name"])
        if out_dir is None:
            print("cancelled")
            return
        print_summary(cfg, out_dir, overwrite)
        if choose("Start training?", ["start", "cancel"]) == "cancel":
            print("cancelled")
            return
    except (EOFError, KeyboardInterrupt):  # Ctrl+C / closed input while answering
        print("\ncancelled")
        return
    if overwrite:
        shutil.rmtree(out_dir)
    run(cfg, out_dir)


if __name__ == "__main__":
    main()
