"""Inference over a DataLoader and evaluation: accuracy, F1, confusion matrix, per-class report."""

import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no GUI, figures are only saved to files
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from tqdm import tqdm


@dataclass
class Predictions:
    y_true: np.ndarray  # (N,) true labels
    y_pred: np.ndarray  # (N,) predicted labels
    probs: np.ndarray   # (N, C) softmax probabilities
    loss: float         # mean cross-entropy

    @property
    def accuracy(self) -> float:
        return float((self.y_true == self.y_pred).mean())


@torch.no_grad()
def predict(model: torch.nn.Module, loader, device, desc: str = "eval") -> Predictions:
    model.eval()
    labels, probs, loss_sum = [], [], 0.0
    for x, y in tqdm(loader, desc=desc, leave=False):
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        logits = model(x)
        loss_sum += F.cross_entropy(logits, y, reduction="sum").item()
        probs.append(logits.softmax(-1).cpu())
        labels.append(y.cpu())
    y_true, probs = torch.cat(labels).numpy(), torch.cat(probs).numpy()
    return Predictions(y_true, probs.argmax(1), probs, loss_sum / len(y_true))


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, classes: list[str], labels: list[int] | None = None) -> dict:
    """labels: class indices to evaluate, default all classes."""
    labels = list(range(len(classes))) if labels is None else labels
    per_class_f1 = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)),
        "f1_per_class": {classes[i]: float(f) for i, f in zip(labels, per_class_f1)},
        "num_samples": int(len(y_true)),
    }


def plot_confusion_matrix(cm: np.ndarray, classes: list[str], path: Path, title: str = ""):
    """Rows: true class, columns: predicted. Color = share of the true class, text = clip count."""
    share = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    size = max(6.0, 0.55 * len(classes) + 2)
    fig, ax = plt.subplots(figsize=(size, size))
    im = ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(classes)):
        for j in range(len(classes)):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                        color="white" if share[i, j] > 0.5 else "black")
    ax.set_xticks(range(len(classes)), classes, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(classes)), classes, fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="share of true class")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_metrics_table(cm: np.ndarray, classes: list[str], metrics: dict, path: Path, title: str = ""):
    """Numeric results as an image: overall metrics and per-class precision / recall / F1 / support.

    Per-class values are derived from the confusion matrix (rows: true, columns: predicted), so the image
    can also be produced later from a saved confusion_matrix.csv. F1 cells are colored from red (0) to green (1).
    """
    tp = np.diag(cm).astype(float)
    support, predicted = cm.sum(1), cm.sum(0)
    precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0)
    recall = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros_like(tp), where=precision + recall > 0)

    overall = [("Accuracy", metrics["accuracy"]), ("F1 macro", metrics["f1_macro"]),
               ("F1 weighted", metrics["f1_weighted"])]
    if "top3_accuracy" in metrics:
        overall.append(("Top-3 accuracy", metrics["top3_accuracy"]))
    overall.append(("Samples", metrics["num_samples"]))

    # layout in inches: title, overall table (2 rows), gap, class table (header + classes + macro avg)
    row_h, title_h, gap, margin = 0.27, 0.5, 0.3, 0.15
    class_rows = len(classes) + 2
    height = title_h + 2 * row_h + gap + class_rows * row_h + margin
    fig = plt.figure(figsize=(7.2, height))
    fig.suptitle(title, fontsize=11, y=1 - 0.12 / height)

    ax = fig.add_axes([0.04, 1 - (title_h + 2 * row_h) / height, 0.92, 2 * row_h / height])
    ax.axis("off")
    cells = [[f"{v:.4f}" if isinstance(v, float) else str(v) for _, v in overall]]
    t = ax.table(cellText=cells, colLabels=[k for k, _ in overall], cellLoc="center", bbox=[0, 0, 1, 1])
    t.auto_set_font_size(False)
    t.set_fontsize(9.5)
    for (r, _), cell in t.get_celld().items():
        cell.set_edgecolor("#B8C2CC")
        if r == 0:
            cell.set_facecolor("#E8EEF4")
            cell.set_text_props(weight="bold")

    ax = fig.add_axes([0.04, margin / height, 0.92, class_rows * row_h / height])
    ax.axis("off")
    body = [[cls, f"{p:.3f}", f"{r:.3f}", f"{f:.3f}", str(int(s))]
            for cls, p, r, f, s in zip(classes, precision, recall, f1, support)]
    body.append(["macro avg", f"{precision.mean():.3f}", f"{recall.mean():.3f}", f"{metrics['f1_macro']:.3f}",
                 str(int(support.sum()))])
    t = ax.table(cellText=body, colLabels=["Class", "Precision", "Recall", "F1", "Support"],
                 colWidths=[0.34, 0.165, 0.165, 0.165, 0.165], cellLoc="center", bbox=[0, 0, 1, 1])
    t.auto_set_font_size(False)
    t.set_fontsize(9)
    cmap = plt.get_cmap("RdYlGn")
    for (r, c), cell in t.get_celld().items():
        cell.set_edgecolor("#B8C2CC")
        if r == 0 or r == len(body):
            cell.set_facecolor("#E8EEF4")
            cell.set_text_props(weight="bold")
        elif c == 3:
            cell.set_facecolor(cmap(0.15 + 0.7 * f1[r - 1]))
        if c == 0 and r > 0:
            cell.set_text_props(ha="left")
            cell.PAD = 0.04
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_learning_curves(history: list[dict], path: Path, title: str = ""):
    """Loss and accuracy of train and val per epoch, the best epoch (lowest val loss) is marked."""
    epochs = [h["epoch"] for h in history]
    best = min(history, key=lambda h: (h["val_loss"], -h["val_acc"]))["epoch"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, key, name in ((axes[0], "loss", "Loss"), (axes[1], "acc", "Accuracy")):
        ax.plot(epochs, [h[f"train_{key}"] for h in history], marker="o", ms=3, label="train")
        ax.plot(epochs, [h[f"val_{key}"] for h in history], marker="o", ms=3, label="val")
        ax.axvline(best, color="gray", ls="--", lw=1, label=f"best epoch {best}")
        ax.set_xlabel("Epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_title(name)
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def evaluate(preds: Predictions, classes: list[str], out_dir: Path, title: str = "") -> dict:
    """Save metrics.json, classification_report.txt, confusion_matrix.csv/.png and metrics.png into out_dir."""
    return evaluate_labels(preds.y_true, preds.y_pred, classes, out_dir, title, extra={"loss": preds.loss})


def evaluate_labels(y_true: np.ndarray, y_pred: np.ndarray, classes: list[str], out_dir: Path, title: str = "",
                    labels: list[int] | None = None, extra: dict | None = None) -> dict:
    """Same outputs as evaluate() from labels only (no probabilities needed).

    labels: class indices shown and evaluated, default all classes. For a set that contains only some
    classes, pass the classes that occur as true or predicted labels: a class that is predicted but never
    true then still counts in F1 macro (with F1 0), so wrong predictions into it are penalized.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    labels = list(range(len(classes))) if labels is None else labels
    names = [classes[i] for i in labels]
    metrics = {**compute_metrics(y_true, y_pred, classes, labels), **(extra or {})}
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    report = classification_report(y_true, y_pred, labels=labels, target_names=names, digits=4, zero_division=0)
    (out_dir / "classification_report.txt").write_text(report)

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    np.savetxt(out_dir / "confusion_matrix.csv", cm, fmt="%d", delimiter=",", header=",".join(names))
    plot_confusion_matrix(cm, names, out_dir / "confusion_matrix.png",
                          f"{title}  acc={metrics['accuracy']:.3f}  F1 macro={metrics['f1_macro']:.3f}")
    plot_metrics_table(cm, names, metrics, out_dir / "metrics.png", title)
    return metrics
