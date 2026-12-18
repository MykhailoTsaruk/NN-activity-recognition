"""Training loop shared by all models: AdamW, cosine or constant LR, best-on-val checkpoint, early stopping."""

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn as nn
from tqdm import tqdm

from training.metrics import predict
from training.utils import save_checkpoint


@dataclass
class TrainConfig:
    epochs: int = 20
    lr: float = 1e-4
    weight_decay: float = 1e-4
    grad_clip: float | None = 1.0  # max gradient norm, None disables clipping
    patience: int | None = 5       # epochs without val improvement before stopping, None disables
    lr_schedule: str = "cosine"    # "cosine": decays to ~0 at the last epoch, "constant": no decay

    def __post_init__(self):
        if self.lr_schedule not in LR_SCHEDULES:
            raise ValueError(f"Unknown lr_schedule={self.lr_schedule}, expected one of {LR_SCHEDULES}")


LR_SCHEDULES = ("cosine", "constant")


def is_better(loss: float, acc: float, best_loss: float, best_acc: float) -> bool:
    """Best epoch = lowest val loss.

    Val accuracy on 224 clips moves in steps of one clip (0.45%) and its maximum over many epochs
    is mostly a lucky peak; val loss uses the full predicted probabilities and is much less noisy.
    Higher accuracy only breaks an exact tie of the loss.
    """
    return loss < best_loss or (loss == best_loss and acc > best_acc)


def train_one_epoch(model, loader, optimizer, criterion, device, grad_clip) -> tuple[float, float]:
    model.train()
    loss_sum, correct, total = 0.0, 0, 0
    for x, y in tqdm(loader, desc="train", leave=False):
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        if grad_clip is not None:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        loss_sum += loss.item() * y.size(0)
        correct += (logits.argmax(1) == y).sum().item()
        total += y.size(0)
    return loss_sum / total, correct / total


def fit(model: nn.Module, train_loader, val_loader, out_dir: Path, config: TrainConfig, device,
        extra_checkpoint: dict | None = None) -> list[dict]:
    """Train the model, keep the best epoch (lowest val loss) in <out_dir>/best.pt.

    <out_dir>/history.json is rewritten after every epoch, so the curves can be inspected during training.
    extra_checkpoint: metadata stored next to the weights (model name, its arguments, classes, ...).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.to(device)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=config.lr, weight_decay=config.weight_decay)
    scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs)
                 if config.lr_schedule == "cosine" else None)
    criterion = nn.CrossEntropyLoss()

    history, best_acc, best_loss, best_epoch = [], -1.0, float("inf"), 0
    for epoch in range(1, config.epochs + 1):
        start = time.time()
        lr = optimizer.param_groups[0]["lr"]
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, device, config.grad_clip)
        val = predict(model, val_loader, device, desc="val")
        if scheduler is not None:
            scheduler.step()

        improved = is_better(val.loss, val.accuracy, best_loss, best_acc)
        if improved:
            best_loss, best_acc, best_epoch = val.loss, val.accuracy, epoch
            save_checkpoint(out_dir / "best.pt", model, epoch=epoch, val_acc=val.accuracy, val_loss=val.loss,
                            train_config=asdict(config), **(extra_checkpoint or {}))

        history.append({"epoch": epoch, "lr": lr, "train_loss": train_loss, "train_acc": train_acc,
                        "val_loss": val.loss, "val_acc": val.accuracy, "time_s": time.time() - start})
        (out_dir / "history.json").write_text(json.dumps(history, indent=2))
        print(f"epoch {epoch:3d}/{config.epochs} | lr {lr:.2e} | "
              f"train loss {train_loss:.4f} acc {train_acc:.4f} | "
              f"val loss {val.loss:.4f} acc {val.accuracy:.4f} | "
              f"{time.time() - start:4.0f}s{' | *best' if improved else ''}")

        if config.patience is not None and epoch - best_epoch >= config.patience:
            print(f"early stopping: val loss has not improved for {config.patience} epochs, best epoch {best_epoch}")
            break
    return history
