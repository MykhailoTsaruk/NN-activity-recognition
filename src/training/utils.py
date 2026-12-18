"""Seed, device and checkpoint helpers."""

import random
from pathlib import Path

import numpy as np
import torch


def set_seed(seed: int):
    """Seed Python, NumPy and PyTorch. GPU kernels (cuDNN) may still be slightly nondeterministic."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def save_checkpoint(path: Path, model: torch.nn.Module, **extra):
    """Save model weights together with any metadata (epoch, metrics, model config)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), **extra}, path)


def load_checkpoint(path: Path, model: torch.nn.Module, device: torch.device | str = "cpu") -> dict:
    """Load weights into the model, return the rest of the checkpoint."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt.pop("model"))
    return ckpt
