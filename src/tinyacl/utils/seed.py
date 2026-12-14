"""Deterministic seeding and hardware device selection helpers."""

from __future__ import annotations

import os
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device(prefer: str = "auto") -> torch.device:
    """Select CUDA (e.g., RTX 5070 Ti) when available, otherwise CPU."""
    if prefer == "cpu":
        return torch.device("cpu")
    if prefer == "cuda" or (prefer == "auto" and torch.cuda.is_available()):
        return torch.device("cuda")
    return torch.device("cpu")


def create_run_dir(results_root: str | Path, exp_id: str, tag: str = "") -> Path:
    """Create a non-overwriting run directory under results/<exp_id>/<timestamp>_<tag>/."""
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = f"_{tag}" if tag else ""
    run_dir = Path(results_root) / exp_id / f"{ts}{suffix}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir
