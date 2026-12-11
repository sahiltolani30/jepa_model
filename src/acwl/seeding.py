"""Reproducible seeding utilities across Python, NumPy, and optional PyTorch."""

from __future__ import annotations

import os
import random
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SeedState:
    """Record of applied seed values for experiment metadata."""

    seed: int
    python_hash_seed: str | None
    torch_seeded: bool


def seed_everything(seed: int) -> SeedState:
    """Seed Python RNG, NumPy legacy RNG, and PyTorch (if installed)."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError(f"seed must be an int, got {type(seed).__name__}")
    if seed < 0:
        raise ValueError(f"seed must be >= 0, got {seed}")

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    torch_seeded = False
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError:
        torch = None

    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch_seeded = True

    return SeedState(
        seed=seed,
        python_hash_seed=os.environ.get("PYTHONHASHSEED"),
        torch_seeded=torch_seeded,
    )
