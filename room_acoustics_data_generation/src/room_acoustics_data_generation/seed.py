"""Deterministic seeding helpers."""

from __future__ import annotations

import os
import random
from typing import Optional

import numpy as np


def set_global_seed(seed: int, deterministic_torch: bool = True) -> np.random.Generator:
    """Seed Python, NumPy, and PyTorch if installed; return a NumPy Generator."""
    seed = int(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch  # type: ignore

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if deterministic_torch:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except Exception:
        pass
    return np.random.default_rng(seed)


def make_rng(seed: Optional[int] = None) -> np.random.Generator:
    return np.random.default_rng(seed)


def split_rng(seed: int, stream: int) -> np.random.Generator:
    seq = np.random.SeedSequence([int(seed), int(stream)])
    return np.random.default_rng(seq)
