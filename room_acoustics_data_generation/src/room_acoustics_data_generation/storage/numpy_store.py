"""Simple NumPy storage for tiny debug artifacts."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

import numpy as np


def write_npz(path: str | Path, arrays: Mapping[str, np.ndarray], overwrite: bool = False) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.exists() and not overwrite:
        raise FileExistsError(p)
    np.savez_compressed(p, **arrays)
    return p


def read_npz(path: str | Path) -> dict:
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}
