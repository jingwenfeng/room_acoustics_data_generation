"""Train/validation/test split checks."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Mapping

import h5py
import numpy as np


def _decode(arr):
    return np.array([x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in arr])


def check_splits(path: str | Path, split_ratio: Mapping[str, float] | None = None, tolerance: int = 1) -> Dict[str, object]:
    split_ratio = split_ratio or {"train": 0.7, "validation": 0.2, "test": 0.1}
    result: Dict[str, object] = {"path": str(path), "passed": True, "counts": {}, "expected": {}}
    with h5py.File(path, "r") as h5:
        if "split" not in h5:
            result["passed"] = True
            result["message"] = "No split dataset present; skipped."
            return result
        split = _decode(h5["split"][:])
        n = len(split)
        counts = {name: int(np.sum(split == name)) for name in split_ratio}
        expected = {name: int(round(n * ratio)) for name, ratio in split_ratio.items()}
        # Adjust train expectation to absorb rounding remainder.
        if "train" in expected:
            expected["train"] += n - sum(expected.values())
        ok = all(abs(counts.get(name, 0) - exp) <= tolerance for name, exp in expected.items())
        result.update({"passed": bool(ok), "counts": counts, "expected": expected})
    return result
