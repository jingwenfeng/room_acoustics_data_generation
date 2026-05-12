"""Finite-value and energy checks."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import h5py
import numpy as np


def check_finite_and_energy(path: str | Path, max_rows: int | None = None) -> Dict[str, object]:
    result: Dict[str, object] = {"path": str(path), "passed": True, "checks": {}}
    with h5py.File(path, "r") as h5:
        checks = result["checks"]
        assert isinstance(checks, dict)
        for name, ds in h5.items():
            if not isinstance(ds, h5py.Dataset) or ds.dtype.kind in {"S", "U", "O"}:
                continue
            arr = ds[: max_rows] if max_rows is not None and ds.ndim > 0 else ds[:]
            finite_ok = bool(np.all(np.isfinite(arr)))
            checks[f"{name}_finite"] = {"passed": finite_ok}
            result["passed"] = bool(result["passed"] and finite_ok)
        for rir_name in ["rirs", "rir_fullband", "rirs_augmented", "rirs_clean"]:
            if rir_name in h5:
                arr = h5[rir_name][: max_rows] if max_rows else h5[rir_name][:]
                energy = np.sum(arr.astype(float) ** 2, axis=-1)
                ok = bool(np.all(energy > 0.0))
                checks[f"{rir_name}_nonzero_energy"] = {
                    "passed": ok,
                    "min_energy": float(np.min(energy)) if energy.size else None,
                }
                result["passed"] = bool(result["passed"] and ok)
    return result
