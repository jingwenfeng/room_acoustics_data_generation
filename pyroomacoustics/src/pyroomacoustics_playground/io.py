from __future__ import annotations

from pathlib import Path

import h5py
import pandas as pd

from .paths import find_project_root


def find_h5_files(project_root: str | Path | None = None) -> list[Path]:
    """Find saved HDF5 files under data/generated."""
    root = find_project_root(project_root)
    return sorted((root / "data" / "generated").rglob("*.h5"))


def h5_summary(path: str | Path) -> pd.DataFrame:
    """Return a small table showing HDF5 keys, shapes, and dtypes."""
    rows = []
    with h5py.File(path, "r") as h5:
        for key in h5.keys():
            obj = h5[key]
            rows.append({"key": key, "shape": obj.shape, "dtype": str(obj.dtype)})
        for key, value in h5.attrs.items():
            rows.append({"key": f"attr:{key}", "shape": "", "dtype": repr(value)})
    return pd.DataFrame(rows)
