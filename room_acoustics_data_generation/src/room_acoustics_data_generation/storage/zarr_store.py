"""Optional Zarr storage helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Optional
import json

import numpy as np


def write_arrays_zarr(
    path: str | Path,
    arrays: Mapping[str, np.ndarray],
    attrs: Optional[Mapping] = None,
    overwrite: bool = False,
) -> Path:
    try:
        import zarr  # type: ignore
    except Exception as exc:  # pragma: no cover
        raise ImportError("zarr is required for write_arrays_zarr") from exc
    p = Path(path)
    if p.exists() and not overwrite:
        raise FileExistsError(p)
    root = zarr.open_group(str(p), mode="w" if overwrite else "a")
    for name, arr in arrays.items():
        root.create_dataset(name, data=np.asarray(arr), overwrite=True)
    if attrs:
        root.attrs.update(json.loads(json.dumps(attrs, default=str)))
    return p
