"""HDF5 storage helpers with chunked writes and metadata."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Mapping, Optional
import json

import h5py
import numpy as np


def _json_default(obj):
    if isinstance(obj, (np.integer, np.floating)):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)


def string_dtype():
    return h5py.string_dtype(encoding="utf-8")


def prepare_hdf5_path(path: str | Path, overwrite: bool = False) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing file: {p}")
    if p.exists() and overwrite:
        p.unlink()
    return p


def create_dataset(
    h5: h5py.File,
    name: str,
    shape: tuple[int, ...],
    dtype: Any,
    chunks: Optional[tuple[int, ...]] = None,
    compression: Optional[str] = None,
    compression_opts: Optional[int] = None,
    fillvalue: Any = None,
) -> h5py.Dataset:
    kwargs: Dict[str, Any] = {}
    if chunks is not None:
        kwargs["chunks"] = chunks
    if compression:
        kwargs["compression"] = compression
        if compression_opts is not None and compression in {"gzip"}:
            kwargs["compression_opts"] = compression_opts
    if fillvalue is not None:
        kwargs["fillvalue"] = fillvalue
    return h5.create_dataset(name, shape=shape, dtype=dtype, **kwargs)


def write_attrs(h5: h5py.File, attrs: Mapping[str, Any]) -> None:
    for key, value in attrs.items():
        try:
            h5.attrs[key] = value
        except TypeError:
            h5.attrs[key] = json.dumps(value, default=_json_default)


def write_arrays_hdf5(
    path: str | Path,
    arrays: Mapping[str, np.ndarray],
    attrs: Optional[Mapping[str, Any]] = None,
    overwrite: bool = False,
    compression: Optional[str] = "gzip",
    compression_opts: Optional[int] = 4,
    chunk_size: int = 64,
) -> Path:
    p = prepare_hdf5_path(path, overwrite=overwrite)
    with h5py.File(p, "w") as h5:
        if attrs:
            write_attrs(h5, attrs)
        for name, arr in arrays.items():
            arr = np.asarray(arr)
            chunks = None
            if arr.ndim >= 1 and arr.dtype.kind not in {"U", "O"}:
                chunks = (min(int(chunk_size), arr.shape[0]), *arr.shape[1:])
            if arr.dtype.kind in {"U", "O"}:
                dt = string_dtype()
                ds = h5.create_dataset(name, shape=arr.shape, dtype=dt)
                ds[...] = arr.astype(object)
            else:
                h5.create_dataset(
                    name,
                    data=arr,
                    chunks=chunks,
                    compression=compression if arr.size > 0 else None,
                    compression_opts=compression_opts if compression == "gzip" and arr.size > 0 else None,
                )
    return p


def append_or_create_dataset(
    h5: h5py.File,
    name: str,
    data: np.ndarray,
    axis: int = 0,
    maxshape: Optional[tuple] = None,
    chunks: Optional[tuple] = None,
    compression: Optional[str] = "gzip",
) -> h5py.Dataset:
    data = np.asarray(data)
    if name not in h5:
        if maxshape is None:
            maxshape = (None, *data.shape[1:])
        ds = h5.create_dataset(name, data=data, maxshape=maxshape, chunks=chunks, compression=compression)
        return ds
    ds = h5[name]
    old = ds.shape[axis]
    new_shape = list(ds.shape)
    new_shape[axis] += data.shape[axis]
    ds.resize(tuple(new_shape))
    sl = [slice(None)] * ds.ndim
    sl[axis] = slice(old, new_shape[axis])
    ds[tuple(sl)] = data
    return ds


def read_hdf5_summary(path: str | Path) -> Dict[str, Any]:
    p = Path(path)
    summary: Dict[str, Any] = {"path": str(p), "exists": p.exists(), "datasets": {}, "attrs": {}}
    if not p.exists():
        return summary
    with h5py.File(p, "r") as h5:
        summary["attrs"] = {k: v for k, v in h5.attrs.items()}
        for name, ds in h5.items():
            if isinstance(ds, h5py.Dataset):
                summary["datasets"][name] = {"shape": tuple(ds.shape), "dtype": str(ds.dtype)}
    return summary


def integrity_check(path: str | Path) -> Dict[str, bool]:
    summary = read_hdf5_summary(path)
    return {"exists": bool(summary["exists"]), "has_datasets": bool(summary["datasets"])}
