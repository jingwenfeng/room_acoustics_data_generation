"""Preprocess real BUT ReverbDB RIRs."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Optional
import json

import h5py
import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import resample_poly
from math import gcd
from tqdm.auto import tqdm

from ..config import DataConfig, cfg_get
from ..paths import dataset_hdf5_path, find_project_root
from ..storage.hdf5_store import prepare_hdf5_path, write_attrs, string_dtype
from ..storage.manifests import create_manifest, write_manifest, write_assumptions_report
from ..validation.dataset_report import generate_dataset_report
from .but_reverbdb_index import index_but_reverbdb
from .but_reverbdb_metadata import parse_nearest_metadata


def _to_mono(audio: np.ndarray) -> np.ndarray:
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim == 1:
        return audio
    return np.mean(audio, axis=1).astype(np.float32)


def _resample(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if int(orig_sr) == int(target_sr):
        return audio.astype(np.float32)
    g = gcd(int(orig_sr), int(target_sr))
    up = int(target_sr) // g
    down = int(orig_sr) // g
    return resample_poly(audio, up, down).astype(np.float32)


def _crop_pad(audio: np.ndarray, n: int) -> np.ndarray:
    audio = np.asarray(audio, dtype=np.float32)
    if audio.shape[0] >= n:
        return audio[:n].astype(np.float32)
    return np.pad(audio, (0, n - audio.shape[0])).astype(np.float32)


def _normalize(audio: np.ndarray, method: str = "peak") -> np.ndarray:
    if method == "none":
        return audio.astype(np.float32)
    if method == "peak":
        peak = float(np.max(np.abs(audio))) if audio.size else 0.0
        if peak > 1e-12:
            return (audio / peak).astype(np.float32)
    if method == "rms":
        rms = float(np.sqrt(np.mean(audio.astype(float) ** 2)))
        if rms > 1e-12:
            return (audio / rms).astype(np.float32)
    return audio.astype(np.float32)


def _filter_rooms(df: pd.DataFrame, config: DataConfig | dict) -> pd.DataFrame:
    if df.empty:
        return df
    exclude = [s.lower() for s in cfg_get(config, "real_data.exclude_large_rooms", [])]
    selected = [s.lower() for s in cfg_get(config, "real_data.selected_room_keywords", [])]
    mask = np.ones(len(df), dtype=bool)
    text = (df["room_name"].fillna("") + " " + df["room_type"].fillna("")).str.lower()
    for keyword in exclude:
        mask &= ~text.str.contains(keyword, regex=False).to_numpy()
    if selected:
        selected_mask = np.zeros(len(df), dtype=bool)
        for keyword in selected:
            selected_mask |= text.str.contains(keyword, regex=False).to_numpy()
        # If keyword matching finds nothing, keep all non-excluded rows; metadata formats vary.
        if selected_mask.any():
            mask &= selected_mask
    return df.loc[mask].reset_index(drop=True)


def preprocess_but_reverbdb(config: DataConfig | dict, output_path: Optional[str | Path] = None, max_files: Optional[int] = None) -> dict:
    root = find_project_root(config.project_root if isinstance(config, DataConfig) else None)
    dataset_name = str(cfg_get(config, "dataset_name", "real_but_reverbdb"))
    run_mode = str(cfg_get(config, "run_mode", "debug"))
    target_sr = int(cfg_get(config, "real_data.target_sample_rate", cfg_get(config, "sample_rate", 8000)))
    target_n = int(cfg_get(config, "real_data.target_num_samples", cfg_get(config, "num_samples", 4096)))
    out = Path(output_path) if output_path is not None else dataset_hdf5_path(dataset_name, run_mode, root)
    df = index_but_reverbdb(config)
    if df.empty:
        return {"processed": False, "message": "No real RIR audio files found. Real BUT ReverbDB archive may be absent or not extracted.", "output_path": str(out), "num_files": 0}
    df = _filter_rooms(df, config)
    if max_files is not None:
        df = df.head(max_files)
    n = len(df)
    out = prepare_hdf5_path(out, overwrite=bool(cfg_get(config, "storage.overwrite", True)))
    with h5py.File(out, "w") as h5:
        write_attrs(h5, {"dataset_name": dataset_name, "run_mode": run_mode, "config_json": json.dumps(config.to_dict() if isinstance(config, DataConfig) else dict(config), default=str)})
        chunk = min(int(cfg_get(config, "storage.chunk_size", 64)), max(1, n))
        comp = cfg_get(config, "storage.compression", "gzip")
        opts = cfg_get(config, "storage.compression_opts", 4) if comp == "gzip" else None
        h5.create_dataset("rirs", shape=(n, target_n), dtype="float32", chunks=(chunk, target_n), compression=comp, compression_opts=opts)
        h5.create_dataset("geometry_sorted", shape=(n, 3), dtype="float32", chunks=(chunk, 3), compression=comp, compression_opts=opts, fillvalue=np.nan)
        h5.create_dataset("room_names", shape=(n,), dtype=string_dtype(), chunks=(chunk,))
        h5.create_dataset("room_types", shape=(n,), dtype=string_dtype(), chunks=(chunk,))
        h5.create_dataset("source_ids", shape=(n,), dtype=string_dtype(), chunks=(chunk,))
        h5.create_dataset("receiver_ids", shape=(n,), dtype=string_dtype(), chunks=(chunk,))
        h5.create_dataset("original_file_paths", shape=(n,), dtype=string_dtype(), chunks=(chunk,))
        h5.create_dataset("sample_rate_original", shape=(n,), dtype="int32", chunks=(chunk,), compression=comp, compression_opts=opts)
        for i, row in tqdm(df.iterrows(), total=n, desc="Preprocessing real BUT ReverbDB"):
            audio, sr = sf.read(row["file_path"], always_2d=False)
            audio = _to_mono(audio)
            audio = _resample(audio, int(sr), target_sr)
            audio = _crop_pad(audio, target_n)
            audio = _normalize(audio, str(cfg_get(config, "normalization", "peak")))
            meta = parse_nearest_metadata(row["file_path"], row.get("metadata_path"))
            geom = meta.get("room_dimensions")
            geom_sorted = np.sort(np.asarray(geom, dtype=np.float32)) if geom is not None else np.array([np.nan, np.nan, np.nan], dtype=np.float32)
            h5["rirs"][i] = audio
            h5["geometry_sorted"][i] = geom_sorted
            h5["room_names"][i] = str(row.get("room_name", ""))
            h5["room_types"][i] = str(meta.get("room_type") or row.get("room_type") or "")
            h5["source_ids"][i] = str(row.get("source_id") or "")
            h5["receiver_ids"][i] = str(row.get("receiver_id") or "")
            h5["original_file_paths"][i] = str(row["file_path"])
            h5["sample_rate_original"][i] = int(sr)
    manifest = create_manifest(dataset_name, run_mode, config.to_dict() if isinstance(config, DataConfig) else dict(config), out, n, (target_n,), extra={"real_data": True})
    write_manifest(manifest, dataset_name, run_mode, root)
    write_assumptions_report(root, extra=cfg_get(config, "assumptions", []))
    generate_dataset_report(out, dataset_name, run_mode, config=config.to_dict() if isinstance(config, DataConfig) else dict(config), project_root=root)
    return {"processed": True, "output_path": str(out), "num_files": n, "index": df}
