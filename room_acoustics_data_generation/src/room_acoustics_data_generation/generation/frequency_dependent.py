"""Frequency-dependent/sub-band synthetic RIR data."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Optional, Tuple
import json

import h5py
import numpy as np
from scipy.signal import cheby1, sosfiltfilt, sosfreqz
from tqdm.auto import tqdm

from ..config import DataConfig, cfg_get
from ..paths import dataset_hdf5_path
from ..seed import set_global_seed
from ..storage.hdf5_store import prepare_hdf5_path, write_attrs
from ..storage.manifests import create_manifest, write_manifest, write_assumptions_report
from ..validation.dataset_report import generate_dataset_report
from .clean_geometry import generate_one_sample, _num_samples_from_config, _storage_settings, split_labels


def design_chebyshev_filters(config: DataConfig | Mapping) -> dict:
    fs = int(cfg_get(config, "sample_rate", 8000))
    order = int(cfg_get(config, "chebyshev_filter.order", 10))
    ripple = float(cfg_get(config, "chebyshev_filter.ripple_db", 1.0))
    nyq = fs / 2.0
    bands = cfg_get(config, "frequency_bands", {})
    filters = {}
    for name, (low, high) in bands.items():
        low = float(low)
        high = float(high)
        if low <= 0 and high < nyq:
            filters[name] = cheby1(order, ripple, high / nyq, btype="lowpass", output="sos")
        elif low > 0 and high >= nyq:
            filters[name] = cheby1(order, ripple, low / nyq, btype="highpass", output="sos")
        elif low > 0 and high < nyq:
            filters[name] = cheby1(order, ripple, [low / nyq, high / nyq], btype="bandpass", output="sos")
        else:
            raise ValueError(f"Unsupported band {name}: {(low, high)} at fs={fs}")
    return filters


def filter_rir_bands(rir: np.ndarray, filters: Mapping[str, np.ndarray]) -> dict:
    return {name: sosfiltfilt(sos, rir).astype(np.float32) for name, sos in filters.items()}


def frequency_response_table(config: DataConfig | Mapping, worN: int = 512) -> dict:
    fs = int(cfg_get(config, "sample_rate", 8000))
    return {name: (lambda w, h: {"frequency_hz": w.tolist(), "magnitude_db": (20 * np.log10(np.maximum(np.abs(h), 1e-12))).tolist()})(*sosfreqz(sos, worN=worN, fs=fs)) for name, sos in design_chebyshev_filters(config).items()}


def generate_frequency_dependent_dataset(config: DataConfig | Mapping, output_path: Optional[str | Path] = None) -> Path:
    dataset_name = str(cfg_get(config, "dataset_name", "synthetic_frequency_dependent"))
    run_mode = str(cfg_get(config, "run_mode", "debug"))
    project_root = config.project_root if isinstance(config, DataConfig) else None
    out = Path(output_path) if output_path is not None else dataset_hdf5_path(dataset_name, run_mode, project_root)
    n = _num_samples_from_config(config, default_key="frequency_num_samples")
    num_samples = int(cfg_get(config, "num_samples", 4096))
    rng = set_global_seed(int(cfg_get(config, "random_seed", 12345)) + 20)
    storage = _storage_settings(config)
    out = prepare_hdf5_path(out, overwrite=storage["overwrite"])
    filters = design_chebyshev_filters(config)
    splits = split_labels(n, cfg_get(config, "split_ratio", {"train": 0.7, "validation": 0.2, "test": 0.1}))
    with h5py.File(out, "w") as h5:
        write_attrs(h5, {"dataset_name": dataset_name, "run_mode": run_mode, "config_json": json.dumps(config.to_dict() if isinstance(config, DataConfig) else dict(config), default=str)})
        chunks_rir = (min(storage["chunk_size"], n), num_samples)
        chunks_3 = (min(storage["chunk_size"], n), 3)
        chunks_6 = (min(storage["chunk_size"], n), 6)
        comp = storage["compression"]
        opts = storage["compression_opts"] if comp == "gzip" else None
        h5.create_dataset("rir_fullband", shape=(n, num_samples), dtype="float32", chunks=chunks_rir, compression=comp, compression_opts=opts)
        for name in filters:
            h5.create_dataset(f"rir_{name}", shape=(n, num_samples), dtype="float32", chunks=chunks_rir, compression=comp, compression_opts=opts)
        h5.create_dataset("geometry_unsorted", shape=(n, 3), dtype="float32", chunks=chunks_3, compression=comp, compression_opts=opts)
        h5.create_dataset("geometry_sorted", shape=(n, 3), dtype="float32", chunks=chunks_3, compression=comp, compression_opts=opts)
        h5.create_dataset("reflection_coefficients_unsorted", shape=(n, 6), dtype="float32", chunks=chunks_6, compression=comp, compression_opts=opts)
        h5.create_dataset("reflection_coefficients_sorted", shape=(n, 6), dtype="float32", chunks=chunks_6, compression=comp, compression_opts=opts)
        h5.create_dataset("split", shape=(n,), dtype=h5py.string_dtype(encoding="utf-8"), chunks=(min(storage["chunk_size"], n),))
        for i in tqdm(range(n), desc=f"Generating {dataset_name} ({run_mode})"):
            sample = generate_one_sample(config, rng)
            bands = filter_rir_bands(sample["rir"], filters)
            h5["rir_fullband"][i] = sample["rir"]
            for name, arr in bands.items():
                h5[f"rir_{name}"][i] = arr
            h5["geometry_unsorted"][i] = sample["geometry_unsorted"]
            h5["geometry_sorted"][i] = sample["geometry_sorted"]
            h5["reflection_coefficients_unsorted"][i] = sample["reflection_coefficients_unsorted"]
            h5["reflection_coefficients_sorted"][i] = sample["reflection_coefficients_sorted"]
            h5["split"][i] = str(splits[i])
    manifest = create_manifest(dataset_name, run_mode, config.to_dict() if isinstance(config, DataConfig) else dict(config), out, n, (num_samples,), extra={"filters": list(filters)})
    write_manifest(manifest, dataset_name, run_mode, project_root)
    write_assumptions_report(project_root, extra=cfg_get(config, "assumptions", []))
    generate_dataset_report(out, dataset_name, run_mode, config=config.to_dict() if isinstance(config, DataConfig) else dict(config), project_root=project_root)
    return out
