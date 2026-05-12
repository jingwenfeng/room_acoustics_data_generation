"""Generate data linking geometry dimensions with wall-pair reflection coefficients."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Optional
import json

import h5py
import numpy as np
from tqdm.auto import tqdm

from ..config import DataConfig, cfg_get
from ..paths import dataset_hdf5_path
from ..seed import set_global_seed
from ..rir.reflection_coefficients import group_wall_pairs
from ..storage.hdf5_store import prepare_hdf5_path, write_attrs
from ..storage.manifests import create_manifest, write_manifest, write_assumptions_report
from ..validation.dataset_report import generate_dataset_report
from .clean_geometry import generate_one_sample, _num_samples_from_config, _storage_settings, split_labels


def generate_linking_dataset(config: DataConfig | Mapping, output_path: Optional[str | Path] = None) -> Path:
    dataset_name = str(cfg_get(config, "dataset_name", "synthetic_linking"))
    run_mode = str(cfg_get(config, "run_mode", "debug"))
    project_root = config.project_root if isinstance(config, DataConfig) else None
    out = Path(output_path) if output_path is not None else dataset_hdf5_path(dataset_name, run_mode, project_root)
    n = _num_samples_from_config(config, default_key="linking_num_samples")
    num_samples = int(cfg_get(config, "num_samples", 4096))
    rng = set_global_seed(int(cfg_get(config, "random_seed", 12345)) + 50)
    storage = _storage_settings(config)
    out = prepare_hdf5_path(out, overwrite=storage["overwrite"])
    splits = split_labels(n, cfg_get(config, "split_ratio", {"train": 0.7, "validation": 0.2, "test": 0.1}))
    with h5py.File(out, "w") as h5:
        write_attrs(h5, {"dataset_name": dataset_name, "run_mode": run_mode, "config_json": json.dumps(config.to_dict() if isinstance(config, DataConfig) else dict(config), default=str)})
        comp = storage["compression"]
        opts = storage["compression_opts"] if comp == "gzip" else None
        h5.create_dataset("rirs", shape=(n, num_samples), dtype="float32", chunks=(min(storage["chunk_size"], n), num_samples), compression=comp, compression_opts=opts)
        h5.create_dataset("geometry_sorted", shape=(n, 3), dtype="float32", chunks=(min(storage["chunk_size"], n), 3), compression=comp, compression_opts=opts)
        h5.create_dataset("geometry_unsorted", shape=(n, 3), dtype="float32", chunks=(min(storage["chunk_size"], n), 3), compression=comp, compression_opts=opts)
        h5.create_dataset("paired_reflection_coefficients", shape=(n, 3, 2), dtype="float32", chunks=(min(storage["chunk_size"], n), 3, 2), compression=comp, compression_opts=opts)
        h5.create_dataset("linked_label", shape=(n, 3, 3), dtype="float32", chunks=(min(storage["chunk_size"], n), 3, 3), compression=comp, compression_opts=opts)
        h5.create_dataset("reflection_coefficients_unsorted", shape=(n, 6), dtype="float32", chunks=(min(storage["chunk_size"], n), 6), compression=comp, compression_opts=opts)
        h5.create_dataset("reflection_coefficients_sorted", shape=(n, 6), dtype="float32", chunks=(min(storage["chunk_size"], n), 6), compression=comp, compression_opts=opts)
        h5.create_dataset("split", shape=(n,), dtype=h5py.string_dtype(encoding="utf-8"), chunks=(min(storage["chunk_size"], n),))
        for i in tqdm(range(n), desc=f"Generating {dataset_name} ({run_mode})"):
            sample = generate_one_sample(config, rng)
            pairs, geometry_sorted = group_wall_pairs(sample["reflection_coefficients_unsorted"], sample["geometry_unsorted"], sort_with_geometry=True)
            linked = np.column_stack([geometry_sorted, pairs]).astype(np.float32)
            h5["rirs"][i] = sample["rir"]
            h5["geometry_sorted"][i] = geometry_sorted
            h5["geometry_unsorted"][i] = sample["geometry_unsorted"]
            h5["paired_reflection_coefficients"][i] = pairs
            h5["linked_label"][i] = linked
            h5["reflection_coefficients_unsorted"][i] = sample["reflection_coefficients_unsorted"]
            h5["reflection_coefficients_sorted"][i] = sample["reflection_coefficients_sorted"]
            h5["split"][i] = str(splits[i])
    manifest = create_manifest(dataset_name, run_mode, config.to_dict() if isinstance(config, DataConfig) else dict(config), out, n, (num_samples,))
    write_manifest(manifest, dataset_name, run_mode, project_root)
    write_assumptions_report(project_root, extra=cfg_get(config, "assumptions", []))
    generate_dataset_report(out, dataset_name, run_mode, config=config.to_dict() if isinstance(config, DataConfig) else dict(config), project_root=project_root)
    return out
