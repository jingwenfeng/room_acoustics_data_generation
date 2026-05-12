"""Augmented synthetic transition dataset generation."""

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
from ..augmentation.pipeline import apply_augmentation, enabled_augmentations
from ..storage.hdf5_store import prepare_hdf5_path, write_attrs, string_dtype
from ..storage.manifests import create_manifest, write_manifest, write_assumptions_report
from ..validation.dataset_report import generate_dataset_report
from .clean_geometry import generate_one_sample, _num_samples_from_config, _storage_settings, split_labels


def generate_augmented_transfer_dataset(config: DataConfig | Mapping, output_path: Optional[str | Path] = None) -> Path:
    dataset_name = str(cfg_get(config, "dataset_name", "synthetic_augmented_transfer"))
    run_mode = str(cfg_get(config, "run_mode", "debug"))
    project_root = config.project_root if isinstance(config, DataConfig) else None
    out = Path(output_path) if output_path is not None else dataset_hdf5_path(dataset_name, run_mode, project_root)
    n = _num_samples_from_config(config, default_key="augmented_num_samples")
    num_samples = int(cfg_get(config, "num_samples", 4096))
    rng = set_global_seed(int(cfg_get(config, "random_seed", 12345)) + 40)
    storage = _storage_settings(config)
    out = prepare_hdf5_path(out, overwrite=storage["overwrite"])
    options = enabled_augmentations(config) or ["none"]
    splits = split_labels(n, cfg_get(config, "split_ratio", {"train": 0.7, "validation": 0.2, "test": 0.1}))
    with h5py.File(out, "w") as h5:
        write_attrs(h5, {"dataset_name": dataset_name, "run_mode": run_mode, "config_json": json.dumps(config.to_dict() if isinstance(config, DataConfig) else dict(config), default=str)})
        comp = storage["compression"]
        opts = storage["compression_opts"] if comp == "gzip" else None
        chunks_rir = (min(storage["chunk_size"], n), num_samples)
        h5.create_dataset("rirs_clean", shape=(n, num_samples), dtype="float32", chunks=chunks_rir, compression=comp, compression_opts=opts)
        h5.create_dataset("rirs_augmented", shape=(n, num_samples), dtype="float32", chunks=chunks_rir, compression=comp, compression_opts=opts)
        h5.create_dataset("rirs", shape=(n, num_samples), dtype="float32", chunks=chunks_rir, compression=comp, compression_opts=opts)
        h5.create_dataset("geometry_sorted", shape=(n, 3), dtype="float32", chunks=(min(storage["chunk_size"], n), 3), compression=comp, compression_opts=opts)
        h5.create_dataset("geometry_unsorted", shape=(n, 3), dtype="float32", chunks=(min(storage["chunk_size"], n), 3), compression=comp, compression_opts=opts)
        h5.create_dataset("reflection_coefficients_sorted", shape=(n, 6), dtype="float32", chunks=(min(storage["chunk_size"], n), 6), compression=comp, compression_opts=opts)
        h5.create_dataset("reflection_coefficients_unsorted", shape=(n, 6), dtype="float32", chunks=(min(storage["chunk_size"], n), 6), compression=comp, compression_opts=opts)
        h5.create_dataset("source_positions", shape=(n, 3), dtype="float32", chunks=(min(storage["chunk_size"], n), 3), compression=comp, compression_opts=opts)
        h5.create_dataset("receiver_positions", shape=(n, 3), dtype="float32", chunks=(min(storage["chunk_size"], n), 3), compression=comp, compression_opts=opts)
        h5.create_dataset("augmentation_type", shape=(n,), dtype=string_dtype(), chunks=(min(storage["chunk_size"], n),))
        h5.create_dataset("augmentation_parameters", shape=(n,), dtype=string_dtype(), chunks=(min(storage["chunk_size"], n),))
        h5.create_dataset("split", shape=(n,), dtype=string_dtype(), chunks=(min(storage["chunk_size"], n),))
        for i in tqdm(range(n), desc=f"Generating {dataset_name} ({run_mode})"):
            sample = generate_one_sample(config, rng)
            aug_type = options[i % len(options)]
            augmented, meta = apply_augmentation(sample["rir"], config, rng, augmentation_type=aug_type, room_dimensions=sample["geometry_unsorted"], receiver_position=sample["receiver_position"])
            h5["rirs_clean"][i] = sample["rir"]
            h5["rirs_augmented"][i] = augmented
            h5["rirs"][i] = augmented
            h5["geometry_sorted"][i] = sample["geometry_sorted"]
            h5["geometry_unsorted"][i] = sample["geometry_unsorted"]
            h5["reflection_coefficients_sorted"][i] = sample["reflection_coefficients_sorted"]
            h5["reflection_coefficients_unsorted"][i] = sample["reflection_coefficients_unsorted"]
            h5["source_positions"][i] = sample["source_position"]
            h5["receiver_positions"][i] = sample["receiver_position"]
            h5["augmentation_type"][i] = str(meta.get("augmentation_type", aug_type))
            h5["augmentation_parameters"][i] = json.dumps(meta, default=str)
            h5["split"][i] = str(splits[i])
    manifest = create_manifest(dataset_name, run_mode, config.to_dict() if isinstance(config, DataConfig) else dict(config), out, n, (num_samples,), extra={"augmentation_types": options})
    write_manifest(manifest, dataset_name, run_mode, project_root)
    write_assumptions_report(project_root, extra=cfg_get(config, "assumptions", []))
    generate_dataset_report(out, dataset_name, run_mode, config=config.to_dict() if isinstance(config, DataConfig) else dict(config), project_root=project_root)
    return out
