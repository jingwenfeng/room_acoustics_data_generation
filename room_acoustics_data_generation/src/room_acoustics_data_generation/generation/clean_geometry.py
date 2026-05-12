"""Clean synthetic RIR generation for baseline room geometry estimation."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Mapping, Optional
import json

import h5py
import numpy as np
from tqdm.auto import tqdm

from ..config import DataConfig, cfg_get
from ..paths import dataset_hdf5_path
from ..seed import set_global_seed
from ..sampling.rooms import sample_room_dimensions, sort_geometry
from ..sampling.positions import sample_source_receiver_positions
from ..sampling.coefficients import sample_reflection_coefficients, sort_reflection_coefficients
from ..rir.backend import generate_rir
from ..storage.hdf5_store import prepare_hdf5_path, string_dtype, write_attrs
from ..storage.manifests import create_manifest, write_manifest, write_assumptions_report
from ..validation.dataset_report import generate_dataset_report


def split_labels(n: int, split_ratio: Mapping[str, float]) -> np.ndarray:
    n = int(n)
    train = int(round(n * float(split_ratio.get("train", 0.7))))
    validation = int(round(n * float(split_ratio.get("validation", 0.2))))
    test = n - train - validation
    labels = np.array(["train"] * train + ["validation"] * validation + ["test"] * test, dtype=object)
    if labels.shape[0] != n:
        labels = labels[:n]
        if labels.shape[0] < n:
            labels = np.concatenate([labels, np.array(["test"] * (n - labels.shape[0]), dtype=object)])
    return labels


def _num_samples_from_config(config: DataConfig | Mapping, default_key: str = "num_samples") -> int:
    key = cfg_get(config, "generation.num_samples_key", default_key)
    n = cfg_get(config, f"generation.{key}", None)
    if n is None:
        n = cfg_get(config, f"generation.{default_key}", cfg_get(config, "generation.num_samples", 100))
    max_run = int(cfg_get(config, "max_samples_per_notebook_run", int(n)))
    return min(int(n), max_run)


def _storage_settings(config: DataConfig | Mapping) -> dict:
    return {
        "chunk_size": int(cfg_get(config, "storage.chunk_size", 64)),
        "compression": cfg_get(config, "storage.compression", "gzip"),
        "compression_opts": cfg_get(config, "storage.compression_opts", 4),
        "overwrite": bool(cfg_get(config, "storage.overwrite", True)),
    }


def generate_one_sample(config: DataConfig | Mapping, rng: np.random.Generator) -> Dict[str, np.ndarray | dict]:
    geometry = sample_room_dimensions(config, rng)
    coeff = sample_reflection_coefficients(config, rng)
    source, receiver = sample_source_receiver_positions(geometry, config, rng)
    rir, metadata = generate_rir(
        room_dimensions=geometry,
        source_position=source,
        receiver_position=receiver,
        reflection_coefficients=coeff,
        sample_rate=int(cfg_get(config, "sample_rate", 8000)),
        num_samples=int(cfg_get(config, "num_samples", 4096)),
        sound_speed=float(cfg_get(config, "sound_speed", 340.0)),
        reflection_order=int(cfg_get(config, "reflection_order", 3)),
        use_fractional_delay=bool(cfg_get(config, "use_fractional_delay", True)),
        normalization=str(cfg_get(config, "normalization", "peak")),
        backend=str(cfg_get(config, "backend", "custom")),
        fractional_delay_method=str(cfg_get(config, "fractional_delay_method", "linear")),
        attenuation=str(cfg_get(config, "attenuation", "inverse_distance_4pi")),
    )
    return {
        "rir": rir.astype(np.float32),
        "geometry_unsorted": geometry.astype(np.float32),
        "geometry_sorted": sort_geometry(geometry),
        "reflection_coefficients_unsorted": coeff.astype(np.float32),
        "reflection_coefficients_sorted": sort_reflection_coefficients(coeff),
        "source_position": source.astype(np.float32),
        "receiver_position": receiver.astype(np.float32),
        "metadata": metadata,
    }


def _create_common_datasets(h5: h5py.File, n: int, num_samples: int, chunk_size: int, compression: str, compression_opts: int) -> None:
    chunks_1d = (min(chunk_size, n),)
    chunks_rir = (min(chunk_size, n), num_samples)
    chunks_3 = (min(chunk_size, n), 3)
    chunks_6 = (min(chunk_size, n), 6)
    h5.create_dataset("rirs", shape=(n, num_samples), dtype="float32", chunks=chunks_rir, compression=compression, compression_opts=compression_opts if compression == "gzip" else None)
    h5.create_dataset("geometry_unsorted", shape=(n, 3), dtype="float32", chunks=chunks_3, compression=compression, compression_opts=compression_opts if compression == "gzip" else None)
    h5.create_dataset("geometry_sorted", shape=(n, 3), dtype="float32", chunks=chunks_3, compression=compression, compression_opts=compression_opts if compression == "gzip" else None)
    h5.create_dataset("reflection_coefficients_unsorted", shape=(n, 6), dtype="float32", chunks=chunks_6, compression=compression, compression_opts=compression_opts if compression == "gzip" else None)
    h5.create_dataset("reflection_coefficients_sorted", shape=(n, 6), dtype="float32", chunks=chunks_6, compression=compression, compression_opts=compression_opts if compression == "gzip" else None)
    h5.create_dataset("source_positions", shape=(n, 3), dtype="float32", chunks=chunks_3, compression=compression, compression_opts=compression_opts if compression == "gzip" else None)
    h5.create_dataset("receiver_positions", shape=(n, 3), dtype="float32", chunks=chunks_3, compression=compression, compression_opts=compression_opts if compression == "gzip" else None)
    h5.create_dataset("room_ids", shape=(n,), dtype="int64", chunks=chunks_1d, compression=compression, compression_opts=compression_opts if compression == "gzip" else None)
    h5.create_dataset("sample_ids", shape=(n,), dtype="int64", chunks=chunks_1d, compression=compression, compression_opts=compression_opts if compression == "gzip" else None)
    h5.create_dataset("split", shape=(n,), dtype=string_dtype(), chunks=chunks_1d)


def _write_common_sample(h5: h5py.File, i: int, sample: Mapping, room_id: int, split: str) -> None:
    h5["rirs"][i] = sample["rir"]
    h5["geometry_unsorted"][i] = sample["geometry_unsorted"]
    h5["geometry_sorted"][i] = sample["geometry_sorted"]
    h5["reflection_coefficients_unsorted"][i] = sample["reflection_coefficients_unsorted"]
    h5["reflection_coefficients_sorted"][i] = sample["reflection_coefficients_sorted"]
    h5["source_positions"][i] = sample["source_position"]
    h5["receiver_positions"][i] = sample["receiver_position"]
    h5["room_ids"][i] = int(room_id)
    h5["sample_ids"][i] = int(i)
    h5["split"][i] = split


def generate_clean_geometry_dataset(config: DataConfig | Mapping, output_path: Optional[str | Path] = None) -> Path:
    dataset_name = str(cfg_get(config, "dataset_name", "synthetic_clean"))
    run_mode = str(cfg_get(config, "run_mode", "debug"))
    project_root = config.project_root if isinstance(config, DataConfig) else None
    out = Path(output_path) if output_path is not None else dataset_hdf5_path(dataset_name, run_mode, project_root)
    n = _num_samples_from_config(config, default_key="num_samples")
    num_samples = int(cfg_get(config, "num_samples", 4096))
    seed = int(cfg_get(config, "random_seed", 12345))
    rng = set_global_seed(seed)
    storage = _storage_settings(config)
    out = prepare_hdf5_path(out, overwrite=storage["overwrite"])
    splits = split_labels(n, cfg_get(config, "split_ratio", {"train": 0.7, "validation": 0.2, "test": 0.1}))
    with h5py.File(out, "w") as h5:
        write_attrs(
            h5,
            {
                "dataset_name": dataset_name,
                "run_mode": run_mode,
                "config_json": json.dumps(config.to_dict() if isinstance(config, DataConfig) else dict(config), default=str),
            },
        )
        _create_common_datasets(h5, n, num_samples, storage["chunk_size"], storage["compression"], storage["compression_opts"])
        for i in tqdm(range(n), desc=f"Generating {dataset_name} ({run_mode})"):
            sample = generate_one_sample(config, rng)
            _write_common_sample(h5, i, sample, room_id=i, split=str(splits[i]))
    manifest = create_manifest(
        dataset_name=dataset_name,
        run_mode=run_mode,
        config=config.to_dict() if isinstance(config, DataConfig) else dict(config),
        storage_path=out,
        num_samples=n,
        rir_shape=(num_samples,),
    )
    write_manifest(manifest, dataset_name=dataset_name, run_mode=run_mode, project_root=project_root)
    write_assumptions_report(project_root=project_root, extra=cfg_get(config, "assumptions", []))
    generate_dataset_report(out, dataset_name=dataset_name, run_mode=run_mode, config=config.to_dict() if isinstance(config, DataConfig) else dict(config), project_root=project_root)
    return out
