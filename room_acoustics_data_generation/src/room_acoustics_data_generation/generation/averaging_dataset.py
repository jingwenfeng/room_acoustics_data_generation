"""Averaging-method evaluation dataset generation."""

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
from ..sampling.rooms import sample_room_dimensions, sort_geometry
from ..sampling.positions import sample_source_receiver_positions
from ..sampling.coefficients import sample_reflection_coefficients
from ..rir.backend import generate_rir
from ..storage.hdf5_store import prepare_hdf5_path, write_attrs
from ..storage.manifests import create_manifest, write_manifest, write_assumptions_report
from ..validation.dataset_report import generate_dataset_report
from .clean_geometry import _storage_settings


def generate_averaging_dataset(config: DataConfig | Mapping, output_path: Optional[str | Path] = None) -> Path:
    dataset_name = str(cfg_get(config, "dataset_name", "synthetic_averaging"))
    run_mode = str(cfg_get(config, "run_mode", "debug"))
    project_root = config.project_root if isinstance(config, DataConfig) else None
    out = Path(output_path) if output_path is not None else dataset_hdf5_path(dataset_name, run_mode, project_root)
    num_rooms = int(cfg_get(config, "generation.num_rooms", 20))
    max_run = int(cfg_get(config, "max_samples_per_notebook_run", num_rooms * 16))
    rirs_per_room = int(cfg_get(config, "generation.rirs_per_room", 16))
    if num_rooms * rirs_per_room > max_run:
        num_rooms = max(1, max_run // rirs_per_room)
    num_samples = int(cfg_get(config, "num_samples", 4096))
    rng = set_global_seed(int(cfg_get(config, "random_seed", 12345)) + 30)
    storage = _storage_settings(config)
    out = prepare_hdf5_path(out, overwrite=storage["overwrite"])
    with h5py.File(out, "w") as h5:
        write_attrs(h5, {"dataset_name": dataset_name, "run_mode": run_mode, "config_json": json.dumps(config.to_dict() if isinstance(config, DataConfig) else dict(config), default=str)})
        comp = storage["compression"]
        opts = storage["compression_opts"] if comp == "gzip" else None
        h5.create_dataset("rirs", shape=(num_rooms, rirs_per_room, num_samples), dtype="float32", chunks=(1, rirs_per_room, num_samples), compression=comp, compression_opts=opts)
        h5.create_dataset("geometry_sorted", shape=(num_rooms, 3), dtype="float32", chunks=(min(storage["chunk_size"], num_rooms), 3), compression=comp, compression_opts=opts)
        h5.create_dataset("geometry_unsorted", shape=(num_rooms, 3), dtype="float32", chunks=(min(storage["chunk_size"], num_rooms), 3), compression=comp, compression_opts=opts)
        h5.create_dataset("reflection_coefficients", shape=(num_rooms, rirs_per_room, 6), dtype="float32", chunks=(1, rirs_per_room, 6), compression=comp, compression_opts=opts)
        h5.create_dataset("source_positions", shape=(num_rooms, rirs_per_room, 3), dtype="float32", chunks=(1, rirs_per_room, 3), compression=comp, compression_opts=opts)
        h5.create_dataset("receiver_positions", shape=(num_rooms, rirs_per_room, 3), dtype="float32", chunks=(1, rirs_per_room, 3), compression=comp, compression_opts=opts)
        for room_id in tqdm(range(num_rooms), desc=f"Generating {dataset_name} ({run_mode})"):
            geometry = sample_room_dimensions(config, rng)
            h5["geometry_unsorted"][room_id] = geometry
            h5["geometry_sorted"][room_id] = sort_geometry(geometry)
            for j in range(rirs_per_room):
                coeff = sample_reflection_coefficients(config, rng)
                source, receiver = sample_source_receiver_positions(geometry, config, rng)
                rir, _ = generate_rir(
                    geometry,
                    source,
                    receiver,
                    coeff,
                    sample_rate=int(cfg_get(config, "sample_rate", 8000)),
                    num_samples=num_samples,
                    sound_speed=float(cfg_get(config, "sound_speed", 340.0)),
                    reflection_order=int(cfg_get(config, "reflection_order", 3)),
                    use_fractional_delay=bool(cfg_get(config, "use_fractional_delay", True)),
                    normalization=str(cfg_get(config, "normalization", "peak")),
                    backend=str(cfg_get(config, "backend", "custom")),
                    fractional_delay_method=str(cfg_get(config, "fractional_delay_method", "linear")),
                    attenuation=str(cfg_get(config, "attenuation", "inverse_distance_4pi")),
                )
                h5["rirs"][room_id, j] = rir
                h5["reflection_coefficients"][room_id, j] = coeff
                h5["source_positions"][room_id, j] = source
                h5["receiver_positions"][room_id, j] = receiver
    manifest = create_manifest(dataset_name, run_mode, config.to_dict() if isinstance(config, DataConfig) else dict(config), out, num_rooms * rirs_per_room, (num_samples,), extra={"num_rooms": num_rooms, "rirs_per_room": rirs_per_room})
    write_manifest(manifest, dataset_name, run_mode, project_root)
    write_assumptions_report(project_root, extra=cfg_get(config, "assumptions", []))
    generate_dataset_report(out, dataset_name, run_mode, config=config.to_dict() if isinstance(config, DataConfig) else dict(config), project_root=project_root)
    return out
