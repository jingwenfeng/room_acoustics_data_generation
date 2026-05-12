"""Semi-blind synthetic RIR generation."""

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
from ..sampling.semiblind import sample_semiblind_source_receiver
from ..sampling.coefficients import sample_reflection_coefficients, sort_reflection_coefficients
from ..rir.backend import generate_rir
from ..storage.hdf5_store import prepare_hdf5_path, write_attrs
from ..storage.manifests import create_manifest, write_manifest, write_assumptions_report
from ..validation.dataset_report import generate_dataset_report
from .clean_geometry import _num_samples_from_config, _storage_settings, _create_common_datasets, _write_common_sample, split_labels


def generate_semiblind_geometry_dataset(config: DataConfig | Mapping, output_path: Optional[str | Path] = None) -> Path:
    dataset_name = str(cfg_get(config, "dataset_name", "synthetic_semiblind"))
    run_mode = str(cfg_get(config, "run_mode", "debug"))
    project_root = config.project_root if isinstance(config, DataConfig) else None
    out = Path(output_path) if output_path is not None else dataset_hdf5_path(dataset_name, run_mode, project_root)
    n = _num_samples_from_config(config, default_key="semiblind_num_samples")
    num_samples = int(cfg_get(config, "num_samples", 4096))
    rng = set_global_seed(int(cfg_get(config, "random_seed", 12345)) + 10)
    storage = _storage_settings(config)
    out = prepare_hdf5_path(out, overwrite=storage["overwrite"])
    splits = split_labels(n, cfg_get(config, "split_ratio", {"train": 0.7, "validation": 0.2, "test": 0.1}))
    with h5py.File(out, "w") as h5:
        write_attrs(h5, {"dataset_name": dataset_name, "run_mode": run_mode, "config_json": json.dumps(config.to_dict() if isinstance(config, DataConfig) else dict(config), default=str)})
        _create_common_datasets(h5, n, num_samples, storage["chunk_size"], storage["compression"], storage["compression_opts"])
        h5.create_dataset("relative_source_receiver_vectors", shape=(n, 3), dtype="float32", chunks=(min(storage["chunk_size"], n), 3), compression=storage["compression"], compression_opts=storage["compression_opts"] if storage["compression"] == "gzip" else None)
        for i in tqdm(range(n), desc=f"Generating {dataset_name} ({run_mode})"):
            geometry = sample_room_dimensions(config, rng)
            coeff = sample_reflection_coefficients(config, rng)
            source, receiver, relative = sample_semiblind_source_receiver(geometry, config, rng)
            rir, meta = generate_rir(
                room_dimensions=geometry,
                source_position=source,
                receiver_position=receiver,
                reflection_coefficients=coeff,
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
            sample = {
                "rir": rir,
                "geometry_unsorted": geometry,
                "geometry_sorted": sort_geometry(geometry),
                "reflection_coefficients_unsorted": coeff,
                "reflection_coefficients_sorted": sort_reflection_coefficients(coeff),
                "source_position": source,
                "receiver_position": receiver,
            }
            _write_common_sample(h5, i, sample, room_id=i, split=str(splits[i]))
            h5["relative_source_receiver_vectors"][i] = relative
    manifest = create_manifest(dataset_name, run_mode, config.to_dict() if isinstance(config, DataConfig) else dict(config), out, n, (num_samples,))
    write_manifest(manifest, dataset_name, run_mode, project_root)
    write_assumptions_report(project_root, extra=cfg_get(config, "assumptions", []))
    generate_dataset_report(out, dataset_name, run_mode, config=config.to_dict() if isinstance(config, DataConfig) else dict(config), project_root=project_root)
    return out
