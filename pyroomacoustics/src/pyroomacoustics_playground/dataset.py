from __future__ import annotations

from pathlib import Path
from typing import Any

import h5py
import numpy as np
from tqdm import tqdm

from .paths import find_project_root
from .rir import generate_rir
from .sampling import sample_room_dimensions, sample_source_and_receiver


def generate_small_dataset(cfg: dict[str, Any]) -> Path:
    """Generate a small HDF5 dataset of random rooms and RIRs."""
    root = find_project_root(cfg.get("project_root"))
    output_path = root / cfg.get("output_path", "data/generated/small_rir_dataset.h5")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    seed = int(cfg.get("seed", 123))
    rng = np.random.default_rng(seed)

    n = int(cfg.get("sample_count", 30))
    fs = int(cfg.get("sample_rate", 16000))
    num_samples = int(cfg.get("num_samples", 8192))

    room_dim_min = cfg.get("room_dim_min", [4.0, 3.0, 2.4])
    room_dim_max = cfg.get("room_dim_max", [8.0, 6.0, 3.8])
    rt60_min = float(cfg.get("rt60_min", 0.2))
    rt60_max = float(cfg.get("rt60_max", 0.8))
    min_wall_distance = float(cfg.get("min_wall_distance", 0.5))
    min_source_receiver_distance = float(cfg.get("min_source_receiver_distance", 1.0))
    use_randomized_ism = bool(cfg.get("use_randomized_ism", False))
    max_random_displacement = float(cfg.get("max_random_displacement", 0.05))

    with h5py.File(output_path, "w") as h5:
        h5.attrs["description"] = "Small pyroomacoustics RIR dataset"
        h5.attrs["seed"] = seed
        h5.attrs["sample_rate"] = fs
        h5.attrs["num_samples"] = num_samples
        h5.attrs["sample_count"] = n

        rirs_ds = h5.create_dataset("rirs", shape=(n, num_samples), dtype="float32")
        room_ds = h5.create_dataset("room_dimensions", shape=(n, 3), dtype="float32")
        source_ds = h5.create_dataset("source_positions", shape=(n, 3), dtype="float32")
        receiver_ds = h5.create_dataset("receiver_positions", shape=(n, 3), dtype="float32")
        rt60_ds = h5.create_dataset("target_rt60", shape=(n,), dtype="float32")
        absorption_ds = h5.create_dataset("energy_absorption", shape=(n,), dtype="float32")
        max_order_ds = h5.create_dataset("max_order", shape=(n,), dtype="int32")
        energy_ds = h5.create_dataset("rir_energy", shape=(n,), dtype="float32")

        for i in tqdm(range(n), desc="Generating RIRs"):
            room_dim = sample_room_dimensions(rng, room_dim_min, room_dim_max)
            source, receiver = sample_source_and_receiver(
                rng,
                room_dim,
                min_wall_distance=min_wall_distance,
                min_source_receiver_distance=min_source_receiver_distance,
            )
            target_rt60 = float(rng.uniform(rt60_min, rt60_max))

            rirs, meta, _ = generate_rir(
                room_dim=room_dim,
                source_position=source,
                receiver_positions=receiver,
                fs=fs,
                target_rt60=target_rt60,
                num_samples=num_samples,
                use_randomized_ism=use_randomized_ism,
                max_random_displacement=max_random_displacement,
            )

            rir = rirs[0]
            rirs_ds[i] = rir
            room_ds[i] = room_dim
            source_ds[i] = source
            receiver_ds[i] = receiver
            rt60_ds[i] = target_rt60
            absorption_ds[i] = float(meta["energy_absorption"])
            max_order_ds[i] = int(meta["max_order"])
            energy_ds[i] = float(np.sum(rir**2))

    return output_path


def load_dataset_examples(path: str | Path, count: int = 5) -> dict[str, np.ndarray]:
    """Load a few examples from a saved HDF5 dataset."""
    path = Path(path)
    out = {}
    with h5py.File(path, "r") as h5:
        n = min(count, h5["rirs"].shape[0])
        for key in h5.keys():
            out[key] = h5[key][:n]
        out["attrs"] = dict(h5.attrs)
    return out
