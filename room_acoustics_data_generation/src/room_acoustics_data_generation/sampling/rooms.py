"""Room-dimension sampling."""

from __future__ import annotations

from typing import Mapping

import numpy as np

from ..config import DataConfig, cfg_get


def sample_room_dimensions(config: DataConfig | Mapping, rng: np.random.Generator) -> np.ndarray:
    ranges = cfg_get(config, "room_dimension_ranges", {"x": [6, 10], "y": [5, 8], "z": [4, 6]})
    dims = [rng.uniform(float(ranges[axis][0]), float(ranges[axis][1])) for axis in ("x", "y", "z")]
    return np.asarray(dims, dtype=np.float32)


def sort_geometry(geometry: np.ndarray) -> np.ndarray:
    return np.sort(np.asarray(geometry, dtype=np.float32)).astype(np.float32)


def sample_room_batch(config: DataConfig | Mapping, n: int, rng: np.random.Generator) -> np.ndarray:
    return np.stack([sample_room_dimensions(config, rng) for _ in range(int(n))]).astype(np.float32)
