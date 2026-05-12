"""Source and receiver position sampling."""

from __future__ import annotations

from typing import Mapping, Tuple

import numpy as np

from ..config import DataConfig, cfg_get


def _sample_position_inside(room_dimensions: np.ndarray, min_wall_distance: float, rng: np.random.Generator) -> np.ndarray:
    room = np.asarray(room_dimensions, dtype=float).reshape(3)
    margin = float(min_wall_distance)
    low = np.full(3, margin, dtype=float)
    high = room - margin
    if np.any(high <= low):
        raise ValueError(
            f"Room dimensions {room} are too small for min_wall_distance={min_wall_distance}."
        )
    return rng.uniform(low, high).astype(np.float32)


def sample_source_receiver_positions(
    room_dimensions: np.ndarray,
    config: DataConfig | Mapping,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    min_wall = float(cfg_get(config, "positions.min_wall_distance", 0.5))
    min_sr = float(cfg_get(config, "positions.min_source_receiver_distance", 0.5))
    max_attempts = int(cfg_get(config, "positions.max_attempts", 2000))
    for _ in range(max_attempts):
        source = _sample_position_inside(room_dimensions, min_wall, rng)
        receiver = _sample_position_inside(room_dimensions, min_wall, rng)
        if np.linalg.norm(source - receiver) >= min_sr:
            return source.astype(np.float32), receiver.astype(np.float32)
    raise RuntimeError(
        f"Could not sample source/receiver positions after {max_attempts} attempts. "
        "Try lowering minimum distances."
    )


def sample_with_fixed_relative_vector(
    room_dimensions: np.ndarray,
    relative_vector: np.ndarray,
    config: DataConfig | Mapping,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    room = np.asarray(room_dimensions, dtype=float).reshape(3)
    rel = np.asarray(relative_vector, dtype=float).reshape(3)
    min_wall = float(cfg_get(config, "positions.min_wall_distance", 0.5))
    min_sr = float(cfg_get(config, "positions.min_source_receiver_distance", 0.5))
    max_attempts = int(cfg_get(config, "positions.max_attempts", 2000))
    if np.linalg.norm(rel) < min_sr:
        raise ValueError(
            f"Relative vector {rel} has length below min_source_receiver_distance={min_sr}."
        )

    source_low = np.full(3, min_wall, dtype=float)
    source_high = room - min_wall
    # Ensure receiver = source + rel also lies inside margins.
    source_low = np.maximum(source_low, min_wall - rel)
    source_high = np.minimum(source_high, room - min_wall - rel)
    if np.any(source_high <= source_low):
        raise ValueError(
            f"Relative vector {rel} does not fit in room {room} with wall margin {min_wall}."
        )
    for _ in range(max_attempts):
        source = rng.uniform(source_low, source_high)
        receiver = source + rel
        if np.all(receiver >= min_wall) and np.all(receiver <= room - min_wall):
            return source.astype(np.float32), receiver.astype(np.float32), rel.astype(np.float32)
    raise RuntimeError("Failed to sample fixed-relative source/receiver positions.")


def source_receiver_distance(source: np.ndarray, receiver: np.ndarray) -> float:
    return float(np.linalg.norm(np.asarray(source, dtype=float) - np.asarray(receiver, dtype=float)))
