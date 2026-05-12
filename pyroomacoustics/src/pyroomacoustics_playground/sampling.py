from __future__ import annotations

import numpy as np


def sample_room_dimensions(
    rng: np.random.Generator,
    room_dim_min: list[float] | tuple[float, float, float],
    room_dim_max: list[float] | tuple[float, float, float],
) -> np.ndarray:
    """Sample a random 3D room size."""
    return rng.uniform(np.asarray(room_dim_min), np.asarray(room_dim_max)).astype(np.float32)


def sample_position_in_room(
    rng: np.random.Generator,
    room_dim: np.ndarray,
    min_wall_distance: float = 0.5,
) -> np.ndarray:
    """Sample one 3D point inside a room."""
    low = np.full(3, min_wall_distance, dtype=np.float32)
    high = np.asarray(room_dim, dtype=np.float32) - min_wall_distance
    if np.any(high <= low):
        raise ValueError("Room is too small for the chosen min_wall_distance.")
    return rng.uniform(low, high).astype(np.float32)


def sample_source_and_receiver(
    rng: np.random.Generator,
    room_dim: np.ndarray,
    min_wall_distance: float = 0.5,
    min_source_receiver_distance: float = 1.0,
    max_tries: int = 1000,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample source and receiver points that are not too close."""
    source = sample_position_in_room(rng, room_dim, min_wall_distance)
    for _ in range(max_tries):
        receiver = sample_position_in_room(rng, room_dim, min_wall_distance)
        if np.linalg.norm(source - receiver) >= min_source_receiver_distance:
            return source, receiver
    raise RuntimeError("Could not sample source/receiver positions. Try smaller distance limits.")
