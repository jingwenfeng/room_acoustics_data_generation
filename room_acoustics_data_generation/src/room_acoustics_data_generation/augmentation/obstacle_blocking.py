"""Approximate obstacle-blocking augmentation.

This module models a rectangular obstacle as a quadrilateral in 3D. The blocked
region is the pyramid-like cone from the receiver through the obstacle face and
out to infinity. A point is inside the pyramid when it lies on the inside side of
all side faces, tested with normal vectors and dot products.

When the true image-source metadata is unavailable, the augmentation extracts
early peaks from the RIR and assigns them deterministic pseudo image-source
locations along random rays. This is an approximation intended to mimic blocked
reflected pulses, not a physically exact obstacle simulator.
"""

from __future__ import annotations

from typing import Iterable, Tuple

import numpy as np


def rectangle_vertices(center: np.ndarray, width: float, height: float, normal_axis: int = 0) -> np.ndarray:
    center = np.asarray(center, dtype=float).reshape(3)
    axes = [0, 1, 2]
    axes.remove(int(normal_axis))
    vertices = []
    for s1, s2 in [(-1, -1), (1, -1), (1, 1), (-1, 1)]:
        v = center.copy()
        v[axes[0]] += s1 * width / 2.0
        v[axes[1]] += s2 * height / 2.0
        vertices.append(v)
    return np.asarray(vertices, dtype=float)


def point_inside_pyramid(point: np.ndarray, receiver: np.ndarray, obstacle_vertices: np.ndarray) -> bool:
    point = np.asarray(point, dtype=float).reshape(3)
    receiver = np.asarray(receiver, dtype=float).reshape(3)
    vertices = np.asarray(obstacle_vertices, dtype=float).reshape(-1, 3)
    centroid = vertices.mean(axis=0)
    for a, b in zip(vertices, np.roll(vertices, -1, axis=0)):
        normal = np.cross(a - receiver, b - receiver)
        # Orient normal so the obstacle centroid is inside.
        if np.dot(normal, centroid - receiver) < 0:
            normal = -normal
        if np.dot(normal, point - receiver) < 0:
            return False
    # Require the point to be in front of the obstacle plane from the receiver.
    obstacle_normal = np.cross(vertices[1] - vertices[0], vertices[2] - vertices[1])
    if np.dot(obstacle_normal, centroid - receiver) < 0:
        obstacle_normal = -obstacle_normal
    return bool(np.dot(obstacle_normal, point - centroid) >= -1e-9)


def _early_peak_indices(rir: np.ndarray, sample_rate: int, window_seconds: float = 0.1, max_peaks: int = 128) -> np.ndarray:
    window = min(rir.shape[0], int(round(window_seconds * sample_rate)))
    x = np.abs(rir[:window])
    if x.size == 0 or np.max(x) <= 0:
        return np.array([], dtype=int)
    threshold = max(1e-8, 0.05 * float(np.max(x)))
    candidates = np.flatnonzero(x >= threshold)
    if candidates.size > max_peaks:
        order = np.argsort(x[candidates])[-max_peaks:]
        candidates = candidates[order]
    return np.sort(candidates.astype(int))


def apply_obstacle_blocking(
    rir: np.ndarray,
    rng: np.random.Generator,
    sample_rate: int = 8000,
    sound_speed: float = 340.0,
    room_dimensions: np.ndarray | None = None,
    receiver_position: np.ndarray | None = None,
    attenuation: float = 0.1,
    window_seconds: float = 0.1,
) -> Tuple[np.ndarray, dict]:
    out = np.asarray(rir, dtype=np.float32).copy()
    room = np.asarray(room_dimensions if room_dimensions is not None else [8.0, 6.0, 4.0], dtype=float)
    receiver = np.asarray(receiver_position if receiver_position is not None else room / 2.0, dtype=float)
    center = rng.uniform(0.25 * room, 0.75 * room)
    width = float(rng.uniform(0.3, min(2.0, max(0.4, room[1] / 2))))
    height = float(rng.uniform(0.3, min(2.0, max(0.4, room[2] / 2))))
    vertices = rectangle_vertices(center, width, height, normal_axis=0)

    peaks = _early_peak_indices(out, sample_rate, window_seconds=window_seconds)
    blocked = []
    for idx in peaks:
        distance = idx / float(sample_rate) * float(sound_speed)
        direction = rng.normal(size=3)
        norm = np.linalg.norm(direction)
        if norm <= 1e-12:
            continue
        point = receiver + direction / norm * max(distance, 1e-6)
        if point_inside_pyramid(point, receiver, vertices):
            out[idx] *= float(attenuation)
            blocked.append(int(idx))
    return out.astype(np.float32), {
        "augmentation_type": "obstacle_blocking",
        "attenuation": float(attenuation),
        "blocked_peak_count": len(blocked),
        "blocked_peak_indices_first_20": blocked[:20],
        "obstacle_center": center.tolist(),
        "obstacle_width": width,
        "obstacle_height": height,
        "approximation": "pyramid-blocked early-peak attenuation",
    }
