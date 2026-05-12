"""Reflection-coefficient utilities."""

from __future__ import annotations

from typing import Mapping, Tuple

import numpy as np

from ..config import DataConfig, cfg_get


def sample_reflection_coefficients(config: DataConfig | Mapping, rng: np.random.Generator) -> np.ndarray:
    low, high = cfg_get(config, "reflection_coefficient_range", [0.0, 1.0])
    return rng.uniform(float(low), float(high), size=6).astype(np.float32)


def sort_reflection_coefficients(coefficients: np.ndarray) -> np.ndarray:
    return np.sort(np.asarray(coefficients, dtype=np.float32)).astype(np.float32)


def reflection_to_absorption(beta: np.ndarray) -> np.ndarray:
    beta = np.asarray(beta, dtype=np.float32)
    return (1.0 - beta**2).astype(np.float32)


def group_wall_pairs(
    coefficients: np.ndarray,
    geometry_unsorted: np.ndarray | None = None,
    sort_with_geometry: bool = True,
) -> Tuple[np.ndarray, np.ndarray | None]:
    """Group coefficients into x/y/z opposite-wall pairs.

    Coefficients are expected in [x_min, x_max, y_min, y_max, z_min, z_max].
    If `geometry_unsorted` is provided and `sort_with_geometry` is True, rows are
    reordered by ascending room dimension so that each pair remains linked to its
    sorted geometry dimension.
    """
    coeff = np.asarray(coefficients, dtype=np.float32).reshape(6)
    pairs = np.array([[coeff[0], coeff[1]], [coeff[2], coeff[3]], [coeff[4], coeff[5]]], dtype=np.float32)
    geometry_sorted = None
    if geometry_unsorted is not None:
        geom = np.asarray(geometry_unsorted, dtype=np.float32).reshape(3)
        if sort_with_geometry:
            order = np.argsort(geom)
            pairs = pairs[order]
            geometry_sorted = geom[order].astype(np.float32)
        else:
            geometry_sorted = geom.astype(np.float32)
    return np.sort(pairs, axis=1).astype(np.float32), geometry_sorted
