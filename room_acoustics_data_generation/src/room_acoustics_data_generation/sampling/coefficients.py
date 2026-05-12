"""Reflection-coefficient sampling."""

from __future__ import annotations

from typing import Mapping

import numpy as np

from ..config import DataConfig, cfg_get


def sample_reflection_coefficients(config: DataConfig | Mapping, rng: np.random.Generator) -> np.ndarray:
    low, high = cfg_get(config, "reflection_coefficient_range", [0.0, 1.0])
    return rng.uniform(float(low), float(high), size=6).astype(np.float32)


def sort_reflection_coefficients(coefficients: np.ndarray) -> np.ndarray:
    return np.sort(np.asarray(coefficients, dtype=np.float32)).astype(np.float32)


def sample_reflection_batch(config: DataConfig | Mapping, n: int, rng: np.random.Generator) -> np.ndarray:
    return np.stack([sample_reflection_coefficients(config, rng) for _ in range(int(n))]).astype(np.float32)
