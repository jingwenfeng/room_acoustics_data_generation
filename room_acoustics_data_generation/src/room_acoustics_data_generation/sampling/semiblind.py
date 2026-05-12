"""Semi-blind source/receiver sampling."""

from __future__ import annotations

from typing import Mapping, Tuple

import numpy as np

from ..config import DataConfig, cfg_get
from .positions import sample_with_fixed_relative_vector


def sample_semiblind_source_receiver(
    room_dimensions: np.ndarray,
    config: DataConfig | Mapping,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample a source and receiver with fixed relative relationship."""
    rel = np.asarray(cfg_get(config, "semiblind.relative_vector", [1.0, 0.75, 0.0]), dtype=np.float32)
    return sample_with_fixed_relative_vector(room_dimensions, rel, config, rng)
