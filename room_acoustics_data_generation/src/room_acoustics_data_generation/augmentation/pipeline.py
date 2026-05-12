"""Configurable augmentation pipeline."""

from __future__ import annotations

from typing import Mapping, Tuple

import numpy as np

from ..config import DataConfig, cfg_get
from .noise import add_gaussian_noise
from .random_pulses import add_delete_random_pulses
from .obstacle_blocking import apply_obstacle_blocking
from .ard_like import apply_ard_like_augmentation


def enabled_augmentations(config: DataConfig | Mapping) -> list[str]:
    names = []
    if cfg_get(config, "augmentation.gaussian_noise", True):
        names.append("gaussian_noise")
    if cfg_get(config, "augmentation.random_pulses", True):
        names.append("random_pulses")
    if cfg_get(config, "augmentation.obstacle_blocking", True):
        names.append("obstacle_blocking")
    if cfg_get(config, "augmentation.ard_like", True):
        names.append("ard_like")
    return names


def apply_augmentation(
    rir: np.ndarray,
    config: DataConfig | Mapping,
    rng: np.random.Generator,
    augmentation_type: str | None = None,
    room_dimensions: np.ndarray | None = None,
    receiver_position: np.ndarray | None = None,
) -> Tuple[np.ndarray, dict]:
    options = enabled_augmentations(config)
    if not options:
        return np.asarray(rir, dtype=np.float32).copy(), {"augmentation_type": "none"}
    aug = augmentation_type or str(rng.choice(options))
    sample_rate = int(cfg_get(config, "sample_rate", 8000))
    if aug == "gaussian_noise":
        return add_gaussian_noise(
            rir,
            rng,
            snr_db_range=tuple(cfg_get(config, "augmentation.snr_db_range", [30.0, 50.0])),
        )
    if aug == "random_pulses":
        return add_delete_random_pulses(
            rir,
            rng,
            sample_rate=sample_rate,
            window_seconds=float(cfg_get(config, "augmentation.pulse_window_seconds", 0.1)),
            pulses_min=int(cfg_get(config, "augmentation.pulses_min", 10)),
            pulses_max=int(cfg_get(config, "augmentation.pulses_max", 100)),
        )
    if aug == "obstacle_blocking":
        return apply_obstacle_blocking(
            rir,
            rng,
            sample_rate=sample_rate,
            sound_speed=float(cfg_get(config, "sound_speed", 340.0)),
            room_dimensions=room_dimensions,
            receiver_position=receiver_position,
            attenuation=float(cfg_get(config, "augmentation.obstacle_attenuation", 0.1)),
            window_seconds=float(cfg_get(config, "augmentation.pulse_window_seconds", 0.1)),
        )
    if aug == "ard_like":
        return apply_ard_like_augmentation(rir, rng, sample_rate=sample_rate)
    raise ValueError(f"Unknown augmentation type: {aug}")
