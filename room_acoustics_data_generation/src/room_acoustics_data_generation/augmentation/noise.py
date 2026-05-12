"""Gaussian white-noise augmentation."""

from __future__ import annotations

from typing import Tuple

import numpy as np


def add_gaussian_noise(
    rir: np.ndarray,
    rng: np.random.Generator,
    snr_db_range: tuple[float, float] = (30.0, 50.0),
) -> Tuple[np.ndarray, dict]:
    rir = np.asarray(rir, dtype=np.float32)
    snr_db = float(rng.uniform(float(snr_db_range[0]), float(snr_db_range[1])))
    signal_power = float(np.mean(rir.astype(float) ** 2))
    if signal_power <= 1e-20:
        noise = np.zeros_like(rir)
        noise_power = 0.0
    else:
        noise_power = signal_power / (10.0 ** (snr_db / 10.0))
        noise = rng.normal(0.0, np.sqrt(noise_power), size=rir.shape).astype(np.float32)
    return (rir + noise).astype(np.float32), {
        "augmentation_type": "gaussian_noise",
        "snr_db": snr_db,
        "signal_power": signal_power,
        "noise_power": float(noise_power),
    }
