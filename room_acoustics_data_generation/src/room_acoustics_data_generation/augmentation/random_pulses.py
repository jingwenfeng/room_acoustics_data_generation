"""Random pulse insertion/deletion augmentation."""

from __future__ import annotations

from typing import Tuple

import numpy as np


def add_delete_random_pulses(
    rir: np.ndarray,
    rng: np.random.Generator,
    sample_rate: int = 8000,
    window_seconds: float = 0.1,
    pulses_min: int = 10,
    pulses_max: int = 100,
    add_probability: float = 0.5,
) -> Tuple[np.ndarray, dict]:
    out = np.asarray(rir, dtype=np.float32).copy()
    window = min(out.shape[0], int(round(float(window_seconds) * int(sample_rate))))
    n_pulses = int(rng.integers(int(pulses_min), int(pulses_max) + 1))
    indices = rng.integers(0, max(1, window), size=n_pulses)
    peak = float(np.max(np.abs(out))) if out.size else 0.0
    added = 0
    deleted = 0
    for idx in indices:
        if rng.random() < add_probability:
            amplitude = float(rng.uniform(-0.8, 0.8) * (peak if peak > 0 else 1.0))
            out[idx] += amplitude
            added += 1
        else:
            out[idx] = 0.0
            deleted += 1
    return out.astype(np.float32), {
        "augmentation_type": "random_pulses",
        "window_seconds": float(window_seconds),
        "window_samples": int(window),
        "n_pulses": n_pulses,
        "added": added,
        "deleted": deleted,
    }
