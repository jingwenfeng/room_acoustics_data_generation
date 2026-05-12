"""ARD-like obstacle augmentation approximation.

This is an approximation to the paper's ARD augmentation, not an exact implementation.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
from scipy.signal import lfilter


def apply_ard_like_augmentation(
    rir: np.ndarray,
    rng: np.random.Generator,
    sample_rate: int = 8000,
    scatter_pulses_min: int = 20,
    scatter_pulses_max: int = 80,
) -> Tuple[np.ndarray, dict]:
    out = np.asarray(rir, dtype=np.float32).copy()
    n = out.shape[0]
    peak = float(np.max(np.abs(out))) if out.size else 0.0

    # Randomized blockage pattern on early/mid response.
    mask = np.ones(n, dtype=np.float32)
    n_blocks = int(rng.integers(2, 6))
    blocks = []
    for _ in range(n_blocks):
        start = int(rng.integers(0, max(1, min(n, int(0.25 * sample_rate)))))
        length = int(rng.integers(8, 80))
        end = min(n, start + length)
        factor = float(rng.uniform(0.05, 0.7))
        mask[start:end] *= factor
        blocks.append([start, end, factor])
    out *= mask

    # Additional scattering-like small pulses.
    scatter_count = int(rng.integers(scatter_pulses_min, scatter_pulses_max + 1))
    idx = rng.integers(0, n, size=scatter_count)
    decay = np.exp(-idx / max(1.0, sample_rate * 0.2))
    amps = rng.normal(0.0, 0.02 * (peak if peak > 0 else 1.0), size=scatter_count) * decay
    np.add.at(out, idx, amps.astype(np.float32))

    # Smooth late reverberation perturbation.
    noise = rng.normal(0.0, 1.0, size=n).astype(np.float32)
    smooth = lfilter([0.05], [1.0, -0.95], noise).astype(np.float32)
    late_start = min(n, int(0.08 * sample_rate))
    envelope = np.zeros(n, dtype=np.float32)
    if late_start < n:
        envelope[late_start:] = np.exp(-np.arange(n - late_start) / max(1.0, sample_rate * 0.25))
    out += 0.01 * (peak if peak > 0 else 1.0) * smooth * envelope
    return out.astype(np.float32), {
        "augmentation_type": "ard_like",
        "approximation_statement": "This is an approximation to the paper's ARD augmentation, not an exact implementation.",
        "scatter_count": scatter_count,
        "blocks": blocks,
    }
