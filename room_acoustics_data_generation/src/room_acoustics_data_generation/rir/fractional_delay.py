"""Fractional-delay impulse placement."""

from __future__ import annotations

import numpy as np


def add_impulse_integer(rir: np.ndarray, sample_position: float, amplitude: float) -> None:
    idx = int(round(float(sample_position)))
    if 0 <= idx < rir.shape[0]:
        rir[idx] += amplitude


def add_impulse_linear(rir: np.ndarray, sample_position: float, amplitude: float) -> None:
    """Place an impulse by linear interpolation between neighboring samples."""
    x = float(sample_position)
    left = int(np.floor(x))
    frac = x - left
    if 0 <= left < rir.shape[0]:
        rir[left] += amplitude * (1.0 - frac)
    right = left + 1
    if 0 <= right < rir.shape[0]:
        rir[right] += amplitude * frac


def add_impulse_sinc(
    rir: np.ndarray,
    sample_position: float,
    amplitude: float,
    half_width: int = 8,
    window: str = "hann",
) -> None:
    """Place an impulse with a windowed-sinc fractional-delay kernel."""
    center = int(np.floor(sample_position))
    idx = np.arange(center - half_width + 1, center + half_width + 1)
    valid = (idx >= 0) & (idx < rir.shape[0])
    if not np.any(valid):
        return
    idx_valid = idx[valid]
    kernel = np.sinc(idx_valid - float(sample_position))
    if window == "hann":
        w = np.hanning(len(idx))
        kernel *= w[valid]
    denom = np.sum(kernel)
    if abs(denom) > 1e-12:
        kernel = kernel / denom
    rir[idx_valid] += amplitude * kernel


def place_impulse(
    rir: np.ndarray,
    sample_position: float,
    amplitude: float,
    use_fractional_delay: bool = True,
    method: str = "linear",
) -> None:
    if not use_fractional_delay:
        add_impulse_integer(rir, sample_position, amplitude)
    elif method == "linear":
        add_impulse_linear(rir, sample_position, amplitude)
    elif method == "sinc":
        add_impulse_sinc(rir, sample_position, amplitude)
    else:
        raise ValueError(f"Unknown fractional-delay method: {method}")
