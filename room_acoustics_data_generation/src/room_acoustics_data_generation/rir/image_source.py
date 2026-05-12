"""Custom image-source method simulator for rectangular rooms.

The paper defines image source positions as
(q*x_s + 2*m_x*L_x, j*y_s + 2*m_y*L_y, k*z_s + 2*m_z*L_z), where q, j, k in
{-1, 1} and m_x, m_y, m_z range from -N to N. This module implements that
enumeration and adds impulses according to path distance, reflection-coefficient
products, and inverse-distance propagation attenuation.

Wall-hit counting note
----------------------
Exact hit counting for arbitrary image indices can be subtle. We use the common
shoebox approximation for the image-source index in one dimension:
- sign = +1, m = 0 is the direct dimension with zero wall hits.
- sign = +1 has 2*abs(m) wall hits, split evenly across the two walls.
- sign = -1 has 2*abs(m)+1 wall hits. The extra hit is assigned to the wall on
  the side implied by the image-source shift sign.
This is documented in every assumptions report and is configurable by replacing
this backend.
"""

from __future__ import annotations

from itertools import product
from typing import Dict, Iterator, Tuple

import numpy as np

from .fractional_delay import place_impulse


def normalize_rir(rir: np.ndarray, method: str = "peak") -> np.ndarray:
    method = (method or "none").lower()
    if method == "none":
        return rir
    if method == "peak":
        peak = float(np.max(np.abs(rir)))
        if peak > 1e-12:
            return rir / peak
        return rir
    if method == "rms":
        rms = float(np.sqrt(np.mean(rir**2)))
        if rms > 1e-12:
            return rir / rms
        return rir
    raise ValueError(f"Unknown RIR normalization method: {method}")


def _counts_for_dimension(m: int, sign: int) -> Tuple[int, int]:
    """Return approximate counts for (low_wall, high_wall)."""
    a = abs(int(m))
    if sign == 1:
        return a, a
    if m >= 0:
        return a + 1, a
    return a, a + 1


def enumerate_image_sources(
    room_dimensions: np.ndarray,
    source_position: np.ndarray,
    reflection_order: int,
) -> Iterator[Tuple[np.ndarray, np.ndarray, Tuple[int, int, int], Tuple[int, int, int]]]:
    Lx, Ly, Lz = np.asarray(room_dimensions, dtype=float)
    xs, ys, zs = np.asarray(source_position, dtype=float)
    order = int(reflection_order)
    for mx, my, mz in product(range(-order, order + 1), repeat=3):
        for q, j, k in product((-1, 1), repeat=3):
            image = np.array(
                [q * xs + 2 * mx * Lx, j * ys + 2 * my * Ly, k * zs + 2 * mz * Lz],
                dtype=float,
            )
            cx_low, cx_high = _counts_for_dimension(mx, q)
            cy_low, cy_high = _counts_for_dimension(my, j)
            cz_low, cz_high = _counts_for_dimension(mz, k)
            counts = np.array([cx_low, cx_high, cy_low, cy_high, cz_low, cz_high], dtype=int)
            yield image, counts, (mx, my, mz), (q, j, k)


def generate_rir_custom(
    room_dimensions,
    source_position,
    receiver_position,
    reflection_coefficients,
    sample_rate: int = 8000,
    num_samples: int = 4096,
    sound_speed: float = 340.0,
    reflection_order: int = 3,
    use_fractional_delay: bool = True,
    normalization: str = "peak",
    fractional_delay_method: str = "linear",
    attenuation: str = "inverse_distance_4pi",
    return_paths: bool = False,
) -> Tuple[np.ndarray, Dict]:
    """Generate a mono RIR using the custom image-source simulator."""
    room_dimensions = np.asarray(room_dimensions, dtype=float).reshape(3)
    source_position = np.asarray(source_position, dtype=float).reshape(3)
    receiver_position = np.asarray(receiver_position, dtype=float).reshape(3)
    beta = np.asarray(reflection_coefficients, dtype=float).reshape(6)

    if np.any(room_dimensions <= 0):
        raise ValueError("room_dimensions must be positive.")
    if np.any(beta < 0):
        raise ValueError("reflection_coefficients must be non-negative.")

    rir = np.zeros(int(num_samples), dtype=np.float64)
    path_records = []
    n_paths = 0
    n_used = 0
    for image_pos, counts, m_idx, signs in enumerate_image_sources(
        room_dimensions, source_position, int(reflection_order)
    ):
        n_paths += 1
        distance = float(np.linalg.norm(image_pos - receiver_position))
        if distance <= 1e-9:
            continue
        arrival_sample = distance / float(sound_speed) * float(sample_rate)
        if arrival_sample < 0 or arrival_sample >= int(num_samples) + 1:
            continue
        reflection_gain = float(np.prod(np.power(beta, counts)))
        if attenuation == "inverse_distance_4pi":
            propagation_gain = 1.0 / (4.0 * np.pi * distance)
        elif attenuation == "inverse_distance":
            propagation_gain = 1.0 / distance
        elif attenuation == "none":
            propagation_gain = 1.0
        else:
            raise ValueError(f"Unknown attenuation mode: {attenuation}")
        amplitude = reflection_gain * propagation_gain
        place_impulse(
            rir,
            arrival_sample,
            amplitude,
            use_fractional_delay=bool(use_fractional_delay),
            method=fractional_delay_method,
        )
        n_used += 1
        if return_paths:
            path_records.append(
                {
                    "image_position": image_pos.astype(float).tolist(),
                    "wall_counts": counts.astype(int).tolist(),
                    "m_index": list(map(int, m_idx)),
                    "signs": list(map(int, signs)),
                    "distance": distance,
                    "arrival_sample": float(arrival_sample),
                    "amplitude": float(amplitude),
                }
            )
    rir = normalize_rir(rir, normalization).astype(np.float32)
    metadata = {
        "backend": "custom_image_source",
        "reflection_order": int(reflection_order),
        "num_enumerated_paths": int(n_paths),
        "num_used_paths": int(n_used),
        "normalization": normalization,
        "attenuation": attenuation,
        "wall_counting": "approximate shoebox image-index counting",
    }
    if return_paths:
        metadata["paths"] = path_records
    return rir, metadata
