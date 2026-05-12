"""RIR backend selector."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

from .image_source import generate_rir_custom
from .rir_generator_wrapper import generate_rir_external


def generate_rir(
    room_dimensions,
    source_position,
    receiver_position,
    reflection_coefficients,
    sample_rate: int,
    num_samples: int,
    sound_speed: float,
    reflection_order: int,
    use_fractional_delay: bool,
    normalization: str,
    backend: str = "custom",
    fractional_delay_method: str = "linear",
    attenuation: str = "inverse_distance_4pi",
) -> Tuple[np.ndarray, Dict]:
    """Generate one RIR and return `(rir, metadata)`.

    Parameters match the prompt-specified contract, with additional optional
    backend/fractional-delay/attenuation controls.
    """
    backend = (backend or "custom").lower().replace("_", "-")
    if backend in {"custom", "image-source", "custom-image-source"}:
        return generate_rir_custom(
            room_dimensions,
            source_position,
            receiver_position,
            reflection_coefficients,
            sample_rate=sample_rate,
            num_samples=num_samples,
            sound_speed=sound_speed,
            reflection_order=reflection_order,
            use_fractional_delay=use_fractional_delay,
            normalization=normalization,
            fractional_delay_method=fractional_delay_method,
            attenuation=attenuation,
        )
    if backend in {"rir-generator", "external"}:
        return generate_rir_external(
            room_dimensions,
            source_position,
            receiver_position,
            reflection_coefficients,
            sample_rate=sample_rate,
            num_samples=num_samples,
            sound_speed=sound_speed,
            reflection_order=reflection_order,
            use_fractional_delay=use_fractional_delay,
            normalization=normalization,
            fractional_delay_method=fractional_delay_method,
            attenuation=attenuation,
        )
    raise ValueError(f"Unknown RIR backend: {backend}")
