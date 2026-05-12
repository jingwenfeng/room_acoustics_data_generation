"""Declarative paper-derived data-generation specifications.

No executable generation logic is stored here. Values in this file are used by
configs, reports, and notebooks to keep paper-derived parameters separate from
engineering defaults and documented assumptions.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple

from .constants import (
    DEFAULT_RIR_LENGTH,
    DEFAULT_SAMPLE_RATE,
    DEFAULT_SOUND_SPEED,
    PAPER_REFLECTION_COEFFICIENT_RANGE,
    PAPER_ROOM_DIMENSION_RANGES,
    PAPER_SPLIT_RATIO,
    PAPER_SYNTHETIC_SIZE,
)


@dataclass(frozen=True)
class PaperDataSpec:
    synthetic_dataset_size: int
    sample_rate: int
    num_samples: int
    sound_speed: float
    room_dimension_ranges: Dict[str, Tuple[float, float]]
    reflection_coefficient_range: Tuple[float, float]
    split_ratio: Dict[str, float]
    frequency_bands_hz: Dict[str, Tuple[float, float]]
    chebyshev_order: int
    chebyshev_ripple_db: float
    averaging_rirs_per_room: int
    augmentation_definitions: Dict[str, str]
    real_room_selection_logic: Dict[str, List[str]]


PAPER_DATA_SPEC = PaperDataSpec(
    synthetic_dataset_size=PAPER_SYNTHETIC_SIZE,
    sample_rate=DEFAULT_SAMPLE_RATE,
    num_samples=DEFAULT_RIR_LENGTH,
    sound_speed=DEFAULT_SOUND_SPEED,
    room_dimension_ranges=PAPER_ROOM_DIMENSION_RANGES,
    reflection_coefficient_range=PAPER_REFLECTION_COEFFICIENT_RANGE,
    split_ratio=PAPER_SPLIT_RATIO,
    frequency_bands_hz={
        "lowpass_0_1000": (0.0, 1000.0),
        "bandpass_1000_2000": (1000.0, 2000.0),
        "highpass_2000_4000": (2000.0, 4000.0),
    },
    chebyshev_order=10,
    chebyshev_ripple_db=1.0,
    averaging_rirs_per_room=16,
    augmentation_definitions={
        "gaussian_noise": "Add Gaussian white noise with SNR uniformly sampled from 30 to 50 dB.",
        "random_pulses": "Randomly add/delete 10 to 100 pulses in the first 0.1 seconds.",
        "obstacle_blocking": "Approximate obstacle blocking by suppressing early reflected pulses.",
        "ard_like": "Documented approximation to ARD-style obstacle data; not exact ARD.",
    },
    real_room_selection_logic={
        "exclude_keywords": ["conference", "lecture"],
        "selected_keywords": ["hotel", "meeting", "office", "staircase"],
    },
)

CONFIGURABLE_ASSUMPTIONS = [
    "The paper does not specify the image-source reflection order; it is configurable.",
    "The paper does not specify minimum source/receiver wall distance; it is configurable.",
    "The paper does not specify minimum source-receiver distance; it is configurable.",
    "RIR normalization is configurable; peak normalization is the default for numerical stability.",
    "Fractional-delay placement is configurable; linear interpolation is the default.",
    "The custom image-source backend is the default because it supports six separate wall coefficients.",
    "Wall coefficients are ordered as [x_min, x_max, y_min, y_max, z_min, z_max].",
    "Propagation attenuation defaults to inverse distance divided by 4π.",
    "ARD-like augmentation is an approximation to the paper's ARD transition data, not an exact implementation.",
]


def as_dict() -> dict:
    """Return a JSON-serializable paper spec dictionary."""
    return asdict(PAPER_DATA_SPEC)


def assumptions_text() -> str:
    """Return the assumptions section used in generated reports."""
    lines = ["# Assumptions", ""]
    for item in CONFIGURABLE_ASSUMPTIONS:
        lines.append(f"- {item}")
    return "\n".join(lines) + "\n"
