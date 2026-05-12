"""Synthetic data for six-wall reflection coefficient estimation."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Optional

from ..config import DataConfig, cfg_get
from ..paths import dataset_hdf5_path
from .clean_geometry import generate_clean_geometry_dataset


def generate_reflection_dataset(config: DataConfig | Mapping, output_path: Optional[str | Path] = None) -> Path:
    """Generate reflection-coefficient dataset.

    The storage schema is identical to clean geometry data and includes both
    sorted and unsorted reflection coefficients, geometry labels, and positions.
    """
    if output_path is None:
        project_root = config.project_root if isinstance(config, DataConfig) else None
        output_path = dataset_hdf5_path(str(cfg_get(config, "dataset_name", "synthetic_reflection")), str(cfg_get(config, "run_mode", "debug")), project_root)
    return generate_clean_geometry_dataset(config, output_path=output_path)
