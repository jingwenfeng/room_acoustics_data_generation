"""YAML config loading and validation."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, MutableMapping, Optional
import copy
import json

import yaml

from .paths import config_path, find_project_root


@dataclass
class DataConfig:
    """Thin dataclass wrapper around a merged config dictionary."""

    raw: Dict[str, Any]
    project_root: Path
    source_files: list[str] = field(default_factory=list)

    def __getitem__(self, key: str) -> Any:
        return self.raw[key]

    def __contains__(self, key: str) -> bool:
        return key in self.raw

    def get(self, key: str, default: Any = None) -> Any:
        return self.raw.get(key, default)

    @property
    def dataset_name(self) -> str:
        return str(self.raw.get("dataset_name", "dataset"))

    @property
    def run_mode(self) -> str:
        return str(self.raw.get("run_mode", "debug"))

    def dotted(self, path: str, default: Any = None) -> Any:
        """Get a nested value with dotted syntax, e.g. `storage.chunk_size`."""
        current: Any = self.raw
        for part in path.split("."):
            if not isinstance(current, Mapping) or part not in current:
                return default
            current = current[part]
        return current

    def to_dict(self) -> Dict[str, Any]:
        return copy.deepcopy(self.raw)

    def pretty_json(self) -> str:
        return json.dumps(self.raw, indent=2, sort_keys=True, default=str)


def cfg_get(config: DataConfig | Mapping[str, Any], path: str, default: Any = None) -> Any:
    if isinstance(config, DataConfig):
        return config.dotted(path, default)
    current: Any = config
    for part in path.split("."):
        if not isinstance(current, Mapping) or part not in current:
            return default
        current = current[part]
    return current


def load_yaml(path: str | Path) -> Dict[str, Any]:
    p = Path(path)
    with p.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"YAML file {p} must contain a mapping at top level.")
    return data


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> Dict[str, Any]:
    """Recursively merge override into base without mutating inputs."""
    merged: Dict[str, Any] = copy.deepcopy(dict(base))
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def validate_required(config: Mapping[str, Any], required: Optional[Iterable[str]] = None) -> None:
    required = required or [
        "run_mode",
        "sample_rate",
        "num_samples",
        "sound_speed",
        "room_dimension_ranges",
        "reflection_coefficient_range",
        "positions",
        "storage",
    ]
    missing = [key for key in required if key not in config]
    if missing:
        raise ValueError(f"Config is missing required fields: {missing}")

    sr = config.get("sample_rate")
    ns = config.get("num_samples")
    if int(sr) <= 0 or int(ns) <= 0:
        raise ValueError("sample_rate and num_samples must be positive.")

    split = config.get("split_ratio", {})
    if split:
        total = sum(float(v) for v in split.values())
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"split_ratio values must sum to 1.0, got {total}")


def _mode_config_name(run_mode: str) -> str:
    if run_mode in {"debug", "data_debug"}:
        return "data_debug.yaml"
    if run_mode in {"paper_full", "full", "data_paper_full"}:
        return "data_paper_full.yaml"
    raise ValueError("run_mode must be 'debug' or 'paper_full'.")


def load_config(
    config_name_or_path: str | Path,
    run_mode: str = "debug",
    project_root: Optional[str | Path] = None,
    overrides: Optional[Mapping[str, Any]] = None,
) -> DataConfig:
    """Load a dataset config merged with the selected mode config.

    Examples
    --------
    `load_config("synthetic_clean.yaml", run_mode="debug")` reads
    `configs/data_debug.yaml` and `configs/synthetic_clean.yaml`, then merges
    the latter over the former.
    """
    root = find_project_root(project_root)
    dataset_cfg_path = config_path(config_name_or_path, root)
    dataset_cfg = load_yaml(dataset_cfg_path)

    # If the user loads a global mode config directly, do not merge it again.
    if dataset_cfg_path.name in {"data_debug.yaml", "data_paper_full.yaml"}:
        merged = dataset_cfg
        source_files = [str(dataset_cfg_path)]
    else:
        mode_path = config_path(_mode_config_name(run_mode), root)
        mode_cfg = load_yaml(mode_path)
        merged = deep_merge(mode_cfg, dataset_cfg)
        source_files = [str(mode_path), str(dataset_cfg_path)]

    if overrides:
        merged = deep_merge(merged, overrides)

    validate_required(merged)
    return DataConfig(raw=merged, project_root=root, source_files=source_files)


def load_many(config_names: Iterable[str | Path], run_mode: str = "debug", project_root: Optional[str | Path] = None) -> list[DataConfig]:
    return [load_config(name, run_mode=run_mode, project_root=project_root) for name in config_names]
