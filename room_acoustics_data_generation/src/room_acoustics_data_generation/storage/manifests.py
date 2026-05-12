"""Dataset manifest and assumptions report utilities."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional
import json

from ..paper_specs import CONFIGURABLE_ASSUMPTIONS, assumptions_text
from ..paths import manifest_path, output_path


def json_default(obj: Any):
    try:
        import numpy as np

        if isinstance(obj, (np.integer, np.floating)):
            return obj.item()
        if isinstance(obj, np.ndarray):
            return obj.tolist()
    except Exception:
        pass
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)


def create_manifest(
    dataset_name: str,
    run_mode: str,
    config: Mapping[str, Any],
    storage_path: str | Path,
    num_samples: int,
    rir_shape: tuple[int, ...],
    extra: Optional[Mapping[str, Any]] = None,
) -> dict:
    manifest = {
        "dataset_name": dataset_name,
        "run_mode": run_mode,
        "number_of_samples": int(num_samples),
        "rir_shape": tuple(rir_shape),
        "sample_rate": int(config.get("sample_rate", 8000)),
        "rir_length": int(config.get("num_samples", 4096)),
        "sound_speed": float(config.get("sound_speed", 340.0)),
        "room_dimension_ranges": config.get("room_dimension_ranges"),
        "reflection_coefficient_range": config.get("reflection_coefficient_range"),
        "split_ratio": config.get("split_ratio"),
        "random_seed": config.get("random_seed"),
        "generation_backend": config.get("backend", "custom"),
        "storage_path": str(storage_path),
        "assumptions": list(config.get("assumptions", [])) + CONFIGURABLE_ASSUMPTIONS,
        "date_generated_utc": datetime.now(timezone.utc).isoformat(),
    }
    if extra:
        manifest.update(extra)
    return manifest


def write_manifest(
    manifest: Mapping[str, Any],
    dataset_name: Optional[str] = None,
    run_mode: Optional[str] = None,
    project_root: Optional[str | Path] = None,
) -> Path:
    dataset_name = dataset_name or str(manifest.get("dataset_name", "dataset"))
    run_mode = run_mode or str(manifest.get("run_mode", "debug"))
    p = manifest_path(dataset_name, run_mode, project_root=project_root)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(manifest, indent=2, default=json_default), encoding="utf-8")
    return p


def write_assumptions_report(project_root: Optional[str | Path] = None, extra: Optional[list[str]] = None) -> Path:
    p = output_path("dataset_reports", "assumptions_report.md", project_root=project_root, create=True)
    text = assumptions_text()
    if extra:
        text += "\n## Dataset-specific assumptions\n\n" + "\n".join(f"- {item}" for item in extra) + "\n"
    p.write_text(text, encoding="utf-8")
    return p
