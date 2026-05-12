"""Dataset report generation."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Mapping, Optional
import json

import h5py
import numpy as np

from .shape_checks import check_dataset_shapes
from .range_checks import check_ranges
from .finite_checks import check_finite_and_energy
from .split_checks import check_splits
from ..paths import report_path, iter_hdf5_datasets


def _stats(arr: np.ndarray) -> dict:
    arr = np.asarray(arr, dtype=float)
    if arr.size == 0:
        return {}
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return {"finite_count": 0}
    return {
        "min": float(np.min(finite)),
        "max": float(np.max(finite)),
        "mean": float(np.mean(finite)),
        "std": float(np.std(finite)),
        "finite_count": int(finite.size),
    }


def summarize_hdf5(path: str | Path, max_rows: int = 512) -> Dict[str, object]:
    summary: Dict[str, object] = {"path": str(path), "storage_size_bytes": Path(path).stat().st_size, "datasets": {}}
    with h5py.File(path, "r") as h5:
        summary["attrs"] = {k: str(v) for k, v in h5.attrs.items()}
        datasets = summary["datasets"]
        assert isinstance(datasets, dict)
        for name, ds in h5.items():
            info = {"shape": tuple(ds.shape), "dtype": str(ds.dtype)}
            if ds.dtype.kind not in {"S", "U", "O"} and ds.size > 0:
                arr = ds[: min(max_rows, ds.shape[0])] if ds.ndim > 0 else ds[()]
                if name in {"geometry_sorted", "geometry_unsorted"}:
                    info["room_dimension_statistics"] = _stats(arr)
                elif "reflection" in name:
                    info["reflection_coefficient_statistics"] = _stats(arr)
                elif name in {"rirs", "rir_fullband", "rirs_augmented", "rirs_clean"}:
                    energy = np.sum(np.asarray(arr, dtype=float) ** 2, axis=-1)
                    info["rir_energy_statistics"] = _stats(energy)
            datasets[name] = info
    return summary


def validate_dataset(path: str | Path, config: Optional[Mapping] = None) -> Dict[str, object]:
    config = config or {}
    expected_num_samples = int(config.get("num_samples", 4096))
    return {
        "shape_checks": check_dataset_shapes(path, expected_num_samples=expected_num_samples),
        "range_checks": check_ranges(path, config=config),
        "finite_checks": check_finite_and_energy(path, max_rows=512),
        "split_checks": check_splits(path, split_ratio=config.get("split_ratio", None)),
    }


def generate_dataset_report(
    path: str | Path,
    dataset_name: str,
    run_mode: str,
    config: Optional[Mapping] = None,
    project_root: Optional[str | Path] = None,
) -> Path:
    summary = summarize_hdf5(path)
    validation = validate_dataset(path, config=config)
    passed = all(v.get("passed", False) for v in validation.values())
    lines = [
        f"# Dataset report: {dataset_name} ({run_mode})",
        "",
        f"Storage path: `{path}`",
        f"Storage size: {summary['storage_size_bytes']} bytes",
        f"Validation passed: **{passed}**",
        "",
        "## Dataset summary",
        "",
        "```json",
        json.dumps(summary, indent=2, default=str),
        "```",
        "",
        "## Validation summary",
        "",
        "```json",
        json.dumps(validation, indent=2, default=str),
        "```",
    ]
    p = report_path(dataset_name, run_mode, project_root=project_root)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(lines), encoding="utf-8")
    return p


def generate_combined_validation_report(project_root: Optional[str | Path] = None) -> Path:
    paths = list(iter_hdf5_datasets(project_root))
    lines = ["# Combined validation report", ""]
    all_ok = True
    for path in paths:
        validation = validate_dataset(path)
        ok = all(v.get("passed", False) for v in validation.values())
        all_ok = all_ok and ok
        lines.append(f"## {path.name}")
        lines.append(f"Path: `{path}`")
        lines.append(f"Passed: **{ok}**")
        lines.append("```json")
        lines.append(json.dumps(validation, indent=2, default=str))
        lines.append("```")
        lines.append("")
    if not paths:
        lines.append("No HDF5 datasets found.")
    lines.insert(2, f"Overall passed: **{all_ok if paths else False}**\n")
    from ..paths import output_path

    p = output_path("dataset_reports", "combined_validation_report.md", project_root=project_root, create=True)
    p.write_text("\n".join(lines), encoding="utf-8")
    return p
