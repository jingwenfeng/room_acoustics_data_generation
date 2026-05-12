"""Range checks for generated labels and positions."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Mapping

import h5py
import numpy as np


def _range_ok(arr: np.ndarray, low: float, high: float) -> bool:
    finite = np.isfinite(arr)
    if not np.any(finite):
        return False
    arr = arr[finite]
    return bool(np.all(arr >= low - 1e-6) and np.all(arr <= high + 1e-6))


def check_ranges(path: str | Path, config: Mapping | None = None) -> Dict[str, object]:
    config = config or {}
    room_ranges = config.get(
        "room_dimension_ranges",
        {"x": [6.0, 10.0], "y": [5.0, 8.0], "z": [4.0, 6.0]},
    )
    refl_range = config.get("reflection_coefficient_range", [0.0, 1.0])
    result: Dict[str, object] = {"path": str(path), "passed": True, "checks": {}}
    with h5py.File(path, "r") as h5:
        checks = result["checks"]
        assert isinstance(checks, dict)
        if "geometry_unsorted" in h5:
            geom = h5["geometry_unsorted"][:]
            lows = np.array([room_ranges["x"][0], room_ranges["y"][0], room_ranges["z"][0]], dtype=float)
            highs = np.array([room_ranges["x"][1], room_ranges["y"][1], room_ranges["z"][1]], dtype=float)
            finite = np.isfinite(geom)
            ok = bool(np.all((geom[finite] >= np.broadcast_to(lows, geom.shape)[finite] - 1e-6) & (geom[finite] <= np.broadcast_to(highs, geom.shape)[finite] + 1e-6))) if geom.size else True
            checks["geometry_unsorted_range"] = {"passed": ok}
            result["passed"] = bool(result["passed"] and ok)
        if "geometry_sorted" in h5:
            geom = h5["geometry_sorted"][:]
            ok_sorted = bool(np.all(np.diff(geom, axis=-1) >= -1e-6)) if geom.size else True
            checks["geometry_sorted_order"] = {"passed": ok_sorted}
            result["passed"] = bool(result["passed"] and ok_sorted)
        for name in ["reflection_coefficients_unsorted", "reflection_coefficients_sorted", "reflection_coefficients"]:
            if name in h5:
                arr = h5[name][:]
                ok = _range_ok(arr, float(refl_range[0]), float(refl_range[1]))
                checks[f"{name}_range"] = {"passed": ok}
                result["passed"] = bool(result["passed"] and ok)
        if "reflection_coefficients_sorted" in h5:
            coeff = h5["reflection_coefficients_sorted"][:]
            ok = bool(np.all(np.diff(coeff, axis=-1) >= -1e-6)) if coeff.size else True
            checks["reflection_coefficients_sorted_order"] = {"passed": ok}
            result["passed"] = bool(result["passed"] and ok)
    return result
