"""Shape validation for HDF5 datasets."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Mapping

import h5py


def check_dataset_shapes(path: str | Path, expected_num_samples: int = 4096) -> Dict[str, object]:
    results: Dict[str, object] = {"path": str(path), "passed": True, "checks": {}}
    with h5py.File(path, "r") as h5:
        checks = results["checks"]
        assert isinstance(checks, dict)
        if "rirs" in h5:
            shape = tuple(h5["rirs"].shape)
            ok = len(shape) >= 2 and shape[-1] == int(expected_num_samples)
            checks["rirs_last_dim"] = {"shape": shape, "passed": ok}
            results["passed"] = bool(results["passed"] and ok)
        if "rir" in h5:
            shape = tuple(h5["rir"].shape)
            ok = len(shape) >= 1 and shape[-1] == int(expected_num_samples)
            checks["rir_last_dim"] = {"shape": shape, "passed": ok}
            results["passed"] = bool(results["passed"] and ok)
        for name in ["geometry_sorted", "geometry_unsorted"]:
            if name in h5:
                shape = tuple(h5[name].shape)
                ok = shape[-1] == 3
                checks[name] = {"shape": shape, "passed": ok}
                results["passed"] = bool(results["passed"] and ok)
        for name in ["reflection_coefficients_sorted", "reflection_coefficients_unsorted"]:
            if name in h5:
                shape = tuple(h5[name].shape)
                ok = shape[-1] == 6
                checks[name] = {"shape": shape, "passed": ok}
                results["passed"] = bool(results["passed"] and ok)
    return results
