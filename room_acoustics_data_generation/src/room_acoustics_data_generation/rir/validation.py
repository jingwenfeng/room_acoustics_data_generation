"""Validation helpers for generated RIRs."""

from __future__ import annotations

import numpy as np


def validate_rir(
    rir: np.ndarray,
    expected_num_samples: int = 4096,
    require_nonzero: bool = True,
    direct_path_sample: float | None = None,
) -> dict:
    rir = np.asarray(rir)
    result = {
        "shape_ok": tuple(rir.shape) == (int(expected_num_samples),),
        "finite_ok": bool(np.all(np.isfinite(rir))),
        "nonzero_energy_ok": bool(np.sum(rir.astype(float) ** 2) > 0.0),
        "expected_num_samples": int(expected_num_samples),
        "actual_shape": tuple(rir.shape),
    }
    if direct_path_sample is not None:
        idx = int(round(direct_path_sample))
        window = rir[max(0, idx - 2) : min(rir.shape[0], idx + 3)]
        result["direct_path_window_energy"] = float(np.sum(window.astype(float) ** 2))
        result["direct_path_sanity_ok"] = bool(result["direct_path_window_energy"] > 0.0)
    if require_nonzero:
        result["passed"] = bool(result["shape_ok"] and result["finite_ok"] and result["nonzero_energy_ok"])
    else:
        result["passed"] = bool(result["shape_ok"] and result["finite_ok"])
    return result
