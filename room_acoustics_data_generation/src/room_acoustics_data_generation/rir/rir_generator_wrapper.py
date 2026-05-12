"""Wrapper around the optional external `rir-generator` package.

The external package interface can vary by version and generally does not expose
six independent wall coefficients in the same way as this project needs. This
wrapper attempts to use it only when possible; otherwise it falls back to the
custom image-source simulator with a clear warning in metadata.
"""

from __future__ import annotations

import inspect
import warnings
from typing import Dict, Tuple

import numpy as np

from .image_source import generate_rir_custom


class RIRGeneratorUnavailable(RuntimeError):
    pass


def _import_external():
    try:
        import rir_generator as rirgen  # type: ignore

        return rirgen
    except Exception as exc:  # pragma: no cover - depends on optional package
        raise RIRGeneratorUnavailable(str(exc)) from exc


def external_supports_six_wall_coefficients() -> bool:
    try:
        rirgen = _import_external()
        sig = inspect.signature(rirgen.generate)
        params = set(sig.parameters)
        return "beta" in params or "reflection_coefficients" in params
    except Exception:
        return False


def generate_rir_external(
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
    fractional_delay_method: str = "linear",
    attenuation: str = "inverse_distance_4pi",
) -> Tuple[np.ndarray, Dict]:
    """Generate an RIR with external package or fallback.

    The return contract matches the project backend: `(rir float32[num_samples], metadata)`.
    """
    try:
        rirgen = _import_external()
    except RIRGeneratorUnavailable as exc:
        warnings.warn(f"rir-generator is unavailable; using custom backend. Reason: {exc}")
        rir, meta = generate_rir_custom(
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
        meta["external_fallback_reason"] = str(exc)
        return rir, meta

    beta = np.asarray(reflection_coefficients, dtype=float).reshape(6)
    if np.max(beta) - np.min(beta) > 1e-8 and not external_supports_six_wall_coefficients():
        warnings.warn(
            "External rir-generator does not appear to support six independent wall coefficients; "
            "using custom backend."
        )
        rir, meta = generate_rir_custom(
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
        meta["external_fallback_reason"] = "six_wall_coefficients_not_supported"
        return rir, meta

    try:  # pragma: no cover - optional package behavior differs by version
        # Most versions expose generate(c, fs, r, s, L, beta/reverberation_time, nsample, ...)
        sig = inspect.signature(rirgen.generate)
        kwargs = {}
        for name in sig.parameters:
            if name in {"c", "sound_speed"}:
                kwargs[name] = sound_speed
            elif name in {"fs", "sample_rate"}:
                kwargs[name] = sample_rate
            elif name in {"r", "receiver"}:
                kwargs[name] = np.asarray(receiver_position, dtype=float).reshape(1, 3)
            elif name in {"s", "source"}:
                kwargs[name] = np.asarray(source_position, dtype=float).reshape(3)
            elif name in {"L", "room_dimensions"}:
                kwargs[name] = np.asarray(room_dimensions, dtype=float).reshape(3)
            elif name in {"nsample", "num_samples"}:
                kwargs[name] = int(num_samples)
            elif name in {"mtype"}:
                kwargs[name] = "omnidirectional"
            elif name in {"order", "reflection_order"}:
                kwargs[name] = int(reflection_order)
            elif name in {"beta", "reflection_coefficients"}:
                kwargs[name] = beta
        raw = rirgen.generate(**kwargs)
        arr = np.asarray(raw, dtype=np.float32).squeeze()
        if arr.shape[0] < num_samples:
            arr = np.pad(arr, (0, int(num_samples) - arr.shape[0]))
        arr = arr[: int(num_samples)]
        # External packages may not normalize the same way; use custom normalizer.
        from .image_source import normalize_rir

        arr = normalize_rir(arr.astype(np.float64), normalization).astype(np.float32)
        return arr, {"backend": "rir_generator", "external_kwargs": sorted(kwargs)}
    except Exception as exc:
        warnings.warn(f"External rir-generator failed; using custom backend. Reason: {exc}")
        rir, meta = generate_rir_custom(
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
        meta["external_fallback_reason"] = str(exc)
        return rir, meta
