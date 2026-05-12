from __future__ import annotations

from typing import Any

import numpy as np


def _import_pyroomacoustics():
    try:
        import pyroomacoustics as pra
    except ImportError as exc:
        raise ImportError(
            "pyroomacoustics is not installed. Run: pip install pyroomacoustics"
        ) from exc
    return pra


def trim_or_pad(signal: np.ndarray, num_samples: int) -> np.ndarray:
    """Trim or pad a 1D signal to a fixed length."""
    signal = np.asarray(signal, dtype=np.float32).reshape(-1)
    if len(signal) >= num_samples:
        return signal[:num_samples].astype(np.float32)
    out = np.zeros(num_samples, dtype=np.float32)
    out[: len(signal)] = signal
    return out


def _prepare_receiver_positions(receiver_positions: Any) -> np.ndarray:
    """Return receiver positions as shape (3, n_mics)."""
    arr = np.asarray(receiver_positions, dtype=np.float64)

    if arr.ndim == 1:
        if arr.shape[0] != 3:
            raise ValueError("receiver_position must have 3 values: x, y, z")
        return arr.reshape(3, 1)

    if arr.ndim == 2:
        # Allow shape (n_mics, 3)
        if arr.shape[1] == 3:
            return arr.T
        # Allow shape (3, n_mics)
        if arr.shape[0] == 3:
            return arr

    raise ValueError("receiver_positions must be shape (3,), (n_mics, 3), or (3, n_mics)")


def generate_rir(
    room_dim: list[float] | np.ndarray,
    source_position: list[float] | np.ndarray,
    receiver_positions: list[float] | np.ndarray,
    fs: int = 16000,
    target_rt60: float = 0.4,
    num_samples: int = 8192,
    max_order: int | None = None,
    energy_absorption: float | None = None,
    use_randomized_ism: bool = False,
    max_random_displacement: float = 0.05,
) -> tuple[np.ndarray, dict[str, Any], Any]:
    """Generate one or more RIRs in a 3D shoebox room.

    Returns:
        rirs: shape (n_mics, num_samples)
        metadata: small dict with settings
        room: the pyroomacoustics room object
    """
    pra = _import_pyroomacoustics()

    room_dim = np.asarray(room_dim, dtype=np.float64)
    source_position = np.asarray(source_position, dtype=np.float64)
    mic_locs = _prepare_receiver_positions(receiver_positions)

    if energy_absorption is None or max_order is None:
        sabine_absorption, sabine_order = pra.inverse_sabine(target_rt60, room_dim)
        if energy_absorption is None:
            energy_absorption = float(sabine_absorption)
        if max_order is None:
            max_order = int(sabine_order)

    room = pra.ShoeBox(
        room_dim,
        fs=fs,
        materials=pra.Material(energy_absorption),
        max_order=max_order,
        use_rand_ism=use_randomized_ism,
        max_rand_disp=max_random_displacement,
    )

    room.add_source(source_position)
    room.add_microphone_array(mic_locs)
    room.compute_rir()

    rirs = []
    for mic_index in range(len(room.rir)):
        rir = np.asarray(room.rir[mic_index][0], dtype=np.float32)
        rirs.append(trim_or_pad(rir, num_samples))

    rirs = np.stack(rirs, axis=0).astype(np.float32)

    metadata = {
        "room_dim": room_dim.astype(float).tolist(),
        "source_position": source_position.astype(float).tolist(),
        "receiver_positions": mic_locs.T.astype(float).tolist(),
        "fs": int(fs),
        "target_rt60": float(target_rt60),
        "num_samples": int(num_samples),
        "energy_absorption": float(energy_absorption),
        "max_order": int(max_order),
        "use_randomized_ism": bool(use_randomized_ism),
    }

    return rirs, metadata, room


def simulate_audio_in_room(
    audio: np.ndarray,
    room_dim: list[float] | np.ndarray,
    source_position: list[float] | np.ndarray,
    receiver_positions: list[float] | np.ndarray,
    fs: int = 16000,
    target_rt60: float = 0.4,
    max_order: int | None = None,
    energy_absorption: float | None = None,
    use_randomized_ism: bool = False,
    max_random_displacement: float = 0.05,
) -> tuple[np.ndarray, dict[str, Any], Any]:
    """Simulate a dry audio signal played in a room.

    Returns:
        mic_signals: shape (n_mics, n_samples)
        metadata: small dict with settings
        room: pyroomacoustics room object
    """
    pra = _import_pyroomacoustics()

    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    room_dim = np.asarray(room_dim, dtype=np.float64)
    source_position = np.asarray(source_position, dtype=np.float64)
    mic_locs = _prepare_receiver_positions(receiver_positions)

    if energy_absorption is None or max_order is None:
        sabine_absorption, sabine_order = pra.inverse_sabine(target_rt60, room_dim)
        if energy_absorption is None:
            energy_absorption = float(sabine_absorption)
        if max_order is None:
            max_order = int(sabine_order)

    room = pra.ShoeBox(
        room_dim,
        fs=fs,
        materials=pra.Material(energy_absorption),
        max_order=max_order,
        use_rand_ism=use_randomized_ism,
        max_rand_disp=max_random_displacement,
    )
    room.add_source(source_position, signal=audio)
    room.add_microphone_array(mic_locs)
    room.simulate()

    mic_signals = np.asarray(room.mic_array.signals, dtype=np.float32)

    metadata = {
        "room_dim": room_dim.astype(float).tolist(),
        "source_position": source_position.astype(float).tolist(),
        "receiver_positions": mic_locs.T.astype(float).tolist(),
        "fs": int(fs),
        "target_rt60": float(target_rt60),
        "energy_absorption": float(energy_absorption),
        "max_order": int(max_order),
        "use_randomized_ism": bool(use_randomized_ism),
    }

    return mic_signals, metadata, room


def safe_measure_rt60(room: Any) -> float | None:
    """Try to measure RT60 from a pyroomacoustics room object."""
    try:
        rt60 = room.measure_rt60()
        return float(np.asarray(rt60).reshape(-1)[0])
    except Exception:
        return None
