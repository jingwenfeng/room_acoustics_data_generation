"""RIR plotting helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional

import h5py
import numpy as np
import matplotlib.pyplot as plt


def plot_rir(rir: np.ndarray, sample_rate: int = 8000, title: str = "Room impulse response", ax=None):
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 3))
    rir = np.asarray(rir)
    t = np.arange(rir.shape[-1]) / float(sample_rate)
    ax.plot(t, rir)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")
    ax.set_title(title)
    return ax


def plot_rir_first_window(rir: np.ndarray, sample_rate: int = 8000, window_seconds: float = 0.1, title: str = "First 0.1 s", ax=None):
    n = min(len(rir), int(round(window_seconds * sample_rate)))
    return plot_rir(np.asarray(rir)[:n], sample_rate=sample_rate, title=title, ax=ax)


def plot_clean_vs_augmented(clean: np.ndarray, augmented: np.ndarray, sample_rate: int = 8000, title: str = "Clean vs augmented"):
    fig, ax = plt.subplots(figsize=(10, 3))
    t = np.arange(len(clean)) / float(sample_rate)
    ax.plot(t, clean, label="clean", alpha=0.8)
    ax.plot(t, augmented, label="augmented", alpha=0.7)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")
    ax.set_title(title)
    ax.legend()
    return ax


def plot_subband_comparison(fullband: np.ndarray, bands: dict[str, np.ndarray], sample_rate: int = 8000):
    fig, ax = plt.subplots(figsize=(10, 3))
    t = np.arange(len(fullband)) / float(sample_rate)
    ax.plot(t, fullband, label="fullband", alpha=0.7)
    for name, rir in bands.items():
        ax.plot(t, rir, label=name, alpha=0.7)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")
    ax.set_title("Full-band and sub-band RIRs")
    ax.legend()
    return ax


def load_first_rir(path: str | Path) -> np.ndarray:
    with h5py.File(path, "r") as h5:
        for name in ["rirs", "rir_fullband", "rirs_augmented", "rirs_clean"]:
            if name in h5:
                arr = h5[name]
                if arr.ndim == 2:
                    return arr[0]
                if arr.ndim == 3:
                    return arr[0, 0]
    raise KeyError(f"No RIR dataset found in {path}")
