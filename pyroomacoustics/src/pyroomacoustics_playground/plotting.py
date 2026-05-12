from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot_rir(
    rir: np.ndarray,
    fs: int,
    title: str = "Room impulse response",
    first_seconds: float | None = None,
):
    """Plot one RIR."""
    rir = np.asarray(rir).reshape(-1)
    if first_seconds is not None:
        n = min(len(rir), int(first_seconds * fs))
        rir = rir[:n]
    t = np.arange(len(rir)) / fs
    plt.figure(figsize=(11, 3))
    plt.plot(t, rir)
    plt.title(title)
    plt.xlabel("Time (seconds)")
    plt.ylabel("Amplitude")
    plt.grid(True)
    plt.show()


def plot_many_rirs(rirs: list[np.ndarray], fs: int, labels: list[str] | None = None, title: str = "RIR comparison"):
    """Plot several RIRs on one graph."""
    plt.figure(figsize=(11, 4))
    for i, rir in enumerate(rirs):
        rir = np.asarray(rir).reshape(-1)
        t = np.arange(len(rir)) / fs
        label = labels[i] if labels else f"RIR {i}"
        plt.plot(t, rir, label=label, alpha=0.8)
    plt.title(title)
    plt.xlabel("Time (seconds)")
    plt.ylabel("Amplitude")
    plt.legend()
    plt.grid(True)
    plt.show()


def plot_room_topdown(room_dim, source_position, receiver_positions, title="Room top view"):
    """Plot the room from above.

    This is a simple 2D view: x and y only.
    """
    room_dim = np.asarray(room_dim)
    source_position = np.asarray(source_position)
    receivers = np.asarray(receiver_positions)
    if receivers.ndim == 1:
        receivers = receivers.reshape(1, 3)

    plt.figure(figsize=(6, 5))
    plt.plot([0, room_dim[0], room_dim[0], 0, 0], [0, 0, room_dim[1], room_dim[1], 0])
    plt.scatter(source_position[0], source_position[1], marker="*", s=150, label="source")
    plt.scatter(receivers[:, 0], receivers[:, 1], marker="o", s=80, label="microphone")
    plt.xlim(-0.2, room_dim[0] + 0.2)
    plt.ylim(-0.2, room_dim[1] + 0.2)
    plt.xlabel("x position (m)")
    plt.ylabel("y position (m)")
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.axis("equal")
    plt.show()


def save_current_figure(path: str | Path):
    """Save the current matplotlib figure."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    return path
