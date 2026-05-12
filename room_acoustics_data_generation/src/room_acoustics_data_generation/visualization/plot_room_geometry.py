"""Room geometry visualization."""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt


def plot_room_topdown(room_dimensions, source_position=None, receiver_position=None, title: str = "Room top-down geometry", ax=None):
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 4))
    Lx, Ly, _ = np.asarray(room_dimensions, dtype=float)
    ax.plot([0, Lx, Lx, 0, 0], [0, 0, Ly, Ly, 0])
    if source_position is not None:
        s = np.asarray(source_position)
        ax.scatter([s[0]], [s[1]], marker="o", label="source")
    if receiver_position is not None:
        r = np.asarray(receiver_position)
        ax.scatter([r[0]], [r[1]], marker="x", label="receiver")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title(title)
    if source_position is not None or receiver_position is not None:
        ax.legend()
    return ax


def plot_room_3d(room_dimensions, source_position=None, receiver_position=None, title: str = "Room geometry 3D"):
    fig = plt.figure(figsize=(6, 5))
    ax = fig.add_subplot(111, projection="3d")
    Lx, Ly, Lz = np.asarray(room_dimensions, dtype=float)
    corners = np.array([[0, 0, 0], [Lx, 0, 0], [Lx, Ly, 0], [0, Ly, 0], [0, 0, 0], [0, 0, Lz], [Lx, 0, Lz], [Lx, Ly, Lz], [0, Ly, Lz], [0, 0, Lz]])
    ax.plot(corners[:, 0], corners[:, 1], corners[:, 2])
    for a, b in [(1, 6), (2, 7), (3, 8)]:
        ax.plot([corners[a, 0], corners[b, 0]], [corners[a, 1], corners[b, 1]], [corners[a, 2], corners[b, 2]])
    if source_position is not None:
        s = np.asarray(source_position)
        ax.scatter([s[0]], [s[1]], [s[2]], marker="o", label="source")
    if receiver_position is not None:
        r = np.asarray(receiver_position)
        ax.scatter([r[0]], [r[1]], [r[2]], marker="x", label="receiver")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_zlabel("z (m)")
    ax.set_title(title)
    ax.legend()
    return ax
