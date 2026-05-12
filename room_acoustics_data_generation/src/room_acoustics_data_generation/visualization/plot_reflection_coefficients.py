"""Reflection coefficient visualizations."""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

WALL_LABELS = ["x_min", "x_max", "y_min", "y_max", "z_min", "z_max"]


def plot_wall_coefficients(coefficients, title: str = "Six-wall reflection coefficients", ax=None):
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 3))
    coeff = np.asarray(coefficients).reshape(6)
    ax.bar(WALL_LABELS, coeff)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Coefficient")
    ax.set_title(title)
    return ax


def plot_sorted_coefficients(coefficients, title: str = "Sorted reflection coefficients", ax=None):
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 3))
    coeff = np.sort(np.asarray(coefficients).reshape(6))
    ax.bar([str(i + 1) for i in range(6)], coeff)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Sorted index")
    ax.set_ylabel("Coefficient")
    ax.set_title(title)
    return ax
