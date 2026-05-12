"""Histogram plotting helpers."""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt


def plot_histogram(values, title: str, xlabel: str, bins: int = 40, ax=None):
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 3))
    ax.hist(np.asarray(values).ravel(), bins=bins)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Count")
    return ax


def plot_room_dimension_histograms(geometry: np.ndarray):
    return plot_histogram(geometry, "Room dimension histogram", "Dimension (m)")


def plot_reflection_histograms(coefficients: np.ndarray):
    return plot_histogram(coefficients, "Reflection coefficient histogram", "Reflection coefficient")


def plot_source_receiver_distance_histogram(source_positions: np.ndarray, receiver_positions: np.ndarray):
    distances = np.linalg.norm(np.asarray(source_positions) - np.asarray(receiver_positions), axis=-1)
    return plot_histogram(distances, "Source-receiver distance histogram", "Distance (m)")


def plot_rir_energy_histogram(rirs: np.ndarray):
    energy = np.sum(np.asarray(rirs, dtype=float) ** 2, axis=-1)
    return plot_histogram(energy, "RIR energy histogram", "Energy")
