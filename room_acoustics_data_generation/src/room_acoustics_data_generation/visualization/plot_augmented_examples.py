"""Plot augmented RIR examples."""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

from .plot_rirs import plot_clean_vs_augmented


def plot_augmented_example(clean: np.ndarray, augmented: np.ndarray, augmentation_type: str, sample_rate: int = 8000):
    return plot_clean_vs_augmented(clean, augmented, sample_rate=sample_rate, title=f"Clean vs {augmentation_type}")


def plot_multiple_augmented_examples(clean: np.ndarray, augmented_examples: dict[str, np.ndarray], sample_rate: int = 8000):
    axes = []
    for name, augmented in augmented_examples.items():
        axes.append(plot_augmented_example(clean, augmented, name, sample_rate=sample_rate))
    return axes
