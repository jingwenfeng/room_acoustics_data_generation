from __future__ import annotations

import numpy as np
from scipy.signal import chirp


def make_test_signal(fs: int = 16000, duration: float = 1.0) -> np.ndarray:
    """Make a short dry test sound.

    The sound is a sine tone plus a small chirp.
    It is useful for testing room reverb.
    """
    t = np.linspace(0, duration, int(fs * duration), endpoint=False)
    tone = 0.4 * np.sin(2 * np.pi * 440 * t)
    sweep = 0.2 * chirp(t, f0=300, f1=2000, t1=duration, method="linear")
    fade_len = int(0.02 * fs)
    fade = np.ones_like(t)
    if fade_len > 0:
        fade[:fade_len] = np.linspace(0, 1, fade_len)
        fade[-fade_len:] = np.linspace(1, 0, fade_len)
    return ((tone + sweep) * fade).astype(np.float32)


def normalize_audio(x: np.ndarray, peak: float = 0.95) -> np.ndarray:
    """Normalize an audio signal safely."""
    x = np.asarray(x, dtype=np.float32)
    m = float(np.max(np.abs(x))) if x.size else 0.0
    if m <= 1e-12:
        return x
    return (peak * x / m).astype(np.float32)
