import numpy as np
from room_acoustics_data_generation.config import load_config
from room_acoustics_data_generation.augmentation.pipeline import apply_augmentation


def test_augmentation_shape_and_finite():
    cfg = load_config("synthetic_augmented_transfer.yaml", run_mode="debug")
    rng = np.random.default_rng(3)
    rir = np.zeros(4096, dtype=np.float32)
    rir[10] = 1.0
    out, meta = apply_augmentation(rir, cfg, rng, augmentation_type="gaussian_noise")
    assert out.shape == rir.shape
    assert np.all(np.isfinite(out))
    assert meta["augmentation_type"] == "gaussian_noise"
