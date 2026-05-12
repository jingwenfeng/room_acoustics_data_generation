import numpy as np
from room_acoustics_data_generation.config import load_config
from room_acoustics_data_generation.sampling.coefficients import sample_reflection_coefficients, sort_reflection_coefficients


def test_reflection_sampling():
    cfg = load_config("synthetic_reflection.yaml", run_mode="debug")
    rng = np.random.default_rng(2)
    coeff = sample_reflection_coefficients(cfg, rng)
    assert coeff.shape == (6,)
    assert np.all((coeff >= 0) & (coeff <= 1))
    assert np.all(np.diff(sort_reflection_coefficients(coeff)) >= 0)
