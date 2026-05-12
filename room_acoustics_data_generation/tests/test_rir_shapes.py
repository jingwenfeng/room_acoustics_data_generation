import numpy as np
from room_acoustics_data_generation.rir.backend import generate_rir
from room_acoustics_data_generation.rir.validation import validate_rir


def test_rir_generation_shape_and_finite():
    rir, meta = generate_rir(
        room_dimensions=np.array([8.0, 6.0, 4.0]),
        source_position=np.array([2.0, 1.0, 1.5]),
        receiver_position=np.array([6.0, 4.0, 1.5]),
        reflection_coefficients=np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4]),
        sample_rate=8000,
        num_samples=4096,
        sound_speed=340.0,
        reflection_order=1,
        use_fractional_delay=True,
        normalization="peak",
    )
    assert rir.shape == (4096,)
    assert validate_rir(rir)["passed"]
