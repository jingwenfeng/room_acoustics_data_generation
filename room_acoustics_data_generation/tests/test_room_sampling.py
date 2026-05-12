import numpy as np
from room_acoustics_data_generation.config import load_config
from room_acoustics_data_generation.sampling.rooms import sample_room_dimensions, sort_geometry


def test_room_sampling():
    cfg = load_config("synthetic_clean.yaml", run_mode="debug")
    rng = np.random.default_rng(0)
    room = sample_room_dimensions(cfg, rng)
    assert 6 <= room[0] <= 10
    assert 5 <= room[1] <= 8
    assert 4 <= room[2] <= 6
    assert np.all(np.diff(sort_geometry(room)) >= 0)
