import numpy as np
from room_acoustics_data_generation.config import load_config
from room_acoustics_data_generation.sampling.positions import sample_source_receiver_positions


def test_position_sampling():
    cfg = load_config("synthetic_clean.yaml", run_mode="debug")
    rng = np.random.default_rng(1)
    room = np.array([8.0, 6.0, 4.0], dtype=np.float32)
    s, r = sample_source_receiver_positions(room, cfg, rng)
    assert np.all(s > 0) and np.all(s < room)
    assert np.all(r > 0) and np.all(r < room)
    assert np.linalg.norm(s - r) >= cfg.dotted("positions.min_source_receiver_distance")
