from room_acoustics_data_generation.config import load_config


def test_config_loading():
    cfg = load_config("synthetic_clean.yaml", run_mode="debug")
    assert cfg.dataset_name == "synthetic_clean"
    assert cfg["sample_rate"] == 8000
    assert cfg["num_samples"] == 4096
