import numpy as np
from room_acoustics_data_generation.storage.hdf5_store import write_arrays_hdf5, read_hdf5_summary


def test_hdf5_write_read_roundtrip(tmp_path):
    path = tmp_path / "roundtrip.h5"
    write_arrays_hdf5(path, {"rirs": np.zeros((2, 16), dtype=np.float32)}, overwrite=True)
    summary = read_hdf5_summary(path)
    assert summary["datasets"]["rirs"]["shape"] == (2, 16)
