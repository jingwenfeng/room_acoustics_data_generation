from pathlib import Path
import numpy as np
import soundfile as sf
from room_acoustics_data_generation.real_data.but_reverbdb_index import index_but_reverbdb


def test_real_data_indexing_logic_on_mocked_folder(tmp_path):
    # Build a tiny repository-like folder for root detection.
    (tmp_path / "configs").mkdir()
    (tmp_path / "src").mkdir()
    (tmp_path / "pyproject.toml").write_text("[project]\nname='x'\n")
    base = tmp_path / "data" / "raw" / "but_reverbdb" / "office_1"
    base.mkdir(parents=True)
    sf.write(base / "src1_mic2.wav", np.zeros(80, dtype=np.float32), 8000)
    cfg = {"real_data": {"extracted_data_path": "data/raw/but_reverbdb"}}
    import os
    old = Path.cwd()
    try:
        os.chdir(tmp_path)
        df = index_but_reverbdb(cfg)
    finally:
        os.chdir(old)
    assert len(df) == 1
    assert df.iloc[0]["room_name"] == "office_1"
