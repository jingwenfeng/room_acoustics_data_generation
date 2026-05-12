from pyroomacoustics_playground.paths import find_project_root


def test_find_project_root():
    root = find_project_root()
    assert (root / "README.md").exists()
