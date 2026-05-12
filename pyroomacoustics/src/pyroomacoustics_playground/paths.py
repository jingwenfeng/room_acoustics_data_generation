from __future__ import annotations

from pathlib import Path


def find_project_root(start: str | Path | None = None) -> Path:
    """Find the project root folder.

    The root is the folder that has README.md and pyproject.toml.
    This works from notebooks and from Python files.
    """
    current = Path.cwd() if start is None else Path(start).resolve()

    if current.is_file():
        current = current.parent

    for folder in [current, *current.parents]:
        if (folder / "pyproject.toml").exists() and (folder / "README.md").exists():
            return folder

    raise FileNotFoundError(
        "Could not find project root. Run this from inside pyroomacoustics_playground."
    )


def ensure_dir(path: str | Path) -> Path:
    """Create a folder if it does not exist."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path
