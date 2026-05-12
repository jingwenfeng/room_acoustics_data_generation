"""Notebook-safe path utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional


def find_project_root(start: Optional[Path | str] = None) -> Path:
    """Find the repository root from any notebook or source-file location.

    The root is identified by the presence of `pyproject.toml`, `configs/`, and
    `src/`. This avoids hard-coded absolute paths.
    """
    current = Path(start or Path.cwd()).resolve()
    if current.is_file():
        current = current.parent
    for candidate in (current, *current.parents):
        if (
            (candidate / "pyproject.toml").exists()
            and (candidate / "configs").is_dir()
            and (candidate / "src").is_dir()
        ):
            return candidate
    raise FileNotFoundError(
        "Could not locate project root. Run from inside room_acoustics_data_generation/ "
        "or pass an explicit start path."
    )


def ensure_dir(path: Path | str) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def config_path(name: str | Path, project_root: Optional[Path | str] = None) -> Path:
    root = find_project_root(project_root)
    p = Path(name)
    if p.is_absolute():
        return p
    if p.exists():
        return p.resolve()
    if not p.suffix:
        p = p.with_suffix(".yaml")
    return root / "configs" / p.name


def relative_to_root(path: Path | str, project_root: Optional[Path | str] = None) -> str:
    root = find_project_root(project_root)
    p = Path(path).resolve()
    try:
        return str(p.relative_to(root))
    except ValueError:
        return str(p)


def data_path(*parts: str, project_root: Optional[Path | str] = None, create: bool = False) -> Path:
    root = find_project_root(project_root)
    p = root / "data" / Path(*parts)
    if create:
        ensure_dir(p)
    return p


def output_path(*parts: str, project_root: Optional[Path | str] = None, create: bool = False) -> Path:
    root = find_project_root(project_root)
    p = root / "outputs" / Path(*parts)
    if create:
        # If the path looks like a file path, create its parent; otherwise create the directory itself.
        if p.suffix:
            ensure_dir(p.parent)
        else:
            ensure_dir(p)
    return p


def dataset_output_dir(dataset_name: str, project_root: Optional[Path | str] = None) -> Path:
    root = find_project_root(project_root)
    if dataset_name == "real_but_reverbdb":
        return ensure_dir(root / "data" / "processed" / "real_but_reverbdb")
    return ensure_dir(root / "data" / "generated" / dataset_name)


def dataset_hdf5_path(dataset_name: str, run_mode: str, project_root: Optional[Path | str] = None) -> Path:
    return dataset_output_dir(dataset_name, project_root) / f"{dataset_name}_{run_mode}.h5"


def manifest_path(dataset_name: str, run_mode: str, project_root: Optional[Path | str] = None) -> Path:
    return output_path(
        "dataset_manifests", f"{dataset_name}_{run_mode}_manifest.json", project_root=project_root
    )


def report_path(dataset_name: str, run_mode: str, project_root: Optional[Path | str] = None) -> Path:
    return output_path("dataset_reports", f"{dataset_name}_{run_mode}_report.md", project_root=project_root)


def iter_hdf5_datasets(project_root: Optional[Path | str] = None) -> Iterable[Path]:
    root = find_project_root(project_root)
    yield from sorted((root / "data" / "generated").glob("**/*.h5"))
    yield from sorted((root / "data" / "processed").glob("**/*.h5"))
