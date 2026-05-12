"""Extraction utilities for BUT ReverbDB archives."""

from __future__ import annotations

from pathlib import Path
import fnmatch
import tarfile
from typing import Iterable, Optional

from ..config import DataConfig, cfg_get
from ..paths import find_project_root


def find_but_reverbdb_archive(config: DataConfig | dict) -> Optional[Path]:
    root = find_project_root(config.project_root if isinstance(config, DataConfig) else None)
    search_dir = root / str(cfg_get(config, "real_data.archive_search_path", "data/external/uploads"))
    patterns = cfg_get(
        config,
        "real_data.archive_patterns",
        ["BUT_ReverbDB_rel_19_06_RIR-Only.tgz", "BUT_ReverbDB*RIR*.tgz", "BUT_ReverbDB*RIR*.tar.gz"],
    )
    if not search_dir.exists():
        return None
    candidates = []
    for p in search_dir.iterdir():
        if p.is_file() and any(fnmatch.fnmatch(p.name, pat) for pat in patterns):
            candidates.append(p)
    return sorted(candidates)[0] if candidates else None


def _safe_extract(tar: tarfile.TarFile, path: Path) -> None:
    path = path.resolve()
    for member in tar.getmembers():
        target = (path / member.name).resolve()
        if not str(target).startswith(str(path)):
            raise RuntimeError(f"Unsafe archive member path: {member.name}")
    tar.extractall(path)


def extract_but_reverbdb(config: DataConfig | dict, overwrite: bool = False) -> dict:
    root = find_project_root(config.project_root if isinstance(config, DataConfig) else None)
    archive = find_but_reverbdb_archive(config)
    extract_dir = root / str(cfg_get(config, "real_data.extracted_data_path", "data/raw/but_reverbdb"))
    extract_dir.mkdir(parents=True, exist_ok=True)
    if archive is None:
        return {
            "found": False,
            "message": "Real BUT ReverbDB archive not found. Synthetic data generation can still be completed, but real-world transfer-learning reproduction cannot be run.",
            "archive_path": None,
            "extracted_path": str(extract_dir),
        }
    already_extracted = any(extract_dir.iterdir())
    if already_extracted and not overwrite:
        return {"found": True, "archive_path": str(archive), "extracted_path": str(extract_dir), "extracted": False, "message": "Archive already extracted; skipped."}
    if overwrite:
        for child in extract_dir.iterdir():
            if child.is_file() or child.is_symlink():
                child.unlink()
            else:
                import shutil

                shutil.rmtree(child)
    with tarfile.open(archive, "r:*") as tar:
        _safe_extract(tar, extract_dir)
    return {"found": True, "archive_path": str(archive), "extracted_path": str(extract_dir), "extracted": True, "message": "Archive extracted."}
