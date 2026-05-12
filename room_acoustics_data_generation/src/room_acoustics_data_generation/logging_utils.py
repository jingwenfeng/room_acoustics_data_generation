"""Notebook-friendly logging utilities."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from .paths import output_path, find_project_root


def get_logger(
    name: str = "room_acoustics_data_generation",
    project_root: Optional[str | Path] = None,
    log_file: Optional[str] = None,
    level: int = logging.INFO,
) -> logging.Logger:
    root = find_project_root(project_root)
    log_dir = output_path("logs", project_root=root, create=True)
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    stream = logging.StreamHandler()
    stream.setFormatter(fmt)
    logger.addHandler(stream)

    if log_file is None:
        log_file = f"{name.replace('.', '_')}.log"
    file_handler = logging.FileHandler(log_dir / log_file, encoding="utf-8")
    file_handler.setFormatter(fmt)
    logger.addHandler(file_handler)
    return logger
