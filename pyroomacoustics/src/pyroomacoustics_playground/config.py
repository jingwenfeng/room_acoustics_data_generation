from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from .paths import find_project_root


def load_config(config_name: str, project_root: str | Path | None = None) -> dict[str, Any]:
    """Load a YAML config from the configs folder.

    Example:
        cfg = load_config("example_room.yaml")
    """
    root = find_project_root(project_root)
    config_path = root / "configs" / config_name

    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    cfg["project_root"] = str(root)
    cfg["config_path"] = str(config_path)
    return cfg
