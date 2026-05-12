"""Index real RIR audio and metadata files."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional
import re

import pandas as pd
import soundfile as sf

from ..config import DataConfig, cfg_get
from ..paths import find_project_root

AUDIO_EXTENSIONS = {".wav", ".flac", ".aiff", ".aif", ".ogg"}
METADATA_EXTENSIONS = {".json", ".csv", ".tsv", ".txt", ".md", ".mat"}


def _infer_room_name(path: Path, base: Path) -> str:
    rel = path.relative_to(base)
    parts = rel.parts[:-1]
    if parts:
        return parts[0]
    return "unknown_room"


def _infer_id(patterns, text: str) -> Optional[str]:
    for pat in patterns:
        m = re.search(pat, text, re.IGNORECASE)
        if m:
            return m.group(1)
    return None


def _nearest_metadata(path: Path, base: Path) -> Optional[Path]:
    for parent in [path.parent, *path.parents]:
        if not str(parent).startswith(str(base)):
            break
        candidates = [p for p in parent.iterdir() if p.is_file() and p.suffix.lower() in METADATA_EXTENSIONS]
        if candidates:
            return sorted(candidates)[0]
    return None


def index_but_reverbdb(config: DataConfig | dict) -> pd.DataFrame:
    root = find_project_root(config.project_root if isinstance(config, DataConfig) else None)
    base = root / str(cfg_get(config, "real_data.extracted_data_path", "data/raw/but_reverbdb"))
    rows = []
    if not base.exists():
        return pd.DataFrame(columns=["file_path", "room_id", "room_name", "room_type", "source_id", "receiver_id", "sample_rate_original", "duration_original", "metadata_path"])
    audio_files = sorted([p for p in base.rglob("*") if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS])
    for i, p in enumerate(audio_files):
        try:
            info = sf.info(str(p))
            sample_rate = int(info.samplerate)
            duration = float(info.duration)
        except Exception:
            sample_rate = None
            duration = None
        text = p.stem
        room_name = _infer_room_name(p, base)
        source_id = _infer_id([r"src[_-]?(\d+)", r"source[_-]?(\d+)", r"s[_-]?(\d+)"], text)
        receiver_id = _infer_id([r"mic[_-]?(\d+)", r"receiver[_-]?(\d+)", r"r[_-]?(\d+)"], text)
        metadata = _nearest_metadata(p, base)
        rows.append(
            {
                "file_path": str(p),
                "room_id": room_name,
                "room_name": room_name,
                "room_type": room_name.split("_")[0].lower() if room_name else None,
                "source_id": source_id,
                "receiver_id": receiver_id,
                "sample_rate_original": sample_rate,
                "duration_original": duration,
                "metadata_path": str(metadata) if metadata else None,
            }
        )
    return pd.DataFrame(rows)
