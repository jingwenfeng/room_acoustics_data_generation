"""Robust metadata parsing for BUT ReverbDB-like folders."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Dict, Any
import json
import re

import pandas as pd

_DIM_RE = re.compile(r"(?P<a>\d+(?:\.\d+)?)\s*[x×]\s*(?P<b>\d+(?:\.\d+)?)\s*[x×]\s*(?P<c>\d+(?:\.\d+)?)", re.IGNORECASE)
_NUM_LIST_RE = re.compile(r"(?:dimension|geometry|room size|size)[^\d]*(\d+(?:\.\d+)?)[^\d]+(\d+(?:\.\d+)?)[^\d]+(\d+(?:\.\d+)?)", re.IGNORECASE)


def _parse_text_for_dimensions(text: str) -> Optional[list[float]]:
    for regex in (_DIM_RE, _NUM_LIST_RE):
        m = regex.search(text)
        if m:
            vals = [float(x) for x in m.groups()[:3]]
            return vals
    return None


def parse_metadata_file(path: str | Path) -> Dict[str, Any]:
    p = Path(path)
    result: Dict[str, Any] = {"metadata_path": str(p), "room_dimensions": None, "room_type": None, "source_positions": None, "microphone_positions": None, "rir_count": None, "parse_notes": []}
    if not p.exists():
        result["parse_notes"].append("metadata file not found")
        return result
    try:
        if p.suffix.lower() in {".json"}:
            data = json.loads(p.read_text(encoding="utf-8", errors="ignore"))
            text = json.dumps(data)
            for key in ["room_dimensions", "geometry", "dimensions", "room_size"]:
                if key in data and isinstance(data[key], (list, tuple)) and len(data[key]) >= 3:
                    result["room_dimensions"] = [float(x) for x in data[key][:3]]
                    break
            result["room_type"] = data.get("room_type") or data.get("type") or data.get("room")
            if result["room_dimensions"] is None:
                result["room_dimensions"] = _parse_text_for_dimensions(text)
        elif p.suffix.lower() in {".csv", ".tsv"}:
            df = pd.read_csv(p, sep="\t" if p.suffix.lower() == ".tsv" else None, engine="python")
            result["rir_count"] = int(len(df))
            text = "\n".join(str(v) for v in df.astype(str).values.ravel())
            result["room_dimensions"] = _parse_text_for_dimensions(text)
            for col in df.columns:
                if "room" in col.lower() and "type" in col.lower():
                    result["room_type"] = str(df[col].dropna().iloc[0]) if not df[col].dropna().empty else None
                    break
        else:
            text = p.read_text(encoding="utf-8", errors="ignore")
            result["room_dimensions"] = _parse_text_for_dimensions(text)
            lowered = text.lower()
            for room_type in ["hotel", "meeting", "office", "staircase", "conference", "lecture"]:
                if room_type in lowered:
                    result["room_type"] = room_type
                    break
    except Exception as exc:
        result["parse_notes"].append(f"parse failed: {exc}")
    if result["room_dimensions"] is None:
        result["parse_notes"].append("room dimensions not found")
    return result


def parse_nearest_metadata(audio_path: str | Path, metadata_path: Optional[str | Path]) -> Dict[str, Any]:
    if metadata_path is not None and Path(metadata_path).exists():
        return parse_metadata_file(metadata_path)
    p = Path(audio_path)
    for parent in [p.parent, *p.parents]:
        for pattern in ["*.json", "*.csv", "*.tsv", "*.txt", "*.md"]:
            files = list(parent.glob(pattern))
            if files:
                return parse_metadata_file(files[0])
    return {"metadata_path": None, "room_dimensions": None, "room_type": None, "parse_notes": ["no metadata found"]}
