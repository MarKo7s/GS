"""Load unified app settings from appSettings.json and resolve ProgramData paths."""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

_SETTINGS_FILE = Path(__file__).resolve().parent / "appSettings.json"


@lru_cache(maxsize=1)
def load_app_settings() -> dict[str, Any]:
    """Return appSettings.json as a dict (cached)."""
    with _SETTINGS_FILE.open(encoding="utf-8") as f:
        return json.load(f)


def reload_app_settings() -> dict[str, Any]:
    """Drop cache and re-read appSettings.json (useful after edits)."""
    load_app_settings.cache_clear()
    return load_app_settings()


def program_data_root() -> Path:
    return Path(os.environ.get("PROGRAMDATA", r"C:\ProgramData"))


def lab_root() -> Path:
    return program_data_root() / "LAB"


def module_root() -> Path:
    """``%PROGRAMDATA%/LAB/algorithms/GS`` (from ``base_path``)."""
    base = load_app_settings().get("base_path", "algorithms/GS")
    return lab_root() / Path(base)


def logger_dir() -> Path:
    cfg = load_app_settings().get("logger", {})
    subdir = cfg.get("subdir", "logger")
    return module_root() / Path(subdir)


def logger_filename() -> str:
    return load_app_settings().get("logger", {}).get("filename", "gs.log")


def library_dir(engine_mode: str) -> Path:
    """Mode or field library root under the GS module path."""
    cfg = load_app_settings().get("library", {})
    if engine_mode == "fibremodes":
        subdir = cfg.get("modes_subdir", "modes_lib")
    else:
        subdir = cfg.get("fields_subdir", "field_lib")
    return module_root() / Path(subdir)
