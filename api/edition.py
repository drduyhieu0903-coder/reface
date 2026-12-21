"""Compatibility path helper for shared marker assets, never sys.path mutation.

Per-job execution is selected exclusively by options.engine; ARUCO_EDITION and
ARUCO_EDITION_DIR no longer redirect production imports to arbitrary source trees.
"""
from pathlib import Path
from .engines.registry import engine_dir

API_DIR = Path(__file__).resolve().parent


def edition_dir() -> Path:
    return engine_dir("cpu")


def ensure_edition_on_path() -> Path:
    """Legacy caller compatibility: return CPU assets without global aliases."""
    return edition_dir()
