"""Interscript Python runtime — deterministic transliteration over .imp maps."""
from importlib.metadata import PackageNotFoundError, version

from .interscript import (
    add_load_path, map_exist, map_list, load_map, transliterate,
    Engine, ExecutionError, parse_file,
)

try:
    # One source of truth: the version pyproject.toml declares, read
    # through the install.
    __version__ = version("interscript")
except PackageNotFoundError:  # pragma: no cover - the sources without an install
    __version__ = "0.0.0"
__all__ = [
    "add_load_path", "map_exist", "map_list", "load_map", "transliterate",
    "Engine", "ExecutionError", "parse_file",
]
