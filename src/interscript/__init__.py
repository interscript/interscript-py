"""Interscript Python runtime — deterministic transliteration over ISC maps."""
from .interscript import (
    add_load_path, map_exist, map_list, load_map, transliterate,
    ExecutionError,
)

__version__ = "0.2.0"
__all__ = [
    "add_load_path", "map_exist", "map_list", "load_map", "transliterate",
    "ExecutionError",
]
