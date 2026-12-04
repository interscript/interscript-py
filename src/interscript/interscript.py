"""Interscript Python runtime — the wasm map engine behind a load-path loader.

Public API (compatible with the pre-compiled module interface):
    map_exist(name), map_list(), load_map(name), transliterate(name, text)

One engine: interscript-rs embedded through wasmtime (``interscript.wasm``),
the same engine every other runtime runs. This module is the facade —
the load paths, the per-thread engine, the name cache — and holds no
engine logic. (The regex executor that preceded it was deprecated in
favor of this engine after a byte-exact parity record on the whole rs
golden capture, and removed; ``on_unsupported``/``engine`` survive on the
signatures so calls written for it keep working.)
"""
from __future__ import annotations

import os
import threading
from pathlib import Path

from .wasm import WasmEngineError
from .wasm.loader import library_dirs, list_sources, locate

__all__ = [
    "map_exist", "map_list", "load_map", "unload_map", "transliterate",
    "ExecutionError",
]

#: An engine failure (a map that does not parse or build, an unknown map
#: or stage): the name the regex executor's error class had, kept as an
#: alias of the wasm engine's.
ExecutionError = WasmEngineError

_load_paths: list[Path] = (
    [Path(os.environ["INTERSCRIPT_MAPS_PATH"])]
    if os.environ.get("INTERSCRIPT_MAPS_PATH")
    else []
)
# One wasm engine per thread (an instance is single-threaded); the
# compiled module is shared process-wide.
_wasm_local = threading.local()


def _dirs() -> list[Path]:
    """The directories the load path resolves against: the registered
    directories plus each ``maps/`` one's sibling ``libs/``."""
    return library_dirs(_load_paths)


def _wasm_loader():
    loader = getattr(_wasm_local, "loader", None)
    if loader is None:
        try:
            from .wasm import MapLoader, WasmEngine
        except ImportError as e:  # pragma: no cover - a broken install
            raise ImportError(
                "the wasm engine needs wasmtime-py, a dependency of "
                "interscript — reinstall the package (pip install --force-reinstall interscript)"
            ) from e
        loader = MapLoader(WasmEngine(), _dirs)
        _wasm_local.loader = loader
    return loader


def _check_engine(engine: str | None) -> None:
    """``engine`` is accepted for call compatibility; there is one engine."""
    if engine not in (None, "wasm"):
        if engine == "re":
            raise ValueError(
                "the regex executor (engine='re') was removed; the wasm engine is the only engine"
            )
        raise ValueError(f"unknown engine {engine!r}; the only engine is 'wasm'")


def add_load_path(path: str | Path) -> None:
    _load_paths.append(Path(path))


def map_exist(map_name: str) -> bool:
    """Whether a map source resolves on the load path (``.isc``, then
    ``.iml``; libraries included)."""
    return locate(_dirs(), map_name) is not None


def map_list() -> list[str]:
    """Every map name that resolves on the load path, earlier directories
    shadowing later ones for the same stem."""
    return sorted(list_sources(_dirs()))


def unload_map(map_name: str) -> None:
    """Forget a cached map. The engine keeps the built map (it cannot
    unload); the next load re-reads the file and replaces it — the
    eviction a caller that regenerated a map under the same name needs."""
    loader = getattr(_wasm_local, "loader", None)
    if loader is not None:
        loader.evict(map_name)


def load_map(map_name: str, on_unsupported: str = "raise", engine: str | None = None):
    """Load a map and its dependency closure into the engine and return
    it, with ``transliterate(text, language=...)``.

    ``on_unsupported`` and ``engine`` are accepted for call compatibility
    with the regex executor and have no effect: an unsupported construct
    is a load error here, and there is one engine (``engine="re"``
    names its removal)."""
    _check_engine(engine)
    return _wasm_loader().load(map_name)


def transliterate(
    id: str,
    text: str,
    index_url: str | None = None,
    language: str | None = None,
    engine: str | None = None,
) -> str:
    """Unified conversion surface: map ids run the rule engine; model
    ids resolve through the interscript-ml index and run the neural
    runtime (lazy — requires the interscript[ml] extra).

    ``language`` is the ISC-WF-1 W3 selection: a `when`-guarded rule
    fires only under a language the map declares (spec §5.1); any other
    selection — like none — leaves every guard inert."""
    _check_engine(engine)
    if map_exist(id):
        return load_map(id).transliterate(text, language=language)
    try:
        from interscript.ml import Model, PlaneModel
        from interscript.ml.registry import RegistryError, load_index, resolve
    except ImportError as e:  # pragma: no cover - exercised when extra missing
        raise FileNotFoundError(
            f"id '{id}' is not a map, and the ML layer is not installed (pip install interscript[ml])"
        ) from e
    try:
        entry = load_index(index_url)[id]
        path = resolve(id, index_url=index_url)
    except (RegistryError, KeyError) as e:
        raise FileNotFoundError(
            f"id '{id}' is neither a map in the load paths nor a model in the interscript-ml index"
        ) from e
    if entry.kind == "plane":
        return PlaneModel.from_zip(Path(path).read_bytes()).translate(text)
    return Model.load(path).translate(text)
