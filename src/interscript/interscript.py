"""Interscript Python runtime — the native map engine behind a load-path
loader, with the wasm engine as its fallback.

Public API (compatible with the pre-compiled module interface):
    map_exist(name), map_list(), load_map(name), transliterate(name, text)

Two engines sit behind ``load_map``/``transliterate``, selected per
call by ``load_map(..., engine=...)`` or by the module default
(``default_engine()`` — ``$INTERSCRIPT_ENGINE``, else ``"native"``):

* ``"native"`` — the interscript-rs engine compiled into the package
  (``interscript.native``, a PyO3 binding): the same engine every other
  runtime runs, the map sources parsed inside it. The default wherever it
  is built; where it is not (the package's sources deployed without the
  extension) the default routes to the wasm engine.
* ``"wasm"`` — the same engine embedded through wasmtime
  (``interscript.wasm``): the fallback, and selectable per call.

This module is the facade — the load paths, the per-thread engines, the
name cache — and holds no engine logic. The in-package regex executor
that preceded the engines was deprecated after a byte-exact parity
record on the whole rs golden capture and then removed; ``engine`` and
``on_unsupported`` survive on the signatures so calls written for it
keep working.
"""
from __future__ import annotations

import os
import threading
from pathlib import Path

from . import native
from .errors import EngineError
from .loader import LoadedMap, MapLoader, library_dirs, list_sources, locate

__all__ = [
    "map_exist", "map_list", "load_map", "unload_map", "transliterate",
    "ExecutionError",
]

#: An engine failure — a map that does not parse or build, an unknown
#: map or stage: the name the regex executor's error class had, kept as
#: an alias of the error every engine raises.
ExecutionError = EngineError

_load_paths: list[Path] = (
    [Path(os.environ["INTERSCRIPT_MAPS_PATH"])]
    if os.environ.get("INTERSCRIPT_MAPS_PATH")
    else []
)

#: The engines ``load_map`` can run on. (``"re"``, the regex executor,
#: was removed; naming it raises, naming the removal.)
ENGINES = ("native", "wasm")
# The engine behind load_map()/transliterate() when a call does not
# choose one: the native engine (interscript._native), overridable
# process-wide. Where it is not built, the default routes to the wasm
# engine — an explicit ``engine="native"`` raises instead.
_DEFAULT_ENGINE = os.environ.get("INTERSCRIPT_ENGINE", "native")
if _DEFAULT_ENGINE not in ENGINES:
    raise ValueError(f"INTERSCRIPT_ENGINE={_DEFAULT_ENGINE!r}; expected one of {ENGINES}")
# One engine per thread (an engine is single-threaded inside); the wasm
# module is compiled once process-wide.
_local = threading.local()

_NATIVE_UNAVAILABLE = (
    "the native engine (interscript._native) is not built in this interpreter — "
    'the package was deployed without its extension; use engine="wasm"'
)


def default_engine() -> str:
    """The engine ``load_map``/``transliterate`` use when a call does
    not name one."""
    return _DEFAULT_ENGINE


def _select_engine(engine: str | None) -> str:
    """The engine a call runs on; the removed one names its removal."""
    kind = default_engine() if engine is None else engine
    if kind not in ENGINES:
        if kind == "re":
            raise ValueError(
                "the regex executor (engine='re') was removed; "
                "the engines are 'native' (the default) and 'wasm'"
            )
        raise ValueError(f"unknown engine {engine!r}; expected one of {ENGINES}")
    return kind


def _thread_loader(name: str, build) -> MapLoader:
    """This thread's loader under ``name``, built on first use."""
    loader = getattr(_local, name, None)
    if loader is None:
        loader = build()
        setattr(_local, name, loader)
    return loader


def _wasm_loader() -> MapLoader:
    """This thread's wasm engine, behind a loader over the load path."""

    def build() -> MapLoader:
        try:
            from .wasm import WasmEngine
        except ImportError as e:  # pragma: no cover - a broken install
            raise ImportError(
                "the wasm engine needs wasmtime-py, a dependency of "
                "interscript — reinstall the package (pip install --force-reinstall interscript)"
            ) from e
        return MapLoader(WasmEngine(), lambda: _load_paths)

    return _thread_loader("wasm", build)


def _native_loader() -> MapLoader:
    """This thread's native engine, behind a loader over the load path."""

    def build() -> MapLoader:
        from .native import NativeEngine

        return MapLoader(NativeEngine(), lambda: _load_paths)

    return _thread_loader("native", build)


def _dirs() -> list[Path]:
    """The directories the load path resolves against: the registered
    directories plus each ``maps/`` one's sibling ``libs/``."""
    return library_dirs(_load_paths)


def add_load_path(path: str | Path) -> None:
    _load_paths.append(Path(path))


def map_exist(map_name: str) -> bool:
    """Whether a map source resolves on the load path — ``.isc``, then
    ``.iml``, libraries included."""
    return locate(_dirs(), map_name) is not None


def map_list() -> list[str]:
    """Every map name that resolves on the load path, earlier directories
    shadowing later ones for the same stem."""
    return sorted(list_sources(_dirs()))


def unload_map(map_name: str) -> None:
    """Drop a cached engine. Callers that regenerate a map under the
    same name (the Ruby bridge's synthetic documents) must evict the
    stale engine. On the native and the wasm engines the built map stays
    in the engine (it cannot unload); the next load re-reads the file
    and replaces it."""
    for name in ("wasm", "native"):
        loader = getattr(_local, name, None)
        if loader is not None:
            loader.evict(map_name)


def load_map(
    map_name: str, on_unsupported: str = "raise", engine: str | None = None
) -> LoadedMap:
    """Load a map and its dependency closure into an engine; returns the
    map with ``transliterate(text, language=...)``.

    ``engine`` selects the engine for this call (``ENGINES``); ``None``
    is the module default. The default routes to the wasm engine where
    the native engine is not built; an explicit ``engine="native"``
    raises there instead. ``on_unsupported`` is accepted for call
    compatibility with the removed regex executor and has no effect: an
    unsupported construct is a load error under both engines."""
    kind = _select_engine(engine)
    if kind == "native":
        if native.available():
            return _native_loader().load(map_name)
        if engine is not None:
            raise ImportError(_NATIVE_UNAVAILABLE)
        kind = "wasm"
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
    selection — like none — leaves every guard inert. ``engine`` picks
    the rule engine for a map id (``load_map``)."""
    _select_engine(engine)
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
