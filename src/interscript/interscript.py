"""Interscript Python runtime — the native map engine, with the wasm
engine as its fallback and the regex executor as an opt-in.

Public API (compatible with the pre-compiled module interface):
    map_exist(name), map_list(), load_map(name), transliterate(name, text)

Three engines sit behind ``load_map``/``transliterate``, selected per
call by ``load_map(..., engine=...)`` or by the module default
(``default_engine()`` — ``$INTERSCRIPT_ENGINE``, else ``"native"``):

* ``"native"`` — the interscript-rs engine compiled into the package
  (``interscript.native``, a PyO3 binding): the same engine every other
  runtime runs, the map sources parsed inside it. The default wherever it
  is built; where it is not (the package's sources deployed without the
  extension) the default routes to the wasm engine.
* ``"wasm"`` — the same engine embedded through wasmtime
  (``interscript.wasm``): the fallback, and selectable per call.
* ``"re"`` — DEPRECATED: the regex executor over the in-package ISC/IMP
  parsers (``engine.py``, ``isc.py``, ``parser.py``). Byte-identical to
  the wasm engine on the rs golden capture (tests_parity/); kept as an
  explicit opt-in (``engine="re"`` or ``INTERSCRIPT_ENGINE=re``) and
  scheduled for removal.
"""
from __future__ import annotations

import os
import threading
import warnings
from pathlib import Path

from . import native
from .engine import Engine, ExecutionError
from .loader import LoadedMap, MapLoader
from .parser import parse_file

__all__ = [
    "map_exist", "map_list", "load_map", "unload_map", "transliterate",
    "Engine", "ExecutionError", "parse_file",
]

_load_paths: list[Path] = (
    [Path(os.environ["INTERSCRIPT_MAPS_PATH"])]
    if os.environ.get("INTERSCRIPT_MAPS_PATH")
    else []
)
_cache: dict[str, Engine] = {}

#: The engines ``load_map`` can run on.
ENGINES = ("native", "wasm", "re")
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
_re_deprecation_warned = False

_RE_DEPRECATION = (
    "the regex executor (engine='re') is deprecated and will be removed in a "
    "future release; the native engine is the default"
)

_NATIVE_UNAVAILABLE = (
    "the native engine (interscript._native) is not built in this interpreter — "
    'the package was deployed without its extension; use engine="wasm"'
)


def default_engine() -> str:
    """The engine ``load_map``/``transliterate`` use when a call does
    not name one."""
    return _DEFAULT_ENGINE


def _select_engine(engine: str | None) -> str:
    """The engine a call runs on; the deprecated one announces itself
    once per process."""
    global _re_deprecation_warned
    kind = default_engine() if engine is None else engine
    if kind not in ENGINES:
        raise ValueError(f"unknown engine {engine!r}; expected one of {ENGINES}")
    if kind == "re" and not _re_deprecation_warned:
        _re_deprecation_warned = True
        warnings.warn(_RE_DEPRECATION, DeprecationWarning, stacklevel=3)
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


def add_load_path(path: str | Path) -> None:
    _load_paths.append(Path(path))


def _find_map(map_name: str) -> Path | None:
    for base in _load_paths:
        for ext in (".imp", ".isc"):
            candidate = base / f"{map_name}{ext}"
            if candidate.is_file():
                return candidate
    return None


def map_exist(map_name: str) -> bool:
    return _find_map(map_name) is not None


def map_list() -> list[str]:
    names = set()
    for base in _load_paths:
        if base.is_dir():
            for f in base.iterdir():
                if f.suffix in (".imp", ".isc"):
                    names.add(f.stem)
    return sorted(names)


def unload_map(map_name: str) -> None:
    """Drop a cached engine. Callers that regenerate a map under the
    same name (the Ruby bridge's synthetic documents) must evict the
    stale engine. On the native and the wasm engines the built map stays
    in the engine (it cannot unload); the next load re-reads the file
    and replaces it."""
    _cache.pop(map_name, None)
    for name in ("wasm", "native"):
        loader = getattr(_local, name, None)
        if loader is not None:
            loader.evict(map_name)


def load_map(
    map_name: str, on_unsupported: str = "raise", engine: str | None = None
) -> Engine | LoadedMap:
    """Load, build and cache a map; returns an object with
    ``transliterate(text, language=...)``.

    ``engine`` selects the engine for this call (``ENGINES``); ``None``
    is the module default. The default routes to the wasm engine where
    the native engine is not built; an explicit ``engine="native"``
    raises there instead. ``on_unsupported`` is the regex executor's knob
    (``"raise"``/``"skip"``); the native and wasm engines have no skip
    mode — an unsupported construct is a load error there whatever the
    flag says."""
    kind = _select_engine(engine)
    if kind == "native":
        if native.available():
            return _native_loader().load(map_name)
        if engine is not None:
            raise ImportError(_NATIVE_UNAVAILABLE)
        kind = "wasm"
    if kind == "wasm":
        return _wasm_loader().load(map_name)
    if map_name in _cache:
        return _cache[map_name]
    path = _find_map(map_name)
    if path is None:
        raise FileNotFoundError(
            f"map {map_name!r} not found in load paths "
            f"({', '.join(str(p) for p in _load_paths) or 'none configured'})"
        )
    if path.suffix == ".isc":
        from .isc import parse_isc_file

        tree = parse_isc_file(path, on_unsupported=on_unsupported)
    else:
        tree = parse_file(path)
    # A `run` into a dependency stays on the same engine.
    executor = Engine(
        tree,
        loader=lambda name: load_map(name, on_unsupported=on_unsupported, engine="re"),
    )
    executor.skipped_unsupported.extend(tree.get("skipped_unsupported", []))
    _cache[map_name] = executor
    return executor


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
    if map_exist(id):
        return load_map(id, engine=engine).transliterate(text, language=language)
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
