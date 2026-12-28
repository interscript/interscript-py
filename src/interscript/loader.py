"""Loading maps into an engine from a load path — the lazy,
dependency-first loader behind the facade.

The same loader serves both engines — ``interscript.wasm.WasmEngine`` and
``interscript.native.NativeEngine``, anything with the
:class:`EngineProtocol` surface. An engine takes ISC SOURCE and needs a
map's dependencies loaded before the map itself (the load names every one
that is not). This
module is the closure walker a lazy host runs before loading: it finds a
map's file on the load path, reads the ``dependency "x"`` declarations
off the source, loads the dependencies depth-first, then the map. The
engine stays the only parser: the declaration scan is a hint for
ordering, and a scan that missed a dependency surfaces as the engine's
own "needs dependencies that are not loaded" error — never as a wrong
transliteration.

Resolution mirrors interscript-rs ``locate``: for every directory, the
``.isc`` file, then the ``.iml`` library; a legacy ``.imp`` map is
rejected with the same message. And the corpus layout is honoured the
way every runtime honours it: a load-path directory named ``<root>/maps``
brings its sibling ``<root>/libs`` along (interscript-rs
``locate::default_load_path`` loads ``maps/maps`` + ``maps/libs``).

Sources reach the engine byte-for-byte: files are read as bytes and
never re-encoded, so the bytes the engine parses are the bytes ``iscrs``
parses.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Callable, Protocol

from .errors import EngineError

__all__ = [
    "BUNDLE_FORMAT",
    "EngineProtocol",
    "LoadedMap",
    "MapLoader",
    "bundle_document",
    "bundle_sources",
    "library_dirs",
    "list_sources",
    "load_path_dirs",
    "load_report",
    "locate",
    "map_dependencies",
]

#: The bundle document's ``format`` — the envelope both engines load.
BUNDLE_FORMAT = "interscript-isc-bundle"

#: A ``dependency "x"`` / ``dependency "x" as alias`` declaration — the
#: target is the first quoted string. Matched anywhere a declaration may
#: start (its own line, or after ``system "..." {`` on the same line);
#: a comment line never matches.
_DEPENDENCY = re.compile(r'^[ \t]*(?:[^#\n]*[\s{])?dependency[ \t]+"([^"]+)"', re.M)

_SOURCE_EXTS = (".isc", ".iml")


def map_dependencies(source: str | bytes) -> list[str]:
    """The ``dependency "x"`` targets a source declares, in order, deduplicated.

    Bytes decode with U+FFFD in place of invalid sequences — the engine's own
    contract — so a stray byte reaches the engine as a parse verdict instead of
    a decode error here (a U+FFFD cannot form the ASCII quotes the scan reads).
    """
    text = source.decode("utf-8", errors="replace") if isinstance(source, bytes) else source
    seen: list[str] = []
    for name in _DEPENDENCY.findall(text):
        if name not in seen:
            seen.append(name)
    return seen


def library_dirs(dirs: list[Path]) -> list[Path]:
    """The directories a load path resolves against: the directories
    themselves plus, for each one named ``maps``, its sibling ``libs``
    when it exists — the corpus layout (``maps/`` next to ``libs/``)."""
    out: list[Path] = []
    for d in dirs:
        if d not in out:
            out.append(d)
        libs = d.parent / "libs"
        if d.name == "maps" and libs.is_dir() and libs not in out:
            out.append(libs)
    return out


def load_path_dirs(dirs: list[Path]) -> list[Path]:
    """Every directory a load path resolves against that exists."""
    return [d for d in library_dirs(dirs) if d.is_dir()]


def locate(dirs: list[Path], name: str) -> Path | None:
    """The file a map name resolves to: per directory, ``.isc`` then
    ``.iml``; earlier directories shadow later ones. ``None`` when no
    directory has it."""
    for base in dirs:
        for ext in _SOURCE_EXTS:
            candidate = base / f"{name}{ext}"
            if candidate.is_file():
                return candidate
    return None


def list_sources(dirs: list[Path]) -> list[str]:
    """Every map name (file stem) that resolves on the load path —
    ``.isc`` and ``.iml`` — in first-seen order, earlier directories
    shadowing later ones for the same stem."""
    names: list[str] = []
    for base in load_path_dirs(dirs):
        for ext in _SOURCE_EXTS:
            for path in sorted(base.glob(f"*{ext}")):
                if path.stem not in names:
                    names.append(path.stem)
    return names


def bundle_sources(dirs: list[Path]) -> dict[str, str]:
    """Every ``.isc``/``.iml`` source on the load path as a bundle's
    ``maps`` table (stem -> source), earlier directories shadowing later
    ones for the same stem — the filesystem side of ``iscrs bundle``."""
    sources: dict[str, str] = {}
    for base in load_path_dirs(dirs):
        for ext in _SOURCE_EXTS:
            for path in sorted(base.glob(f"*{ext}")):
                sources.setdefault(path.stem, path.read_bytes().decode("utf-8", errors="replace"))
    return sources


class EngineProtocol(Protocol):
    """What the loader and :class:`LoadedMap` need from an engine. The wasm
    host (``interscript.wasm.WasmEngine``) and the native host
    (``interscript.native.NativeEngine``) both provide it: maps handed
    over as ISC source and parsed inside, ``MapInfo`` dicts back."""

    version: str

    def has_map(self, name: str) -> bool: ...

    def load_map(self, name: str, source: str | bytes) -> dict[str, Any]: ...

    def map_info(self, name: str) -> dict[str, Any]: ...

    def load_bundle(self, bundle: str | bytes | dict[str, Any]) -> dict[str, Any]: ...

    def transliterate(self, name: str, text: str, language: str | None = None) -> str: ...

    def transliterate_stage(self, name: str, stage: str, text: str, language: str | None = None) -> str: ...

    def transliterate_each(self, name: str, text: str, language: str | None = None) -> list[str]: ...

    def run_map_tests(self, name: str) -> dict[str, Any]: ...


def bundle_document(bundle: str | bytes | dict[str, Any]) -> str | bytes:
    """A bundle as the document the engines take: a ``str`` or ``bytes``
    document as it is, a ``dict`` serialized — a bare ``{name: source}``
    map wrapped in the bundle envelope first."""
    if isinstance(bundle, dict):
        if "maps" not in bundle:
            bundle = {"format": BUNDLE_FORMAT, "version": 1, "maps": bundle}
        return json.dumps(bundle, ensure_ascii=False)
    return bundle


def load_report(report: dict[str, Any]) -> dict[str, Any]:
    """An engine's ``LoadReport`` with the JS facade's derived fields:
    ``loadedNames`` and ``ok``."""
    loaded = report.get("loaded", [])
    failed = report.get("failed", [])
    return {
        "loaded": loaded,
        "loadedNames": [m["name"] for m in loaded],
        "failed": failed,
        "failures": [f"{name}: {message}" for name, message in failed],
        "ok": not failed,
    }


class LoadedMap:
    """One loaded map on an engine, behind the engine interface the facade
    knows (``transliterate(text, language=...)``) — what
    ``interscript.load_map(name)`` returns under the native and the wasm
    engines."""

    def __init__(self, engine: EngineProtocol, name: str, info: dict[str, Any] | None = None) -> None:
        self.engine = engine
        self.name = name
        self.info: dict[str, Any] = info if info is not None else engine.map_info(name)

    @property
    def stages(self) -> list[str]:
        return list(self.info.get("stages", []))

    @property
    def dependencies(self) -> list[str]:
        return list(self.info.get("dependencies", []))

    @property
    def languages(self) -> list[str]:
        return list(self.info.get("languages", []))

    def transliterate(self, text: str, language: str | None = None) -> str:
        return self.engine.transliterate(self.name, text, language)

    def transliterate_stage(self, stage: str, text: str, language: str | None = None) -> str:
        return self.engine.transliterate_stage(self.name, stage, text, language)

    def run_tests(self) -> dict[str, Any]:
        return self.engine.run_map_tests(self.name)

    def __repr__(self) -> str:  # pragma: no cover - diagnostic
        return f"LoadedMap({self.name!r}, engine={self.engine.version!r})"


class MapLoader:
    """A lazy, dependency-first loader over a load path.

    One engine, one name -> :class:`LoadedMap` cache. ``load(name)``
    resolves the file, walks the declared dependencies (a map already in
    the engine is adopted, not reloaded — loading an existing name
    replaces it, so a re-load is only ever a cost), then loads the map.
    A dependency cycle is refused before it recurses.
    """

    def __init__(self, engine: EngineProtocol, dirs: list[Path] | Callable[[], list[Path]]) -> None:
        self.engine = engine
        # The load path is read on every resolution, so a path added
        # after the loader was built is honoured (the facade's list is
        # live).
        self._dirs = dirs
        self._cache: dict[str, LoadedMap] = {}
        self._stale: set[str] = set()
        self._failed: dict[str, Exception] = {}

    @property
    def dirs(self) -> list[Path]:
        """The directories this loader resolves against, libraries included."""
        return library_dirs(list(self._dirs() if callable(self._dirs) else self._dirs))

    def __contains__(self, name: str) -> bool:
        return name in self._cache

    def loaded(self) -> list[str]:
        return sorted(self._cache)

    def failed(self) -> list[str]:
        """The names whose last load failed (cached, not re-parsed)."""
        return sorted(self._failed)

    def evict(self, name: str) -> None:
        """Forget ``name``. The engine keeps the built map (it cannot
        unload); the next ``load`` re-reads the file and replaces it —
        the eviction a caller that regenerated a map under the same name
        needs."""
        self._cache.pop(name, None)
        self._failed.pop(name, None)
        self._stale.add(name)

    def source_path(self, name: str) -> Path:
        path = locate(self.dirs, name)
        if path is None:
            if any((base / f"{name}.imp").is_file() for base in self.dirs):
                raise EngineError(
                    f'legacy .imp map "{name}" (Ruby DSL); the engines take .isc/.iml sources only'
                )
            raise FileNotFoundError(
                f"map {name!r} not found in load paths "
                f"({', '.join(str(p) for p in self.dirs) or 'none configured'})"
            )
        return path

    def read(self, name: str) -> bytes:
        """A map's source, byte-for-byte."""
        return self.source_path(name).read_bytes()

    def closure(self, name: str, _visiting: tuple[str, ...] = ()) -> list[str]:
        """The dependency closure of ``name`` in load order: every
        dependency that is not already in the engine (or is stale)
        before its importer, the map itself last. A dependency that
        resolves to nothing names both ends."""
        if name in _visiting:
            raise EngineError("dependency cycle: " + " -> ".join((*_visiting, name)))
        out: list[str] = []
        for dep in map_dependencies(self.read(name)):
            if dep in out:
                continue
            if self.engine.has_map(dep) and dep not in self._stale:
                continue  # built already: nothing to load for it
            try:
                for d in self.closure(dep, (*_visiting, name)):
                    if d not in out:
                        out.append(d)
            except FileNotFoundError as e:
                raise FileNotFoundError(f'map "{name}" needs dependency "{dep}": {e}') from e
            if dep not in out:
                out.append(dep)
        out.append(name)
        return out

    def load(self, name: str) -> LoadedMap:
        """Load ``name`` and its dependency closure into the engine;
        returns the map. Cached per name — a failure too (a map that
        does not build is not re-parsed on every call; ``evict`` clears
        it)."""
        if name in self._cache:
            return self._cache[name]
        if name in self._failed:
            raise self._failed[name]
        try:
            for target in self.closure(name):
                self._load_one(target)
            return self._cache[name]
        except (EngineError, FileNotFoundError, OSError) as e:
            self._failed[name] = e
            raise

    def _load_one(self, name: str) -> LoadedMap:
        if name in self._cache:
            return self._cache[name]
        if name in self._failed:
            raise self._failed[name]
        try:
            if name in self._stale or not self.engine.has_map(name):
                info = self.engine.load_map(name, self.read(name))
            else:
                # Loaded as someone's dependency: adopt the built document.
                info = self.engine.map_info(name)
        except (EngineError, FileNotFoundError, OSError) as e:
            self._failed[name] = e
            raise
        self._stale.discard(name)
        loaded = LoadedMap(self.engine, name, info)
        self._cache[name] = loaded
        return loaded

    def load_all(self) -> dict:
        """Every source on the load path as one bundle — the engine
        orders the closure itself. Returns the engine's ``LoadReport``
        (per-map tolerant: ``report["ok"]`` says whether all built)."""
        return self.engine.load_bundle(bundle_sources(self.dirs))
