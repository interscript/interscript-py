"""The native engine: the interscript-rs core linked into the package.

The extension module ``interscript._native`` is the interscript-rs engine
— the one ``iscrs`` and every JS host run — bound with PyO3 (the crate
the repository's ``Cargo.toml`` declares, sources under
``ext/interscript_native``; its ``PROVENANCE.md`` names the engine's crate
version and commit). It is the same engine the vendored
``engine_capi.wasm`` is, linked instead of instantiated — so there is no
import object, no linear memory and no status-code protocol here: maps
are handed over as ISC source, byte for byte, and parsed inside, and
every refusal is the engine's own text in a typed exception.

This module is the host over it: the engine interface the shared loader
knows (``interscript.loader.EngineProtocol``), the binding's exceptions
mapped to the package's, the bundle document handling. It holds no
engine logic of its own.

Threads: an engine belongs to the thread that created it — the engine
keeps its documents behind reference counts that are not safe across
threads. The host refuses a call from another thread with a
``RuntimeError`` (the binding itself would panic), so one engine per
thread is the contract, as for the wasm engine.
"""

from __future__ import annotations

import importlib
import threading
from typing import Any

from ..errors import EngineError
from ..loader import bundle_document, load_report

__all__ = ["MODULE", "NativeEngine", "NativeEngineError"]

MODULE = "interscript._native"

#: The binding's exception classes by the engine error kind each carries.
_KINDS = {
    "ParseError": "parse",
    "MapNotFoundError": "map_not_found",
    "DependencyCycleError": "dependency_cycle",
    "UnsupportedError": "unsupported",
    "MapLogicError": "map_logic",
    "ModelError": "model",
    "IoError": "io",
}


class NativeEngineError(EngineError):
    """The native engine refused a call. ``kind`` is the engine's own
    classification of the cause — ``parse``, ``map_not_found``,
    ``dependency_cycle``, ``unsupported``, ``map_logic``, ``model`` or
    ``io``."""

    def __init__(self, message: str, kind: str) -> None:
        super().__init__(message)
        self.kind = kind


class NativeEngine:
    """One engine handle (``interscript._native.Engine``): the maps
    loaded into it, parsed and built here — the same bytes ``iscrs``
    parses. An engine shares nothing with any other, belongs to the
    thread that created it, and is released with the object."""

    def __init__(self) -> None:
        self._native = importlib.import_module(MODULE)
        self._engine = self._native.Engine()
        self._owner = threading.get_ident()

    def __repr__(self) -> str:  # pragma: no cover - diagnostic
        return f"NativeEngine(version={self.version!r}, maps={self.map_count()})"

    @property
    def version(self) -> str:
        """The engine crate's version."""
        return self._native.version()

    def __enter__(self) -> NativeEngine:
        return self

    def __exit__(self, *_exc: Any) -> None:
        return None

    def _run(self, method: str, *args: Any) -> Any:
        """One engine call, on the thread that owns it; its refusal mapped
        to the package's exception."""
        if threading.get_ident() != self._owner:
            raise RuntimeError(
                "a NativeEngine belongs to the thread that created it — create one per thread "
                "(interscript.load_map already keeps one per thread)"
            )
        try:
            return getattr(self._engine, method)(*args)
        except self._native.InterscriptError as e:
            raise NativeEngineError(str(e), _KINDS.get(type(e).__name__, "error")) from None

    # -- introspection -------------------------------------------------------

    def map_count(self) -> int:
        return self._run("map_count")

    def has_map(self, name: str) -> bool:
        return self._run("has_map", name)

    def map_names(self) -> list[str]:
        return self._run("map_names")

    def map_info(self, name: str) -> dict[str, Any]:
        """``MapInfo`` of a loaded map: name, system_code, stages,
        rulesets, dependencies, languages, tests."""
        info = self._run("map_info", name)
        if info is None:
            raise NativeEngineError(f'map "{name}" is not loaded', "map_not_found")
        return info

    # -- loading -------------------------------------------------------------

    def load_map(self, name: str, source: str | bytes) -> dict[str, Any]:
        """Load one ISC source under ``name``. Its dependencies must
        already be loaded — the engine's error names every one that is
        not (``interscript.loader.MapLoader`` walks the closure). Loading
        an existing name replaces it. Returns ``MapInfo``."""
        return self._run("load_map", name, source)

    def load_bundle(self, bundle: str | bytes | dict[str, Any]) -> dict[str, Any]:
        """Load a bundle — ``{"format": "interscript-isc-bundle",
        "version": 1, "maps": {name: source}}``, or a bare ``{name:
        source}`` map (wrapped here) — dependency-first and per-map
        tolerant: returns the ``LoadReport`` (``loaded``,
        ``loadedNames``, ``failed``, ``failures``, ``ok``). A map that
        cannot build fails itself and its importers, the rest still
        load; only a malformed document raises."""
        return load_report(self._run("load_bundle", bundle_document(bundle)))

    # -- running -------------------------------------------------------------

    def transliterate(self, name: str, text: str, language: str | None = None) -> str:
        """``Interscript.transliterate``: stage ``main``, no language
        selection unless ``language`` is given (an undeclared language is
        inert, as in the ISC-WF-1 §5.1 default)."""
        return self._run("transliterate", name, text, language)

    def transliterate_stage(self, name: str, stage: str, text: str, language: str | None = None) -> str:
        """Run one named stage of ``name``."""
        return self._run("transliterate_stage", name, stage, text, language)

    def transliterate_each(self, name: str, text: str, language: str | None = None) -> list[str]:
        """``Interscript.transliterate_each``: every combination of the
        to-side ``any(...)`` alternatives, in the engine's enumeration
        order (the first choice varies slowest)."""
        return list(self._run("transliterate_each", name, text, language))

    def run_map_tests(self, name: str) -> dict[str, Any]:
        """The map's own embedded tests: ``{passed, failed, failures}``."""
        return self._run("run_map_tests", name)
