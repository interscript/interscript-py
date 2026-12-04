"""The wasmtime host for ``engine_capi.wasm`` — the C ABI of interscript-rs.

interscript-py#59. The module is the interscript-rs engine (the one
``iscrs`` and every JS host run) compiled to wasm32-unknown-unknown with
its C ABI (``src/capi.rs``, feature ``capi``) and vendored next to this
file with a PROVENANCE record. This package is a HOST: the import
object, the memory contract, the status codes — no engine logic of its
own, so every output is the engine's.

The contract, in full, is the module documentation on interscript-rs
``src/capi.rs`` and ``tools/wasm/README.md`` ("C ABI"); the reference
host is ``tests/wasm_capi.rs``. What the host must do:

* **Imports.** The module is not import-free: parsanol enables
  ``getrandom/wasm_js`` on wasm32, so wasm-bindgen's runtime comes
  along. Every import is stubbed by ROLE (the stable part of the name,
  never the per-build hash): ``getRandomValues`` writes ``len`` bytes at
  ``ptr`` — the engine's outputs do not depend on them (they seed
  hashers) — and the rest never run from the C exports.
* **Memory.** Inputs are written into ``iscrs_alloc`` memory and
  released with ``iscrs_free``; every string export writes a
  ``(ptr, len)`` pair through its last two parameters into an 8-byte
  host cell, and the buffer is copied out and released exactly once.
  Allocations may grow linear memory, so the memory base is never
  cached across calls (``Memory.read``/``write`` re-read it).
* **Status.** ``0`` ok, ``1`` partial bundle load, ``-1`` invalid
  argument (a host bug), ``-2`` engine error (``iscrs_last_error`` has
  the message), ``-3`` a caught panic (the wasm32 target aborts, so a
  panic is a wasmtime trap — drop the instance).
* **Threads.** One engine per thread, no re-entrancy: the engine is
  single-threaded inside and so is a wasm instance.
"""

from __future__ import annotations

import json
import struct
import threading
from pathlib import Path
from typing import Any, Callable

from wasmtime import (
    Caller,
    Config,
    Engine as WtEngine,
    Func,
    FuncType,
    Linker,
    Module,
    Store,
)

__all__ = [
    "WasmEngine",
    "WasmEngineError",
    "WasmInvalidArgumentError",
    "LoadedMap",
    "EXPORTS",
    "ISCRS_OK",
    "ISCRS_PARTIAL",
    "ISCRS_ERR_INVALID_ARGUMENT",
    "ISCRS_ERR_ENGINE",
    "ISCRS_ERR_PANIC",
    "wasm_module_path",
    "wasm_sha256",
    "module_version",
]

HERE = Path(__file__).resolve().parent

#: The module a host embeds: ``capi/engine_capi.wasm`` of
#: ``tools/wasm/build.sh`` — no JS glue, the exports read straight off
#: the instance. Its provenance (commit, sha256, toolchain) is in
#: ``PROVENANCE`` next to it.
MODULE_FILE = HERE / "engine_capi.wasm"
PROVENANCE_FILE = HERE / "PROVENANCE"

#: The C-ABI export surface, by name — a module that lacks any of these
#: is not the module this host was written against.
EXPORTS = (
    "iscrs_version",
    "iscrs_engine_new",
    "iscrs_engine_free",
    "iscrs_alloc",
    "iscrs_free",
    "iscrs_load_bundle",
    "iscrs_load_map",
    "iscrs_last_load_report",
    "iscrs_transliterate",
    "iscrs_transliterate_lang",
    "iscrs_transliterate_stage",
    "iscrs_map_count",
    "iscrs_has_map",
    "iscrs_map_names",
    "iscrs_map_info",
    "iscrs_run_map_tests",
    "iscrs_last_error",
)

ISCRS_OK = 0
ISCRS_PARTIAL = 1
ISCRS_ERR_INVALID_ARGUMENT = -1
ISCRS_ERR_ENGINE = -2
ISCRS_ERR_PANIC = -3

_BUNDLE_FORMAT = "interscript-isc-bundle"


class WasmEngineError(ValueError):
    """The engine refused a call: a map that did not parse or build, an
    unknown map or stage, a malformed bundle document. ``status`` is the
    C-ABI code (``-2`` engine, ``-3`` a caught panic) and ``message``
    is ``iscrs_last_error`` — the same text the JS facade throws.

    A ``ValueError``: the input — a source, a name, a document — is
    what the engine rejected, and the facade's ``ExecutionError`` is
    this class (``except ValueError`` keeps working for those callers)."""

    def __init__(self, message: str, status: int = ISCRS_ERR_ENGINE) -> None:
        super().__init__(message)
        self.message = message
        self.status = status


class WasmInvalidArgumentError(WasmEngineError):
    """``-1`` from the ABI: a null handle or pointer. Reaching this from
    this host is a bug in the host, not in a map."""

    def __init__(self, message: str) -> None:
        super().__init__(message, ISCRS_ERR_INVALID_ARGUMENT)


# ----------------------------------------------------------------------
# The import object — by role, never by hash
# ----------------------------------------------------------------------

def role_of(name: str) -> str:
    """The role an imported function plays for this module. Names are
    wasm-bindgen's; some carry a per-build hash, so the stable part is
    matched (``tests/wasm_capi.rs`` ``role_of`` is the reference)."""
    if "getRandomValues" in name:
        return "random"
    if "__wbindgen_throw" in name:
        return "throw"
    if "externref_table_grow" in name:
        return "table_grow"
    return "noop"


def _stub(role: str, results: int, calls: dict[str, int], name: str) -> Callable[..., Any]:
    """One stub per role. Only ``random`` is ever reached from the C
    exports (once per bundle load); the rest are inert for a host that
    never hands the module a JS value. Every call is counted, by import
    name, on the engine's ``import_calls``."""

    def random(caller: Caller, *args: Any) -> Any:
        calls[name] = calls.get(name, 0) + 1
        # crypto.getRandomValues(view): the last two arguments are
        # (ptr, len) in every wasm-bindgen shape.
        ptr, ln = args[-2], args[-1]
        memory = caller.get("memory")
        memory.write(caller, bytes((ptr + i) & 0xFF for i in range(ln)), ptr)
        return 0 if results else None  # Result<(), JsValue>: 0 is Ok

    def throw(caller: Caller, *args: Any) -> Any:
        calls[name] = calls.get(name, 0) + 1
        ptr, ln = args[-2], args[-1]
        memory = caller.get("memory")
        text = bytes(memory.read(caller, ptr, ptr + ln)).decode("utf-8", "replace")
        raise WasmEngineError(f"wasm-bindgen throw: {text}")

    def table_grow(_caller: Caller, *_args: Any) -> Any:
        calls[name] = calls.get(name, 0) + 1
        return -1  # nothing to grow: no JS value was ever passed

    def noop(_caller: Caller, *_args: Any) -> Any:
        calls[name] = calls.get(name, 0) + 1
        return 0 if results else None

    return {"random": random, "throw": throw, "table_grow": table_grow}.get(role, noop)


def define_imports(
    linker: Linker, module: Module, calls: dict[str, int] | None = None
) -> list[str]:
    """Define every function the module imports, stubbed by role; returns
    the ``module::name params->results`` strings, for the record.
    ``calls`` (when given) counts every call per import name."""
    calls = {} if calls is None else calls
    described: list[str] = []
    for imp in module.imports:
        ty = imp.type
        params, results = list(ty.params), list(ty.results)
        described.append(f"{imp.module}::{imp.name} {params} -> {results}")
        linker.define_func(
            imp.module,
            imp.name,
            FuncType(params, results),
            _stub(role_of(imp.name), len(results), calls, imp.name),
            access_caller=True,
        )
    return described


# ----------------------------------------------------------------------
# The compiled module — once per process
# ----------------------------------------------------------------------

_compile_lock = threading.Lock()
_compiled: tuple[WtEngine, Module] | None = None


def wasm_module_path() -> Path:
    """Where the vendored module is looked up: ``$INTERSCRIPT_WASM``
    overrides the packaged file (a locally rebuilt module, for a parity
    run against a fresh build)."""
    import os

    override = os.environ.get("INTERSCRIPT_WASM")
    return Path(override) if override else MODULE_FILE


def _compiled_module() -> tuple[WtEngine, Module]:
    global _compiled
    with _compile_lock:
        if _compiled is None:
            _compiled = _compile(wasm_module_path())
        return _compiled


def _compile(path: Path) -> tuple[WtEngine, Module]:
    config = Config()
    # The module is already wasm-opt -Oz; cranelift at Speed costs a
    # few more seconds of compile and buys back far more on a corpus
    # load (the setting tests/wasm_capi.rs runs with).
    config.cranelift_opt_level = "speed"
    engine = WtEngine(config)
    module = Module.from_file(engine, str(path))
    return engine, module


def module_version(path: Path | None = None) -> str:
    """The crate version that built the module at ``path`` — read from
    the module itself (``iscrs_version``), on a throwaway engine."""
    return WasmEngine(path).version


def wasm_sha256(path: Path | None = None) -> str:
    """sha256 of the module bytes — the PROVENANCE record's key."""
    import hashlib

    return hashlib.sha256((path or wasm_module_path()).read_bytes()).hexdigest()


# ----------------------------------------------------------------------
# The engine
# ----------------------------------------------------------------------

class WasmEngine:
    """One ``iscrs_engine_new`` handle on one instantiated module.

    Maps arrive as ISC SOURCE (``load_map`` / ``load_bundle``) and are
    parsed and built inside the module — the same bytes ``iscrs`` would
    parse. An engine is fully determined by the sources loaded into it
    and shares nothing with any other; drop it to release its linear
    memory wholesale (wasm memory never shrinks, so a long-lived engine
    over many maps is a footprint decision — see the README's sizing
    table).

    ``module_path`` defaults to the vendored module, compiled once per
    process and shared by every engine (instantiation is per engine).
    """

    def __init__(self, module_path: str | Path | None = None) -> None:
        if module_path is not None:
            wt_engine, module = _compile(Path(module_path))
        else:
            wt_engine, module = _compiled_module()
        self._wt_engine = wt_engine
        self._module = module
        linker = Linker(wt_engine)
        #: How often each imported function was called (the record of
        #: which imports the engine path reaches).
        self.import_calls: dict[str, int] = {}
        self.imports = define_imports(linker, module, self.import_calls)
        self._store: Store = Store(wt_engine)
        instance = linker.instantiate(self._store, module)
        exports = instance.exports(self._store)
        self._x: dict[str, Func] = {}
        for name in EXPORTS:
            try:
                self._x[name] = exports[name]
            except Exception as e:  # pragma: no cover - a wrong module
                raise WasmEngineError(f"module lacks export {name!r}") from e
        self._memory = exports["memory"]
        self._handle: int = self._x["iscrs_engine_new"](self._store)
        if not self._handle:  # pragma: no cover - cannot happen
            raise WasmEngineError("iscrs_engine_new returned null")
        # The out-parameter cell: 8 bytes of host memory, `p` and `p+4`.
        self._cell = self._alloc(8)
        self._closed = False

    # -- lifecycle ---------------------------------------------------------

    def close(self) -> None:
        """Release the engine handle. The instance (and its memory) goes
        with the object."""
        if not self._closed:
            self._closed = True
            self._x["iscrs_engine_free"](self._store, self._handle)
            self._free(self._cell, 8)

    def __enter__(self) -> "WasmEngine":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def __repr__(self) -> str:  # pragma: no cover - diagnostic
        return f"WasmEngine(version={self.version!r}, maps={self.map_count()})"

    @property
    def memory_bytes(self) -> int:
        """Linear memory currently reserved by the instance."""
        return self._memory.data_len(self._store)

    # -- the memory contract -------------------------------------------------

    def _check_open(self) -> None:
        if self._closed:
            raise WasmEngineError("engine is closed")

    def _alloc(self, n: int) -> int:
        return self._x["iscrs_alloc"](self._store, n)

    def _free(self, ptr: int, n: int) -> None:
        if ptr:
            self._x["iscrs_free"](self._store, ptr, n)

    def _put(self, data: bytes) -> tuple[int, int]:
        """``iscrs_alloc(len)``, the bytes written in — the input protocol.
        Empty input is the null pointer with length 0."""
        if not data:
            return 0, 0
        ptr = self._alloc(len(data))
        # Memory may have grown since the last call: write re-reads it.
        self._memory.write(self._store, data, ptr)
        return ptr, len(data)

    def _take(self) -> str:
        """Read the ``(ptr, len)`` pair the module wrote into the cell,
        copy the bytes out, release the buffer exactly once."""
        ptr, ln = struct.unpack("<II", bytes(self._memory.read(self._store, self._cell, self._cell + 8)))
        if ptr == 0:
            return ""
        out = bytes(self._memory.read(self._store, ptr, ptr + ln))
        self._free(ptr, ln)
        return out.decode("utf-8")

    def _call(self, export: str, *args: int) -> int:
        """One export call; the raw status code."""
        self._check_open()
        return self._x[export](self._store, *args)

    def _out(self, export: str, *args: int) -> str:
        """An export that returns a string through the cell."""
        rc = self._call(export, *args, self._cell, self._cell + 4)
        return self._checked(rc, lambda: self._take())

    def _checked(self, rc: int, produce: Callable[[], Any]) -> Any:
        if rc == ISCRS_OK:
            return produce()
        raise self._error(rc)

    def _error(self, rc: int) -> WasmEngineError:
        message = self.last_error()
        if rc == ISCRS_ERR_INVALID_ARGUMENT:
            return WasmInvalidArgumentError(message)
        return WasmEngineError(message, rc)

    # -- introspection -------------------------------------------------------

    @property
    def version(self) -> str:
        """The crate version that built the module."""
        return self._out("iscrs_version")

    def map_count(self) -> int:
        return self._call("iscrs_map_count", self._handle)

    def has_map(self, name: str) -> bool:
        p, n = self._put(name.encode("utf-8"))
        try:
            return self._call("iscrs_has_map", self._handle, p, n) == 1
        finally:
            self._free(p, n)

    def map_names(self) -> list[str]:
        return json.loads(self._out("iscrs_map_names", self._handle))

    def map_info(self, name: str) -> dict[str, Any]:
        """``MapInfo``: name, systemCode, stages, rulesets, dependencies,
        languages, tests."""
        p, n = self._put(name.encode("utf-8"))
        try:
            return json.loads(self._out("iscrs_map_info", self._handle, p, n))
        finally:
            self._free(p, n)

    def last_error(self) -> str:
        """The message of the last failed call on this engine. Reading
        it is itself a successful call, so the engine clears it — empty
        after a success, and empty on a second read. (``WasmEngineError``
        carries the message of the failure that raised it.)"""
        return self._out("iscrs_last_error", self._handle)

    def last_load_report(self) -> dict[str, Any] | None:
        """The JSON ``LoadReport`` of the last bundle load, if any."""
        report = self._out("iscrs_last_load_report", self._handle)
        return json.loads(report) if report else None

    # -- loading -------------------------------------------------------------

    def load_map(self, name: str, source: str | bytes) -> dict[str, Any]:
        """Load one ISC source under ``name``. Its dependencies must
        already be loaded — the engine's error names every one that is
        not (``loader.MapLoader`` walks the closure). Loading an existing
        name replaces it. Returns ``MapInfo``."""
        src = source.encode("utf-8") if isinstance(source, str) else source
        np, nn = self._put(name.encode("utf-8"))
        sp, sn = self._put(src)
        try:
            rc = self._call("iscrs_load_map", self._handle, np, nn, sp, sn)
        finally:
            self._free(np, nn)
            self._free(sp, sn)
        return self._checked(rc, lambda: self.map_info(name))

    def load_bundle(self, bundle: str | bytes | dict[str, Any]) -> dict[str, Any]:
        """Load a bundle — ``{"format": "interscript-isc-bundle",
        "version": 1, "maps": {name: source}}``, or a bare ``{name:
        source}`` map (wrapped here) — dependency-first and per-map
        tolerant: returns the ``LoadReport`` (``loaded``,
        ``loadedNames``, ``failed``, ``failures``, ``ok``). A map that
        cannot build fails itself and its importers, the rest still
        load; only a malformed document raises."""
        if isinstance(bundle, dict):
            if "maps" not in bundle:
                bundle = {"format": _BUNDLE_FORMAT, "version": 1, "maps": bundle}
            bundle = json.dumps(bundle, ensure_ascii=False)
        data = bundle.encode("utf-8") if isinstance(bundle, str) else bundle
        p, n = self._put(data)
        try:
            rc = self._call("iscrs_load_bundle", self._handle, p, n)
        finally:
            self._free(p, n)
        if rc not in (ISCRS_OK, ISCRS_PARTIAL):
            raise self._error(rc)
        report = self.last_load_report() or {}
        return self.report(report)

    @staticmethod
    def bundle_document(maps: dict[str, str]) -> bytes:
        """Serialize ``{name: source}`` as the bundle document."""
        return json.dumps({"format": _BUNDLE_FORMAT, "version": 1, "maps": maps}, ensure_ascii=False).encode("utf-8")

    @staticmethod
    def report(report: dict[str, Any]) -> dict[str, Any]:
        """The engine's ``LoadReport`` with the JS facade's derived
        fields: ``loadedNames`` and ``ok``."""
        loaded = report.get("loaded", [])
        failed = report.get("failed", [])
        return {
            "loaded": loaded,
            "loadedNames": [m["name"] for m in loaded],
            "failed": failed,
            "failures": [f"{name}: {message}" for name, message in failed],
            "ok": not failed,
        }

    # -- running -------------------------------------------------------------

    def transliterate(self, name: str, text: str, language: str | None = None) -> str:
        """``Interscript.transliterate``: stage ``main``, no language
        selection unless ``language`` is given (an undeclared language is
        inert, as in the ISC-WF-1 §5.1 default)."""
        np, nn = self._put(name.encode("utf-8"))
        tp, tn = self._put(text.encode("utf-8"))
        try:
            if language is None:
                return self._out("iscrs_transliterate", self._handle, np, nn, tp, tn)
            lp, ln = self._put(language.encode("utf-8"))
            try:
                return self._out("iscrs_transliterate_lang", self._handle, np, nn, tp, tn, lp, ln)
            finally:
                self._free(lp, ln)
        finally:
            self._free(np, nn)
            self._free(tp, tn)

    def transliterate_stage(self, name: str, stage: str, text: str, language: str | None = None) -> str:
        """Run one named stage of ``name``."""
        np, nn = self._put(name.encode("utf-8"))
        sp, sn = self._put(stage.encode("utf-8"))
        tp, tn = self._put(text.encode("utf-8"))
        lp, ln = self._put(language.encode("utf-8") if language is not None else b"")
        try:
            return self._out("iscrs_transliterate_stage", self._handle, np, nn, sp, sn, tp, tn, lp, ln)
        finally:
            for p, n in ((np, nn), (sp, sn), (tp, tn), (lp, ln)):
                self._free(p, n)

    def run_map_tests(self, name: str) -> dict[str, Any]:
        """The map's own embedded tests: ``{passed, failed, failures}``."""
        p, n = self._put(name.encode("utf-8"))
        try:
            return json.loads(self._out("iscrs_run_map_tests", self._handle, p, n))
        finally:
            self._free(p, n)


class LoadedMap:
    """One loaded map on a :class:`WasmEngine`, behind the engine
    interface the facade knows (``transliterate(text, language=...)``) —
    what ``interscript.load_map(name, engine="wasm")`` returns."""

    def __init__(self, engine: WasmEngine, name: str, info: dict[str, Any] | None = None) -> None:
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
