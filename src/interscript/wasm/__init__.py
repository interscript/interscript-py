"""wasmtime embed of the interscript-rs engine — the wasm core of
interscript-py (interscript-py#59).

One binary, ``engine_capi.wasm``: the engine `iscrs` and every JS host
run, compiled to wasm32-unknown-unknown with its C ABI
(interscript-rs ``src/capi.rs``) and vendored under this package with a
``PROVENANCE`` record (the commit, the sha256, the toolchain). This
package is a HOST over it — the import object, the memory contract, the
status codes — and holds no engine logic of its own.

It is the package's fallback engine: the one ``interscript.load_map`` /
``transliterate`` run wherever the native extension
(``interscript._native``) is not built, and selectable per call
(``engine="wasm"``). Requires ``wasmtime`` (a dependency of interscript).
The load-path loader is the one both engines share: ``interscript.loader``.

    from interscript.wasm import WasmEngine
    from interscript.loader import MapLoader

    with WasmEngine() as engine:                     # one engine handle
        engine.load_map("var-Cyrl", source)          # ISC source, verbatim
        engine.transliterate("var-Cyrl", "Яя")

    loader = MapLoader(engine, [Path(".../maps/maps")])   # + its ../libs
    loader.load("iso-rus-Cyrl-Latn-9-2026").transliterate("Кириллица")
"""

from .host import (
    EXPORTS,
    ISCRS_ERR_ENGINE,
    ISCRS_ERR_INVALID_ARGUMENT,
    ISCRS_ERR_PANIC,
    ISCRS_OK,
    ISCRS_PARTIAL,
    WasmEngine,
    WasmEngineError,
    WasmInvalidArgumentError,
    module_version,
    wasm_module_path,
    wasm_sha256,
)

__all__ = [
    "EXPORTS",
    "ISCRS_OK",
    "ISCRS_PARTIAL",
    "ISCRS_ERR_INVALID_ARGUMENT",
    "ISCRS_ERR_ENGINE",
    "ISCRS_ERR_PANIC",
    "WasmEngine",
    "WasmEngineError",
    "WasmInvalidArgumentError",
    "module_version",
    "wasm_module_path",
    "wasm_sha256",
]
