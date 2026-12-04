"""A3 (WO59): mechanical equivalence checking between two systems.

Mirrors the ruby Interscript::Equivalence contract: probe a sample set
through both systems, report the agreement ratio plus the distinguishing
samples. Both systems run on the wasm engine — two names on one engine,
each loaded from its source; a source that declares dependencies must
bring them (pass an ``engine`` that already holds them).
"""

from __future__ import annotations

from typing import Any

from .wasm import WasmEngine

_FIRST = "__equivalence__first"
_SECOND = "__equivalence__second"


def check(
    first_source: str,
    second_source: str,
    samples: list[str],
    engine: WasmEngine | None = None,
) -> dict[str, Any]:
    """Run ``samples`` through both systems; returns ``tested``,
    ``matched``, ``ratio`` and ``distinguishing`` (the samples whose
    outputs differ, with both outputs). A source the engine cannot build
    raises ``WasmEngineError``."""
    own = engine is None
    wasm = engine if engine is not None else WasmEngine()
    try:
        wasm.load_map(_FIRST, first_source)
        wasm.load_map(_SECOND, second_source)
        distinguishing = []
        tested = matched = 0
        for sample in samples:
            tested += 1
            a = wasm.transliterate(_FIRST, sample)
            b = wasm.transliterate(_SECOND, sample)
            if a == b:
                matched += 1
            else:
                distinguishing.append({"sample": sample, "first": a, "second": b})
        ratio = 1.0 if tested == 0 else matched / tested
        return {
            "tested": tested,
            "matched": matched,
            "ratio": ratio,
            "distinguishing": distinguishing,
        }
    finally:
        if own:
            wasm.close()
