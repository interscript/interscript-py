"""A3 (WO59): mechanical equivalence checking between two systems.

Mirrors the ruby Interscript::Equivalence contract: probe a sample set
through both systems, report the agreement ratio plus the distinguishing
samples. Both systems run on ONE engine — two names on one engine, each
loaded from its source. The default is a wasm engine built for the call;
any engine with the loader's surface (the native host, or one that
already holds the sources' dependencies) may be passed instead.
"""

from __future__ import annotations

from typing import Any

from .loader import EngineProtocol
from .wasm import WasmEngine

_FIRST = "__equivalence__first"
_SECOND = "__equivalence__second"


def check(
    first_source: str,
    second_source: str,
    samples: list[str],
    engine: EngineProtocol | None = None,
) -> dict[str, Any]:
    """Run ``samples`` through both systems; returns ``tested``,
    ``matched``, ``ratio`` and ``distinguishing`` (the samples whose
    outputs differ, with both outputs). A source the engine cannot build
    raises the engine's own error (``EngineError``)."""
    own = engine is None
    host: EngineProtocol = engine if engine is not None else WasmEngine()
    try:
        host.load_map(_FIRST, first_source)
        host.load_map(_SECOND, second_source)
        distinguishing = []
        tested = matched = 0
        for sample in samples:
            tested += 1
            a = host.transliterate(_FIRST, sample)
            b = host.transliterate(_SECOND, sample)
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
            host.close()
