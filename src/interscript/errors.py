"""The exception types every engine in the package raises.

An engine refuses a call the same way wherever it runs: an
:class:`EngineError` whose ``message`` is the engine's own text — the
bytes ``iscrs`` prints. A transport adds what is its own (the wasm host
its C-ABI status code, the native host its error kind); a caller catches
the one base.
"""

from __future__ import annotations

__all__ = ["EngineError"]


class EngineError(Exception):
    """An engine refused a call: a map that did not parse or build, an
    unknown map or stage, a malformed bundle document — or a source no
    engine takes (a legacy ``.imp`` map). ``message`` is the engine's own
    text."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message
