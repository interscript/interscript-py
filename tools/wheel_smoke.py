#!/usr/bin/env python3
"""Smoke-test an INSTALLED interscript: the native engine is the one the
wheel carries, and it converts through the facade.

    python tools/wheel_smoke.py <maps directory>

Prints the interpreter, the package's location and the engine's version,
so a wheel's log says exactly what was exercised; exits non-zero on any
failure. The release workflow runs it on every platform it builds a
wheel for, at both ends of the range the wheel claims to serve.
"""

from __future__ import annotations

import platform
import sys
from pathlib import Path

import interscript
from interscript import native
from interscript.native import NativeEngine

# The cases transliterate Cyrillic and German, and a Windows console
# defaults to cp1252: the smoke's own output must survive any console.
sys.stdout.reconfigure(encoding="utf-8")

CASES = (
    ("bgnpcgn-ukr-Cyrl-Latn-2019", "Антон", "Anton"),
    ("un-bul-Cyrl-Latn-1977", "нос Бяга БЯГА", "nos Bjaga BJAGA"),
    ("bgnpcgn-deu-Latn-Latn-2000", "Tschüß!", "Tschueß!"),
)


def main() -> int:
    maps = Path(sys.argv[1])
    package = Path(interscript.__file__).resolve().parent
    print(
        f"python {platform.python_version()} on {platform.system()} {platform.machine()}; "
        f"package {package}"
    )
    if not native.available():
        print("FAIL: the native engine is not built into this install")
        return 1
    engine = NativeEngine()
    print(f"native engine: module {Path(engine._native.__file__).name}, engine {engine.version}")
    interscript.add_load_path(maps)
    for name, text, expected in CASES:
        loaded = interscript.load_map(name)
        if not isinstance(loaded.engine, NativeEngine):
            print(f"FAIL: {name} was served by {type(loaded.engine).__name__}")
            return 1
        got = loaded.transliterate(text)
        if got != expected:
            print(f"FAIL: {name}({text!r}) = {got!r}, expected {expected!r}")
            return 1
        print(f"ok  {name}  {text!r} -> {got!r}")
    print(f"PASS: {len(CASES)} maps through the native engine")
    return 0


if __name__ == "__main__":
    sys.exit(main())
