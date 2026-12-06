"""The native engine — the interscript-rs core linked into the package.

``interscript._native`` is the engine the C ABI and the vendored ``.wasm``
module wrap, bound with PyO3 (the crate the repository's ``Cargo.toml``
declares) and compiled into the wheel. ``host.py`` is a HOST over it and
holds no engine logic of its own.

It is the facade's default engine wherever it is built
(``interscript.load_map`` / ``transliterate``); ``available()`` says
whether it is, and the facade routes to the wasm engine when it is not.

    from interscript.native import NativeEngine
    from interscript.loader import MapLoader

    loader = MapLoader(NativeEngine(), [Path(".../maps/maps")])
    loader.load("iso-rus-Cyrl-Latn-9-2026").transliterate("Кириллица")
"""

import importlib
import importlib.util

from .host import MODULE, NativeEngine, NativeEngineError

__all__ = ["MODULE", "NativeEngine", "NativeEngineError", "available"]

_available: bool | None = None


def available() -> bool:
    """Whether the native engine is loaded in this interpreter: ``False``
    where ``interscript._native`` was not built — the package's sources
    deployed without the extension — and then the facade's default routes
    to the wasm engine. A module that is present but fails to load raises
    here: a broken install must surface, not fall back."""
    global _available
    if _available is None:
        if importlib.util.find_spec(MODULE) is None:
            _available = False
        else:
            importlib.import_module(MODULE)
            _available = True
    return _available
