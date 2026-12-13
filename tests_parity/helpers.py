"""Shared plumbing for the engine parity suite (interscript-py#59).

Every engine over the SAME corpus sources, row by row against the
interscript-rs golden capture:

  * the corpus — the maps release (``.isc`` + ``.iml``), located by
    ``INTERSCRIPT_MAPS_PATH`` (its ``../libs`` sibling comes along);
  * the golden capture — interscript-rs ``tests/golden/isc-wf0.jsonl``,
    located by ``INTERSCRIPT_GOLDEN`` or a sibling checkout;
  * the engines, both through the facade — ``native``
    (``interscript.native``, where it is built) and ``wasm``
    (``interscript.wasm``).

An *outcome* is what an engine did with a row: the bytes, or — as the rs
harness writes them — ``\\0error:<message>`` for an engine error, so an
error row compares like an output.

(History: this suite also ran the in-package regex executor against the
wasm engine, leg for leg, and its zero-delta record on the whole capture
was the gate for deprecating and then removing that executor — the
record is in ``src/interscript/wasm/PROVENANCE``.)
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import interscript
import interscript.interscript as facade
from interscript.errors import EngineError

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
SIBLING_ROOT = Path(os.environ.get("PARITY_ROOT", REPO_ROOT.parent))

#: The maps release: ``maps/`` on the load path, ``libs/`` beside it.
MAPS_DIR = Path(os.environ.get("INTERSCRIPT_MAPS_PATH", SIBLING_ROOT / "maps" / "maps"))
#: The rs golden capture (16 322 rows, 453 maps): the sibling
#: interscript-rs checkout (what CI pins, at the PROVENANCE commit), else
#: the repo's own ``tests/golden`` copy — the same rows in the same
#: per-map order (only the map order differs), so a standalone checkout
#: runs the same subset. Which one is in play is printed by the suite.
_GOLDEN_CANDIDATES = (
    os.environ.get("INTERSCRIPT_GOLDEN"),
    SIBLING_ROOT / "interscript-rs" / "tests" / "golden" / "isc-wf0.jsonl",
    REPO_ROOT / "tests" / "golden" / "isc-wf0.jsonl",
)
GOLDEN_WF0 = next((Path(p) for p in _GOLDEN_CANDIDATES if p and Path(p).is_file()), Path(_GOLDEN_CANDIDATES[1]))

FULL = os.environ.get("PARITY_FULL") == "1"

#: The 10 maps the rs wasm parity harness runs (interscript-rs
#: ``tools/wasm-parity/parity.mjs``), chosen for script and dependency
#: coverage — the default subset is their first rows (file order).
PARITY_MAPS = (
    "iso-rus-Cyrl-Latn-9-2026",
    "alalc-ara-Arab-Latn-1997",
    "alalc-amh-Ethi-Latn-1997",
    "alalc-zho-Hani-Latn-2012",
    "bgnpcgn-ell-Grek-Latn-1962",
    "var-kor-Hang-Latn-mr-1939",
    "alalc-hye-Armn-Latn-2022",
    "un-mar-Deva-Latn-2016",
    "bgnpcgn-mkd-Cyrl-Latn-1981",
    "din-grc-Grek-Latn-31634-2011-t1",
)


@dataclass(frozen=True)
class GoldenRow:
    map: str
    src: str
    out: str


def golden_rows() -> list[GoldenRow] | None:
    """Every row of the rs golden capture; ``None`` when absent."""
    if not GOLDEN_WF0.is_file():
        return None
    rows = []
    for line in GOLDEN_WF0.read_text(encoding="utf-8").splitlines():
        if line.strip():
            v = json.loads(line)
            rows.append(GoldenRow(v["map"], v["src"], v["out"]))
    return rows


def golden_subset(rows_per_map: int = 20, maps: tuple[str, ...] = PARITY_MAPS) -> list[GoldenRow]:
    """The first ``rows_per_map`` rows of each of ``maps``, in file order
    — the recorded subset."""
    per_map: dict[str, int] = {}
    out: list[GoldenRow] = []
    for row in golden_rows() or []:
        if row.map not in maps:
            continue
        n = per_map.get(row.map, 0)
        if n >= rows_per_map:
            continue
        per_map[row.map] = n + 1
        out.append(row)
    missing = [m for m in maps if m not in per_map]
    if missing:
        raise RuntimeError(f"no golden rows for: {', '.join(missing)}")
    return out


def maps_of(rows: list[GoldenRow]) -> list[str]:
    seen: list[str] = []
    for r in rows:
        if r.map not in seen:
            seen.append(r.map)
    return seen


def sources_available() -> bool:
    return MAPS_DIR.is_dir()


def wasmtime_version() -> str:
    import importlib.metadata

    return importlib.metadata.version("wasmtime")


def native_available() -> bool:
    """Whether the native engine is built in this interpreter."""
    from interscript import native

    return native.available()


# ----------------------------------------------------------------------
# The engines, behind the one facade
# ----------------------------------------------------------------------

def engine_outcome(kind: str, map_name: str, src: str) -> str:
    """A compiled engine — ``wasm`` or ``native`` — through the facade,
    selected explicitly so that nothing routes; an engine error is the
    ``\\0error:<message>`` value of the rs harness (the capture carries
    no error rows, so any error IS a delta)."""
    try:
        return facade.load_map(map_name, engine=kind).transliterate(src)
    except EngineError as e:
        return f"\0error:{e.message}"


def wasm_outcome(map_name: str, src: str) -> str:
    return engine_outcome("wasm", map_name, src)


def native_outcome(map_name: str, src: str) -> str:
    return engine_outcome("native", map_name, src)


def use_load_path(maps_dir: Path = MAPS_DIR) -> None:
    """Point the facade's load path at the corpus (maps + libs)."""
    facade._load_paths.clear()
    facade.add_load_path(maps_dir)
    if (maps_dir.parent / "libs").is_dir():
        facade.add_load_path(maps_dir.parent / "libs")


@dataclass(frozen=True)
class Delta:
    map: str
    src: str
    golden: str
    #: leg -> what that engine produced for the row
    got: dict[str, str]


def describe(d: Delta) -> str:
    legs = "".join(f"  {leg}={json.dumps(o, ensure_ascii=False)}" for leg, o in d.got.items())
    return (
        f"{d.map}: {json.dumps(d.src, ensure_ascii=False)}{legs}"
        f"  golden={json.dumps(d.golden, ensure_ascii=False)}"
    )
