"""Engine parity over the rs golden capture — interscript-py#59.

Replays rows of interscript-rs ``tests/golden/isc-wf0.jsonl`` (the
cross-runtime contract, 16 322 rows over 453 maps, captured once by
``iscrs capture``) over the maps release through every engine, all
behind the facade, over the SAME sources:

  1. native === golden, byte for byte, on every row — THE GATE for the
     default engine: it is the rs engine linked into the package, so the
     capture is its own output. Any delta here is a build, binding or
     maps-drift defect (never a map's).
  2. wasm === golden, byte for byte — the same gate for the fallback
     engine (a delta is a build, host or maps-drift defect).
  3. re === wasm, byte for byte — THE RECORD the deprecation of the
     regex executor gates on (issue acceptance: "parity byte-exact on
     the full golden pre-deprecation"). In the default mode this leg
     measures and reports; with ``PARITY_STRICT_RE=1`` it asserts zero
     deltas, which is the gate for removing the regex executor.

An error is a value: a row where one engine raises and the other does
not is a delta; both raising is agreement.

Default run: the recorded subset — the first 20 rows of each of the 10
parity maps (the rs harness's row set). ``PARITY_FULL=1`` replays the
whole capture (every map; the wasm instance then holds the whole corpus,
~380 MiB of linear memory) — the nightly/dispatch run
(``.github/workflows/parity-full.yml``). Skips when the maps release or
the capture is absent. The native leg skips where the engine is not
built; the workflows assert that it is, so the gate cannot be skipped
there.
"""

from __future__ import annotations

import json
import os
import time

import pytest

from tests_parity import helpers as H

pytestmark = [
    pytest.mark.skipif(
        not (H.sources_available() and H.golden_rows()),
        reason="maps release / rs golden capture not present",
    ),
    # The regex executor leg selects the deprecated engine explicitly.
    pytest.mark.filterwarnings("ignore:the regex executor:DeprecationWarning"),
]


def _rows() -> list[H.GoldenRow]:
    rows = H.golden_rows()
    assert rows is not None
    return rows if H.FULL else H.golden_subset(20)


def _out_path(name: str) -> str | None:
    out_dir = os.environ.get("PARITY_OUT")
    if not out_dir:
        return None
    os.makedirs(out_dir, exist_ok=True)
    return os.path.join(out_dir, name)


def _write(name: str, deltas: list[H.Delta]) -> None:
    path = _out_path(name)
    if path is None or not deltas:
        return
    with open(path, "w", encoding="utf-8") as f:
        for d in deltas:
            record = {"map": d.map, "src": d.src, "golden": d.golden}
            record.update({leg: o.__dict__ for leg, o in d.got.items()})
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _banner(label: str, rows: list[H.GoldenRow], deltas: list, started: float, loaded: int) -> None:
    mode = "FULL" if H.FULL else "subset"
    print(
        f"[engine-parity] golden {mode} {label}: rows={len(rows)} maps={len(H.maps_of(rows))} "
        f"engine-loaded={loaded} deltas={len(deltas)} in {time.time() - started:.1f}s"
    )
    for d in deltas[:10]:
        print("  DELTA " + H.describe(d))


def _replay(kind: str, rows: list[H.GoldenRow]) -> list[H.Delta]:
    """One engine over the rows: a delta wherever it is not the golden."""
    deltas: list[H.Delta] = []
    for row in rows:
        got = H.engine_outcome(kind, row.map, row.src)
        if not got.ok or got.out != row.out:
            deltas.append(H.Delta(row.map, row.src, row.out, {kind: got}))
    return deltas


@pytest.fixture(scope="module")
def wasm_loaded() -> list[str]:
    """The wasm engine behind the facade, warmed over the row set's maps
    (dependency-first); returns the loaded names."""
    H.use_load_path()
    started = time.time()
    names: list[str] = []
    for name in H.maps_of(_rows()):
        try:
            H.facade.load_map(name, engine="wasm")
        except Exception:  # noqa: BLE001 - recorded per row below
            pass
        names.append(name)
    loader = H.facade._wasm_loader()
    loaded = loader.loaded()
    print(
        f"[engine-parity] maps={H.MAPS_DIR} golden={H.GOLDEN_WF0}\n"
        f"[engine-parity] wasm load: {len(loaded)} maps in {time.time() - started:.1f}s, "
        f"linear memory {loader.engine.memory_bytes / 1048576:.1f} MiB, module {loader.engine.version}, "
        f"wasmtime {H.wasmtime_version()}"
    )
    return loaded


@pytest.fixture(scope="module")
def native_loaded() -> list[str]:
    """The native engine behind the facade, warmed the same way; returns
    the loaded names. Skips where the engine is not built."""
    if not H.native_available():
        pytest.skip("the native engine is not built (maturin develop)")
    H.use_load_path()
    started = time.time()
    for name in H.maps_of(_rows()):
        try:
            H.facade.load_map(name, engine="native")
        except Exception:  # noqa: BLE001 - recorded per row below
            pass
    loader = H.facade._native_loader()
    loaded = loader.loaded()
    print(
        f"[engine-parity] native load: {len(loaded)} maps in {time.time() - started:.1f}s, "
        f"engine {loader.engine.version}"
    )
    return loaded


def test_native_engine_replays_the_rs_golden(native_loaded) -> None:
    """Gate: the native engine — the default — gives the capture's bytes."""
    rows = _rows()
    H.use_load_path()
    started = time.time()
    deltas = _replay("native", rows)
    _banner("native vs golden", rows, deltas, started, len(native_loaded))
    _write(f"native-vs-golden-{'full' if H.FULL else 'subset'}.jsonl", deltas)
    assert deltas == [], (
        f"the native engine diverges from the rs golden on {len(deltas)} row(s); first deltas:\n"
        + "\n".join(H.describe(d) for d in deltas[:10])
    )
    assert len(rows) > 0
    if H.FULL:
        assert len(rows) == 16322, "expected the full capture"


def test_wasm_engine_replays_the_rs_golden(wasm_loaded) -> None:
    """Gate: the wasm engine's bytes are the capture's bytes."""
    rows = _rows()
    H.use_load_path()
    started = time.time()
    deltas = _replay("wasm", rows)
    _banner("wasm vs golden", rows, deltas, started, len(wasm_loaded))
    _write(f"wasm-vs-golden-{'full' if H.FULL else 'subset'}.jsonl", deltas)
    assert deltas == [], (
        f"wasm diverges from the rs golden on {len(deltas)} row(s); first deltas:\n"
        + "\n".join(H.describe(d) for d in deltas[:10])
    )
    assert len(rows) > 0
    if H.FULL:
        assert len(rows) == 16322, "expected the full capture"


def test_re_executor_matches_the_wasm_engine(wasm_loaded) -> None:
    """Record: the regex executor against the wasm engine on the same
    rows; strict under ``PARITY_STRICT_RE=1`` (the removal gate)."""
    rows = _rows()
    H.use_load_path()
    started = time.time()
    deltas: list[H.Delta] = []
    for row in rows:
        re_got = H.re_outcome(row.map, row.src)
        wasm_got = H.wasm_outcome(row.map, row.src)
        if re_got.ok != wasm_got.ok or (re_got.ok and wasm_got.ok and re_got.out != wasm_got.out):
            deltas.append(H.Delta(row.map, row.src, row.out, {"re": re_got, "wasm": wasm_got}))
    _banner("re vs wasm", rows, deltas, started, len(wasm_loaded))
    _write(f"re-vs-wasm-{'full' if H.FULL else 'subset'}.jsonl", deltas)
    assert len(rows) > 0
    if H.STRICT_RE:
        assert deltas == [], (
            f"the regex executor disagrees with the wasm engine on {len(deltas)} row(s); "
            f"first deltas:\n" + "\n".join(H.describe(d) for d in deltas[:10])
        )
    else:
        # The measurement is the record; what must hold is that the leg
        # ran to the end over real rows on a real engine.
        assert len(wasm_loaded) > 0


@pytest.mark.skipif(not H.FULL, reason="the whole-corpus leg: PARITY_FULL=1 (nightly/dispatch)")
@pytest.mark.parametrize("kind", ["wasm", "native"])
def test_embedded_tests_through_each_engine(kind, wasm_loaded, native_loaded) -> None:
    """Every loaded map's own embedded tests through an engine
    (``run_map_tests``) — the coverage number the README states,
    measured, not claimed. Reported, not gated."""
    if kind == "native" and not H.native_available():
        pytest.skip("the native engine is not built")
    loaded = native_loaded if kind == "native" else wasm_loaded
    engine = getattr(H.facade, f"_{kind}_loader")().engine
    maps = passed = failed = 0
    failing: list[str] = []
    for name in loaded:
        report = engine.run_map_tests(name)
        if not report["passed"] and not report["failed"]:
            continue  # a library: nothing to test
        maps += 1
        passed += report["passed"]
        failed += report["failed"]
        if report["failed"]:
            failing.append(f"{name} ({report['failed']})")
    print(
        f"[engine-parity] embedded tests through the {kind} engine: {maps} maps, "
        f"{passed} passed, {failed} failed; maps with failures: {failing}"
    )
    assert maps > 400
