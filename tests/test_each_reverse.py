"""`transliterate_each` (the to-side any(...) enumeration, Ruby order) and
the reversed-name lookup (`DSL.parse` parity: an id naming no map file is
tried as the reverse of a map on the load path, and the engine runs the
reversed document) — plus the wasm host's reverse-mode exports and their
parity with the native engine on corpus maps."""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path

import pytest

import interscript
import interscript.interscript as facade
from interscript import native
from interscript.loader import MapLoader
from interscript.native import NativeEngine

MAPS = Path(
    os.environ.get("INTERSCRIPT_MAPS_PATH", Path(__file__).parent.parent.parent / "maps" / "maps")
)
GOLDEN = Path(__file__).parent / "golden" / "isc-wf0.jsonl"

#: Corpus maps covering several scripts (from the rs wasm parity harness's
#: map set, tests_parity.helpers.PARITY_MAPS). alalc-amh-Ethi-Latn-1997 is
#: left out: its first golden row meets 32 to-side any() rules, so the
#: enumeration product is 2**32 — wasm32 (usize) reports the overflow,
#: a 64-bit native engine tries to enumerate it.
CORPUS_MAPS = (
    "iso-rus-Cyrl-Latn-9-2026",
    "alalc-ara-Arab-Latn-1997",
    "alalc-zho-Hani-Latn-2012",
    "bgnpcgn-ell-Grek-Latn-1962",
    "var-kor-Hang-Latn-mr-1939",
    "alalc-hye-Armn-Latn-2022",
    "un-mar-Deva-Latn-2016",
    "bgnpcgn-mkd-Cyrl-Latn-1981",
)

EACH_SEQ = '''system "T:each-seq:1" {
stage main {
  sub "X" any(["a", "b", "c", "d"])
  sub "Y" any(["d", "e", "f", "g"])
  sub "Z" any(["g", "h", "i", "j"])
}
}'''

EACH_TWICE = '''system "T:each-twice:1" {
stage main {
  sub "X" any(["a", "b"])
}
}'''

TOY = '''system "T:toy:1" {
stage main {
  parallel {
    sub "a" "b"
  }
}
}'''


@pytest.fixture
def loaded_small(tmp_path, monkeypatch):
    monkeypatch.setattr(facade, "_local", threading.local())
    monkeypatch.setattr(facade, "_load_paths", [])
    monkeypatch.setattr(facade, "_DEFAULT_ENGINE", "native")
    maps = tmp_path / "maps"
    maps.mkdir()
    (maps / "t-each-seq.isc").write_text(EACH_SEQ, encoding="utf-8")
    (maps / "t-each-twice.isc").write_text(EACH_TWICE, encoding="utf-8")
    (maps / "toy-aaa-Aaa-Bbb-2001.isc").write_text(TOY, encoding="utf-8")
    facade.add_load_path(maps)
    return tmp_path


def test_reverse_name_swaps_the_script_pair():
    assert interscript.reverse_name("alalc-bul-Cyrl-Latn-1997") == "alalc-bul-Latn-Cyrl-1997"
    assert interscript.reverse_name("alalc-bul-Latn-Cyrl-1997") == "alalc-bul-Cyrl-Latn-1997"
    assert interscript.reverse_name("some-map-reverse") == "some-map"
    assert interscript.reverse_name("short-x") == "short-x-reverse"
    assert interscript.reverse_name("a-b-c") == "a-b-c-reverse"


@pytest.mark.skipif(not native.available(), reason="the native engine is not built")
def test_transliterate_each_enumerates_in_ruby_order(loaded_small):
    all_out = interscript.transliterate_each("t-each-seq", "XYZ", engine="native")
    assert len(all_out) == 64
    assert all_out[:5] == ["adg", "adh", "adi", "adj", "aeg"]
    assert all_out[4 * 4 * 4 - 1] == "dgj"
    assert len(set(all_out)) == 64
    # one choice per rule per pass: a rule matching twice keeps one choice
    assert interscript.transliterate_each("t-each-twice", "X-X", engine="native") == ["a-a", "b-b"]


def test_wasm_engine_enumerates_in_ruby_order(loaded_small):
    pytest.importorskip("wasmtime")
    all_out = interscript.transliterate_each("t-each-seq", "XYZ", engine="wasm")
    assert len(all_out) == 64
    assert all_out[:5] == ["adg", "adh", "adi", "adj", "aeg"]
    assert all_out[4 * 4 * 4 - 1] == "dgj"
    assert len(set(all_out)) == 64
    # one choice per rule per pass: a rule matching twice keeps one choice
    assert interscript.transliterate_each("t-each-twice", "X-X", engine="wasm") == ["a-a", "b-b"]


@pytest.mark.skipif(not native.available(), reason="the native engine is not built")
def test_the_two_engines_enumerate_alike(loaded_small):
    pytest.importorskip("wasmtime")
    for name, text in (("t-each-seq", "XYZ"), ("t-each-twice", "X-X")):
        assert (
            interscript.transliterate_each(name, text, engine="wasm")
            == interscript.transliterate_each(name, text, engine="native")
        )


@pytest.mark.parametrize("engine", ["native", "wasm"])
def test_reversed_name_runs_the_reversed_document(loaded_small, engine):
    if engine == "native" and not native.available():
        pytest.skip("the native engine is not built")
    if engine == "wasm":
        pytest.importorskip("wasmtime")
    # forward toy-aaa-Aaa-Bbb-2001: a -> b; the reversed id (the script
    # pair swapped: authority-lang-Src-Dst-year) runs the reversed
    # document (b -> a).
    assert interscript.transliterate("toy-aaa-Aaa-Bbb-2001", "a", engine=engine) == "b"
    assert interscript.transliterate("toy-aaa-Bbb-Aaa-2001", "b", engine=engine) == "a"
    assert interscript.transliterate("toy-aaa-Bbb-Aaa-2001", "a", engine=engine) == "a"


def _first_golden_rows() -> dict[str, dict[str, str]]:
    rows: dict[str, dict[str, str]] = {}
    for line in GOLDEN.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row["map"] in CORPUS_MAPS and row["map"] not in rows:
            rows[row["map"]] = row
    return rows


@pytest.mark.skipif(
    not (MAPS.is_dir() and GOLDEN.is_file()),
    reason="interscript maps repo / golden corpus not present",
)
@pytest.mark.skipif(not native.available(), reason="the native engine is not built")
def test_each_and_reverse_parity_with_native_on_corpus_maps():
    """The wasm host's new exports against the native engine on corpus
    maps, over each map's first golden row: ``transliterate_each``
    enumerates the same list in the same order (its first result the
    golden output), and reverse mode gives the bytes the native engine
    resolves through the reversed-name lookup."""
    pytest.importorskip("wasmtime")
    from interscript.wasm import WasmEngine

    rows = _first_golden_rows()
    assert set(rows) == set(CORPUS_MAPS)
    with WasmEngine() as wasm, NativeEngine() as native_engine:
        wasm_loader = MapLoader(wasm, [MAPS])
        native_loader = MapLoader(native_engine, [MAPS])
        for name in CORPUS_MAPS:
            row = rows[name]
            wasm_loader.load(name)
            native_loader.load(name)
            each = wasm.transliterate_each(name, row["src"])
            assert each == native_engine.transliterate_each(name, row["src"]), name
            assert each[0] == row["out"], name
            rev = interscript.reverse_name(name)
            assert wasm.transliterate_reverse_stage(name, "main", row["out"]) == (
                wasm.transliterate_reverse(name, row["out"])
            ), name
            assert wasm.transliterate_reverse(name, row["out"]) == (
                native_engine.transliterate(rev, row["out"])
            ), name
