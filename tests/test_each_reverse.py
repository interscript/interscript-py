"""`transliterate_each` (the to-side any(...) enumeration, Ruby order) and
the reversed-name lookup (`DSL.parse` parity: an id naming no map file is
tried as the reverse of a map on the load path, and the engine runs the
reversed document)."""
from __future__ import annotations

import threading

import pytest

import interscript
import interscript.interscript as facade
from interscript import native
from interscript.errors import EngineError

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


def test_wasm_engine_refuses_transliterate_each(loaded_small):
    pytest.importorskip("wasmtime")
    with pytest.raises(EngineError, match="wasm engine"):
        interscript.transliterate_each("t-each-twice", "X", engine="wasm")


@pytest.mark.skipif(not native.available(), reason="the native engine is not built")
def test_reversed_name_runs_the_reversed_document(loaded_small):
    # forward toy-aaa-Aaa-Bbb-2001: a -> b; the reversed id (the script
    # pair swapped: authority-lang-Src-Dst-year) runs the reversed
    # document (b -> a).
    assert interscript.transliterate("toy-aaa-Aaa-Bbb-2001", "a", engine="native") == "b"
    assert interscript.transliterate("toy-aaa-Bbb-Aaa-2001", "b", engine="native") == "a"
    assert interscript.transliterate("toy-aaa-Bbb-Aaa-2001", "a", engine="native") == "a"
