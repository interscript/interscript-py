"""The native engine — ``interscript._native`` linked into the package,
hosted by ``interscript.native``.

Hermetic (inline maps): the engine contract through the host's surface,
its typed exceptions, the thread contract, the shared loader over it and
its agreement with the wasm host. Skipped where the extension is not
built (a source checkout that has not run ``maturin develop``); the wasm
host's own suite is ``tests/test_wasm_host.py`` and the corpus-scale
parity against the rs golden capture is ``tests_parity/``.
"""
from __future__ import annotations

import json
import re
import threading
from pathlib import Path

import pytest

from interscript import native
from interscript.errors import EngineError
from tests.isc_fixtures import BROKEN, LANGUAGES, LIB, NEEDS_LIB, SIMPLE
from interscript.loader import LoadedMap, MapLoader
from interscript.native import NativeEngine, NativeEngineError
from interscript.wasm import WasmEngine

pytest.importorskip(
    "interscript._native",
    reason="the native engine is not built (maturin develop)",
)

FUNCALL = 'system "T:x:1" { stage main { rababa config: "200" } }'


@pytest.fixture
def engine() -> NativeEngine:
    return NativeEngine()


def test_a_fresh_engine_names_the_engine_crate(engine):
    assert native.available() is True
    assert re.fullmatch(r"\d+\.\d+\.\d+", engine.version)
    assert repr(engine) == f"NativeEngine(version={engine.version!r}, maps=0)"
    assert engine.map_count() == 0
    assert engine.has_map("x") is False
    assert engine.map_names() == []


def test_load_and_transliterate(engine):
    info = engine.load_map("simple", SIMPLE)
    assert info == {
        "name": "simple",
        "system_code": "T:capi:1",
        "stages": ["main"],
        "rulesets": [],
        "dependencies": [],
        "languages": [],
        "tests": 0,
    }
    assert engine.map_info("simple") == info
    assert engine.transliterate("simple", "banana") == "bbnbnb"
    assert engine.transliterate("simple", "") == ""
    assert engine.transliterate("simple", "ç") == "ç"
    assert engine.has_map("simple") is True
    assert engine.map_names() == ["simple"]
    # Loading an existing name replaces it: last load wins.
    engine.load_map("simple", 'system "T:capi:2" { stage main { parallel { sub "a" "c" } } }')
    assert engine.map_count() == 1
    assert engine.transliterate("simple", "banana") == "bcncnc"


def test_sources_as_str_or_bytes(engine):
    assert engine.load_map("simple", SIMPLE.encode("utf-8"))["name"] == "simple"
    assert engine.transliterate("simple", "banana") == "bbnbnb"
    # A stray byte is the engine's verdict, never a decode error in the host.
    plain = NEEDS_LIB.encode("utf-8")
    stray = plain.replace(b"{\n", b'{\n  # a stray byte: \xff\xfe\n', 1)
    assert stray != plain
    try:
        engine.load_map("m-stray", stray)
    except NativeEngineError as exc:
        assert "m-stray" in exc.message
    with pytest.raises(TypeError, match="str or bytes"):
        engine.load_map("simple", 42)


def test_errors_are_typed_with_the_engine_text(engine):
    """The binding's exception classes arrive as one package exception,
    the engine's own text verbatim and its kind kept."""
    with pytest.raises(NativeEngineError) as info:
        engine.load_map("libdep", NEEDS_LIB)
    assert info.value.kind == "map_logic"
    assert info.value.message == (
        'map logic error: map "libdep" needs dependencies that are not loaded: tlib-chars — '
        "load them first, or load_bundle() the whole closure"
    )
    assert engine.has_map("libdep") is False
    with pytest.raises(NativeEngineError) as info:
        engine.transliterate("nope", "a")
    assert (info.value.kind, info.value.message) == ("map_not_found", 'couldn\'t locate map "nope"')
    with pytest.raises(NativeEngineError) as info:
        engine.map_info("nope")
    assert info.value.kind == "map_not_found"
    assert info.value.message == 'map "nope" is not loaded'
    with pytest.raises(NativeEngineError) as info:
        engine.load_map("broken", BROKEN)
    assert info.value.kind == "parse"
    assert "parse failed in broken at offset" in info.value.message
    # The rababa funcall is recognised at load (engine 0.4.5); running it
    # needs the ml feature this build does not carry.
    engine.load_map("rababa", FUNCALL)
    with pytest.raises(NativeEngineError) as info:
        engine.transliterate("rababa", "x")
    assert info.value.kind == "unsupported"
    assert 'funcall "rababa"' in info.value.message
    # Every one of them is catchable through the engines' shared base.
    with pytest.raises(EngineError):
        engine.transliterate("nope", "a")


def test_language_and_stage_selection(engine):
    engine.load_map("wf1-lang", LANGUAGES)
    # No selection, or an undeclared one: every guard inert, the plain rule wins.
    assert engine.transliterate("wf1-lang", "k") == "q"
    assert engine.transliterate("wf1-lang", "k", language="xxx") == "q"
    assert engine.transliterate("wf1-lang", "k", language="kur") == "kk"
    assert engine.transliterate("wf1-lang", "k", language="tur") == "tt"
    assert engine.map_info("wf1-lang")["languages"] == ["kur", "tur"]
    assert engine.transliterate_stage("wf1-lang", "main", "k") == "q"
    assert engine.transliterate_stage("wf1-lang", "second", "q") == "Q"
    assert engine.transliterate_stage("wf1-lang", "second", "k", language="kur") == "k"
    with pytest.raises(NativeEngineError) as info:
        engine.transliterate_stage("wf1-lang", "nope", "k")
    assert info.value.kind == "map_logic"
    assert 'stage "nope" not found' in info.value.message


def test_run_map_tests(engine):
    engine.load_map("tlib-chars", LIB)
    engine.load_map("libdep", NEEDS_LIB)
    assert engine.map_info("libdep")["dependencies"] == ["tlib-chars"]
    assert engine.map_info("libdep")["tests"] == 3
    report = engine.run_map_tests("libdep")
    assert (report["passed"], report["failed"]) == (2, 1)
    assert len(report["failures"]) == 1


def test_bundle_load_is_per_map_tolerant():
    """One map that cannot build fails itself and its importer; the rest
    load — and the report names both. Documents arrive as a dict, a
    JSON string or JSON bytes."""
    with NativeEngine() as engine:
        libdep = NEEDS_LIB.replace("T:libdep:1", "T:b-libdep:1")
        document = {"format": "interscript-isc-bundle", "version": 1,
                    "maps": {"b-simple": SIMPLE, "b-broken": BROKEN, "b-libdep": libdep}}
        report = engine.load_bundle(document)
        assert report["ok"] is False
        assert report["loadedNames"] == ["b-simple"]
        assert [name for name, _ in report["failed"]] == ["b-broken", "b-libdep"]
        assert any("tlib-chars" in message for _, message in report["failed"])
        assert "parse failed in b-broken" in report["failures"][0]
        assert engine.has_map("b-simple") and not engine.has_map("b-broken")
        # A bare {name: source} map is wrapped; the same closure also
        # arrives as JSON text and as JSON bytes.
        bare = {"b-libdep": libdep, "tlib-chars": LIB}
        for bundle in (
            bare,
            json.dumps({"format": "interscript-isc-bundle", "version": 1, "maps": bare}),
            json.dumps({"format": "interscript-isc-bundle", "version": 1, "maps": bare}).encode("utf-8"),
        ):
            report = engine.load_bundle(bundle)
            assert report["ok"] is True
            assert report["loadedNames"] == ["b-libdep", "tlib-chars"]
            assert engine.transliterate("b-libdep", "aA 7") == "aU #"
        # A document with the right shape and nothing in it is not partial.
        assert engine.load_bundle({"format": "interscript-isc-bundle", "version": 1, "maps": {}})["ok"] is True


def test_a_malformed_bundle_document_is_an_error(engine):
    with pytest.raises(NativeEngineError) as info:
        engine.load_bundle('{"format":"nope","version":1,"maps":{}}')
    assert "expected format" in info.value.message
    with pytest.raises(NativeEngineError):
        engine.load_bundle("not json")


def test_engines_share_nothing():
    a, b = NativeEngine(), NativeEngine()
    a.load_map("simple", SIMPLE)
    assert b.map_count() == 0
    with pytest.raises(NativeEngineError):
        b.transliterate("simple", "a")
    assert a.transliterate("simple", "a") == "b"


def test_an_engine_belongs_to_its_thread(engine):
    engine.load_map("simple", SIMPLE)
    errors: list[BaseException] = []

    def use() -> None:
        try:
            engine.transliterate("simple", "a")
        except BaseException as e:  # noqa: BLE001 - the refusal IS the value here
            errors.append(e)

    thread = threading.Thread(target=use)
    thread.start()
    thread.join()
    assert len(errors) == 1
    assert isinstance(errors[0], RuntimeError)
    assert "thread that created it" in str(errors[0])
    # The owning thread is unaffected.
    assert engine.transliterate("simple", "a") == "b"


# ----------------------------------------------------------------------
# The shared loader over the native engine
# ----------------------------------------------------------------------

def test_the_loader_walks_the_closure_over_the_native_engine(corpus: Path):
    with NativeEngine() as engine:
        loader = MapLoader(engine, [corpus / "maps"])
        assert loader.dirs == [corpus / "maps", corpus / "libs"]
        assert loader.closure("m-dep") == ["tlib-chars", "m-dep"]
        loaded = loader.load("m-dep")
        assert isinstance(loaded, LoadedMap)
        assert loaded.engine is engine
        assert loaded.transliterate("aA 7") == "aU #"
        assert loaded.transliterate_stage("main", "aA 7") == "aU #"
        assert loaded.run_tests()["passed"] == 2
        assert loaded.stages == ["main"] and loaded.dependencies == ["tlib-chars"]
        # Cached per name; the dependency was adopted, not reloaded.
        assert loader.load("m-dep") is loaded
        assert loader.loaded() == ["m-dep", "tlib-chars"]
        with pytest.raises(EngineError, match=r'legacy \.imp map "m-legacy"'):
            loader.load("m-legacy")
        with pytest.raises(EngineError, match="dependency cycle: m-cycle -> m-cycle"):
            loader.load("m-cycle")
        report = loader.load_all()
        assert {"m-dep", "tlib-chars"} <= set(report["loadedNames"])
        assert [name for name, _ in report["failed"]] == ["m-cycle"]


def test_both_hosts_give_the_same_bytes(corpus: Path):
    """The wasm host and the native host over the same sources: the same
    map info, the same outputs, the same embedded-test report."""
    with WasmEngine() as wasm, NativeEngine() as engine:
        a = MapLoader(wasm, [corpus / "maps"]).load("m-dep")
        b = MapLoader(engine, [corpus / "maps"]).load("m-dep")
        assert b.info == a.info
        assert b.run_tests() == a.run_tests()
        for text in ("aA 7", "aÉΣ 0123", "", "Éσ", "uu7"):
            assert b.transliterate(text) == a.transliterate(text)
        assert engine.transliterate_each("m-dep", "aA 7") == wasm.transliterate_each("m-dep", "aA 7")
