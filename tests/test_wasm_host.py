"""The wasmtime host over ``engine_capi.wasm`` — hermetic (inline maps).

The acceptance test for the embed (interscript-py#59): the vendored
module instantiated in wasmtime the way ``tests/wasm_capi.rs`` does it,
driven through the host's surface — the import object, the memory
contract, the status codes, dependency-first loading, the bundle
tolerance, language and stage selection, the embedded tests — plus the
load-path loader and the facade's engine selection. Needs ``wasmtime``
(``pip install -e .[dev]``); skips without it. The corpus-scale parity
is ``tests_parity/``.
"""
from __future__ import annotations

import json
import os
import warnings
from pathlib import Path

import pytest

pytest.importorskip("wasmtime")

import interscript
import interscript.interscript as facade
from interscript.wasm import (
    EXPORTS,
    ISCRS_ERR_ENGINE,
    ISCRS_ERR_INVALID_ARGUMENT,
    ISCRS_OK,
    ISCRS_PARTIAL,
    LoadedMap,
    MapLoader,
    WasmEngine,
    WasmEngineError,
    WasmInvalidArgumentError,
    map_dependencies,
)
from interscript.wasm.loader import bundle_sources

# The fixtures of tests/wasm_capi.rs, in the ISC a host hands over.
SIMPLE = 'system "T:capi:1" { stage main { parallel { sub "a" "b" } } }'
LIB = """
# A charset library: its aliases merge into the importer's scope.
system "tlib-chars" {
  aliases {
    upper = any("AÉΣ")
    digit = any("0123456789")
  }
}
"""
NEEDS_LIB = """
system "T:libdep:1" {
  dependency "tlib-chars"
  stage main {
    parallel {
      sub { from upper to "U" }
    }
    sequence {
      sub { from digit to "#" }
    }
  }
  tests {
    "aA 7" -> "aU #"
    "a" -> "a"
    "a" -> "WRONG"
  }
}
"""
LANGUAGES = """
system "T:wf1-lang:1" {
  languages kur tur
  stage main {
    parallel {
      sub "k" "kk" when kur
      sub "k" "tt" when tur
      sub "k" "q"
    }
  }
  stage second {
    parallel {
      sub "q" "Q"
    }
  }
}
"""
BROKEN = 'system "T:broken:1" {'
PROVENANCE = Path(interscript.__file__).resolve().parent / "wasm" / "PROVENANCE"


def _recorded(field: str) -> list[str]:
    return [
        line.partition(":")[2].strip()
        for line in PROVENANCE.read_text(encoding="utf-8").splitlines()
        if line.startswith(f"{field}:")
    ]


@pytest.fixture(scope="module")
def engine() -> WasmEngine:
    with WasmEngine() as e:
        yield e


def test_module_instantiates_with_the_import_object(engine):
    """Six imports, every one wasm-bindgen runtime, stubbed by role;
    every C-ABI export present; the version is the crate's — and all of
    it is what PROVENANCE recorded for these bytes."""
    assert len(engine.imports) == 6
    for described in engine.imports:
        module, name = described.split(" ", 1)[0].split("::")
        assert module in ("__wbindgen_placeholder__", "__wbindgen_externref_xform__")
        assert name.startswith(("__wbg_", "__wbindgen_"))
    assert sum("getRandomValues" in i for i in engine.imports) == 1
    assert sorted(d.split(" ", 1)[0] for d in engine.imports) == sorted(_recorded("imports"))
    assert set(EXPORTS) <= set(engine._x)
    assert engine.version == _recorded("crate")[0].split()[-1]
    assert engine.version == "0.4.2"
    assert engine.map_count() == 0
    assert engine.has_map("x") is False
    assert engine.map_names() == []
    assert engine.last_load_report() is None


def test_only_the_random_import_is_reached(engine):
    """The engine path needs one import — the hasher seeding — and no
    JS value (the record tests/wasm_capi.rs keeps)."""
    engine.load_map("simple", SIMPLE)
    reached = {name: n for name, n in engine.import_calls.items() if n}
    assert reached, "the first load seeds the hashers through getRandomValues"
    for name in reached:
        assert "getRandomValues" in name, f"the C-ABI path needed a JS value: {name}"


def test_transliterate_and_status_codes(engine):
    engine.load_map("simple", SIMPLE)  # replaces, last load wins
    assert engine.transliterate("simple", "banana") == "bbnbnb"
    assert engine.transliterate("simple", "") == ""
    assert engine.transliterate("simple", "ç") == "ç"
    assert engine.has_map("simple") is True
    assert "simple" in engine.map_names()
    assert engine.map_info("simple") == {
        "name": "simple",
        "system_code": "T:capi:1",
        "stages": ["main"],
        "rulesets": [],
        "dependencies": [],
        "languages": [],
        "tests": 0,
    }
    # An unknown map: the engine's own message, as a -2.
    with pytest.raises(WasmEngineError) as info:
        engine.transliterate("nope", "a")
    assert info.value.status == ISCRS_ERR_ENGINE
    assert info.value.message == 'couldn\'t locate map "nope"'
    # ... and the message is cleared by the read.
    assert engine.last_error() == ""
    with pytest.raises(WasmEngineError, match='map "nope" is not loaded'):
        engine.map_info("nope")


def test_invalid_argument_is_a_host_bug(engine):
    """-1 is for a null handle or pointer: the host never passes one,
    and the module reports it rather than trapping."""
    rc = engine._call("iscrs_map_count", 0)  # a null engine
    assert rc == 0
    rc = engine._call("iscrs_map_names", engine._handle, 0, 0)  # null out-parameters
    assert rc == ISCRS_ERR_INVALID_ARGUMENT
    assert engine.last_error() == "null out-parameter"
    # The host maps the code to its class (its own methods never produce it).
    with pytest.raises(WasmInvalidArgumentError):
        engine._checked(ISCRS_ERR_INVALID_ARGUMENT, lambda: None)
    # The engine handle is not affected by the misuse above.
    assert engine.transliterate("simple", "ab") == "bb"


def test_a_broken_source_names_the_map_and_the_offset(engine):
    with pytest.raises(WasmEngineError) as info:
        engine.load_map("broken", BROKEN)
    assert info.value.status == ISCRS_ERR_ENGINE
    assert "parse failed in broken" in info.value.message
    assert engine.has_map("broken") is False


def test_dependency_first_loading(engine):
    """A map's dependencies must be loaded first; the error names every
    one that is not, and the loader is what walks the closure."""
    with pytest.raises(WasmEngineError) as info:
        engine.load_map("libdep", NEEDS_LIB)
    # The engine's own text, kind prefix included (an Error::MapLogic).
    assert info.value.message == (
        'map logic error: map "libdep" needs dependencies that are not loaded: tlib-chars — '
        "load them first, or load_bundle() the whole closure"
    )
    info_ = engine.load_map("tlib-chars", LIB)
    assert info_["name"] == "tlib-chars"
    assert engine.has_map("tlib-chars") and not engine.has_map("libdep")
    info_ = engine.load_map("libdep", NEEDS_LIB)
    assert info_["dependencies"] == ["tlib-chars"]
    assert info_["tests"] == 3
    assert engine.transliterate("libdep", "aA 7") == "aU #"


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
    # The second stage has no guard on "k": the selection is inert there.
    assert engine.transliterate_stage("wf1-lang", "second", "k", language="kur") == "k"
    with pytest.raises(WasmEngineError):
        engine.transliterate_stage("wf1-lang", "nope", "k")


def test_run_map_tests(engine):
    report = engine.run_map_tests("libdep")
    assert (report["passed"], report["failed"]) == (2, 1)
    assert len(report["failures"]) == 1


def test_memory_grows_and_the_base_is_never_cached(engine):
    """An output far past the initial memory size is read whole: the
    host re-reads the memory base after a call that may have grown it."""
    engine.load_map("grow", 'system "T:grow:1" { stage main { parallel { sub "a" "aaaaaaaaaa" } } }')
    text = "a" * 200_000
    out = engine.transliterate("grow", text)
    assert out == "a" * 2_000_000
    assert engine.transliterate("grow", "") == ""


def test_bundle_load_is_per_map_tolerant():
    """One map that cannot build fails itself and its importer; the rest
    load — PARTIAL, and the report names both. A fresh engine, so the
    library is NOT already loaded (the rs test's setup)."""
    libdep = NEEDS_LIB.replace("T:libdep:1", "T:b-libdep:1")
    with WasmEngine() as engine:
        report = engine.load_bundle({
            "format": "interscript-isc-bundle",
            "version": 1,
            "maps": {"b-simple": SIMPLE, "b-broken": BROKEN, "b-libdep": libdep},
        })
        assert report["ok"] is False
        assert report["loadedNames"] == ["b-simple"]
        assert [name for name, _ in report["failed"]] == ["b-broken", "b-libdep"]
        assert any("tlib-chars" in message for _, message in report["failed"])
        assert "parse failed in b-broken" in report["failures"][0]
        assert engine.has_map("b-simple") and not engine.has_map("b-broken")
        assert engine.last_load_report()["loaded"][0]["name"] == "b-simple"
        # Dependency-first within the bundle: the library is in it, so the
        # importer builds this time.
        report = engine.load_bundle(WasmEngine.bundle_document({"b-libdep": libdep, "tlib-chars": LIB}))
        assert report["ok"] is True
        assert report["loadedNames"] == ["b-libdep", "tlib-chars"]
        assert engine.transliterate("b-libdep", "aA 7") == "aU #"
        # A document with the right shape and nothing in it is not partial.
        assert engine.load_bundle({"format": "interscript-isc-bundle", "version": 1, "maps": {}})["ok"] is True


def test_a_malformed_bundle_document_is_an_error(engine):
    with pytest.raises(WasmEngineError) as info:
        engine.load_bundle('{"format":"nope","version":1,"maps":{}}')
    assert "expected format" in info.value.message
    with pytest.raises(WasmEngineError):
        engine.load_bundle("not json")


def test_one_engine_shares_nothing_with_another():
    with WasmEngine() as a, WasmEngine() as b:
        a.load_map("simple", SIMPLE)
        assert b.map_count() == 0
        with pytest.raises(WasmEngineError):
            b.transliterate("simple", "a")
        assert a.transliterate("simple", "a") == "b"


def test_closed_engine_refuses_calls():
    e = WasmEngine()
    e.load_map("simple", SIMPLE)
    e.close()
    with pytest.raises(WasmEngineError, match="closed"):
        e.transliterate("simple", "a")


def test_loaded_map_adapter(engine):
    engine.load_map("libdep", NEEDS_LIB)
    loaded = LoadedMap(engine, "libdep")
    assert loaded.transliterate("aA 7") == "aU #"
    assert loaded.stages == ["main"]
    assert loaded.dependencies == ["tlib-chars"]
    assert loaded.run_tests()["passed"] == 2


# ----------------------------------------------------------------------
# The loader
# ----------------------------------------------------------------------

@pytest.fixture
def corpus(tmp_path: Path) -> Path:
    """A corpus in the release layout: <root>/maps + <root>/libs. The
    library ships both twins, as the corpus's libraries do — the wasm
    engine loads the .isc (locate's order), the regex executor harvests
    the .iml's def_alias lines."""
    (tmp_path / "maps").mkdir()
    (tmp_path / "libs").mkdir()
    (tmp_path / "maps" / "m-dep.isc").write_text(NEEDS_LIB, encoding="utf-8")
    (tmp_path / "libs" / "tlib-chars.isc").write_text(LIB, encoding="utf-8")
    (tmp_path / "libs" / "tlib-chars.iml").write_text(
        'aliases {\n  def_alias upper, any("AÉΣ")\n  def_alias digit, any("0123456789")\n}\n',
        encoding="utf-8",
    )
    (tmp_path / "maps" / "m-legacy.imp").write_text('stage { parallel { sub "a" "b" } }', encoding="utf-8")
    (tmp_path / "maps" / "m-cycle.isc").write_text('system "T:cyc:1" { dependency "m-cycle" stage main { parallel { sub "a" "b" } } }', encoding="utf-8")
    return tmp_path


def test_map_dependencies_scan():
    src = (
        'system "x" {\n  dependency "a"\n  # dependency "commented"\n'
        '  dependency "b" as alias\n  dependency "a"\n}\n'
    )
    assert map_dependencies(src) == ["a", "b"]
    assert map_dependencies(b'dependency "bytes"') == ["bytes"]
    # A declaration on the same line as the system head.
    assert map_dependencies('system "T:c:1" { dependency "same-line" stage main {} }') == ["same-line"]


def test_loader_hands_invalid_bytes_to_the_engine(corpus):
    # The engine replaces invalid bytes with U+FFFD by contract; the loader's
    # dependency scan and bundle read must not raise before the engine rules.
    plain = NEEDS_LIB.encode("utf-8")
    stray = plain.replace(b"{\n", b'{\n  # a stray byte: \xff\xfe\n', 1)
    assert stray != plain
    assert map_dependencies(stray) == ["tlib-chars"]
    (corpus / "maps" / "m-stray.isc").write_bytes(stray)
    assert "\ufffd\ufffd" in bundle_sources([corpus / "maps"])["m-stray"]
    with WasmEngine() as engine:
        loader = MapLoader(engine, [corpus / "maps"])
        try:
            loaded = loader.load("m-stray")
        except WasmEngineError as exc:
            assert "m-stray" in str(exc)  # a PARSE is the engine's verdict, not a decode error
        else:
            assert loaded.transliterate("aA 7") == "aU #"


def test_loader_walks_the_closure_and_the_libs_sibling(corpus):
    with WasmEngine() as engine:
        loader = MapLoader(engine, [corpus / "maps"])
        # maps/ brings its sibling libs/ along.
        assert loader.dirs == [corpus / "maps", corpus / "libs"]
        # .isc is preferred over the .iml twin (locate's order).
        assert loader.source_path("tlib-chars") == corpus / "libs" / "tlib-chars.isc"
        assert loader.closure("m-dep") == ["tlib-chars", "m-dep"]
        loaded = loader.load("m-dep")
        assert isinstance(loaded, LoadedMap)
        assert loaded.transliterate("aA 7") == "aU #"
        assert loader.loaded() == ["m-dep", "tlib-chars"]
        assert "m-dep" in loader
        # Cached per name; the dependency was adopted, not reloaded.
        assert loader.load("m-dep") is loaded
        assert loader.load("tlib-chars").name == "tlib-chars"


def test_loader_errors(corpus):
    with WasmEngine() as engine:
        loader = MapLoader(engine, [corpus / "maps"])
        with pytest.raises(FileNotFoundError, match="'nope' not found in load paths"):
            loader.load("nope")
        with pytest.raises(WasmEngineError, match=r'legacy \.imp map "m-legacy"'):
            loader.load("m-legacy")
        with pytest.raises(WasmEngineError, match="dependency cycle: m-cycle -> m-cycle"):
            loader.load("m-cycle")
        # A dependency that resolves to nothing names both ends.
        (corpus / "maps" / "m-missing.isc").write_text('system "T:m:1" { dependency "ghost" stage main { parallel { sub "a" "b" } } }', encoding="utf-8")
        with pytest.raises(FileNotFoundError, match='map "m-missing" needs dependency "ghost"'):
            loader.load("m-missing")
        # Failures are cached too (not re-parsed per call), until evicted.
        assert loader.failed() == ["m-cycle", "m-legacy", "m-missing", "nope"]
        loader.evict("m-cycle")
        assert loader.failed() == ["m-legacy", "m-missing", "nope"]


def test_loader_evict_reloads_the_file(corpus):
    with WasmEngine() as engine:
        loader = MapLoader(engine, [corpus / "maps", corpus / "libs"])
        assert loader.load("m-dep").transliterate("aA 7") == "aU #"
        loader.evict("m-dep")
        (corpus / "maps" / "m-dep.isc").write_text(SIMPLE.replace("T:capi:1", "T:libdep:1"), encoding="utf-8")
        assert loader.load("m-dep").transliterate("aA 7") == "bA 7"


def test_loader_load_all(corpus):
    with WasmEngine() as engine:
        report = MapLoader(engine, [corpus / "maps"]).load_all()
        assert report["ok"] is False  # m-cycle cannot build
        assert "m-dep" in report["loadedNames"] and "tlib-chars" in report["loadedNames"]
        assert [name for name, _ in report["failed"]] == ["m-cycle"]


# ----------------------------------------------------------------------
# The facade
# ----------------------------------------------------------------------

def test_facade_selects_the_engine(corpus, monkeypatch):
    # The facade's module state is replaced, not mutated, so the rest of
    # the suite keeps its load path (the env-configured corpus).
    monkeypatch.setattr(facade, "_wasm_local", __import__("threading").local())
    monkeypatch.setattr(facade, "_load_paths", [])
    monkeypatch.setattr(facade, "_cache", {})
    monkeypatch.setattr(facade, "_re_deprecation_warned", False)
    facade.add_load_path(corpus / "maps")
    # The default is the wasm engine.
    assert facade.default_engine() == "wasm"
    wasm = facade.load_map("m-dep")
    assert isinstance(wasm, LoadedMap)
    assert wasm.transliterate("aA 7") == "aU #"
    assert facade.transliterate("m-dep", "aA 7") == "aU #"
    # Explicit selection of either engine gives the same bytes.
    assert facade.load_map("m-dep", engine="wasm") is wasm
    with pytest.warns(DeprecationWarning, match="regex executor"):
        legacy = facade.load_map("m-dep", engine="re")
    assert not isinstance(legacy, LoadedMap)
    assert legacy.transliterate("aA 7") == "aU #"
    assert facade.load_map("m-dep", on_unsupported="skip", engine="re").transliterate("aA 7") == "aU #"
    # Announced once per process.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        facade.transliterate("m-dep", "aA 7", engine="re")
    with pytest.raises(ValueError, match="unknown engine"):
        facade.load_map("m-dep", engine="native")
    # unload_map evicts both caches; the wasm engine re-reads the file.
    facade.unload_map("m-dep")
    assert "m-dep" not in facade._wasm_loader()._cache
    assert facade.load_map("m-dep").transliterate("aA 7") == "aU #"
    # The facade's exports are untouched.
    assert set(interscript.__all__) == {
        "add_load_path", "map_exist", "map_list", "load_map", "transliterate",
        "Engine", "ExecutionError", "parse_file",
    }
    assert json.loads(json.dumps(wasm.info))["name"] == "m-dep"


def test_facade_default_engine_follows_the_env_var():
    """``INTERSCRIPT_ENGINE`` overrides the default process-wide; an
    unknown value fails at import, loudly."""
    import subprocess
    import sys

    env = {**os.environ, "INTERSCRIPT_MAPS_PATH": ""}
    out = subprocess.run(
        [sys.executable, "-c", "import interscript.interscript as f; print(f.default_engine())"],
        env={**env, "INTERSCRIPT_ENGINE": "re"},
        capture_output=True,
        text=True,
    )
    assert out.stdout.strip() == "re", out.stderr
    out = subprocess.run(
        [sys.executable, "-c", "import interscript"],
        env={**env, "INTERSCRIPT_ENGINE": "native"},
        capture_output=True,
        text=True,
    )
    assert out.returncode != 0 and "INTERSCRIPT_ENGINE='native'" in out.stderr
