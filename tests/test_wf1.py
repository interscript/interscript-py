"""ISC-WF-1 conformance of the embedded engine — interscript-py#47, #59.

The constructs the in-package regex parser once had to learn —
`languages`/`when` guards (W3), `ruleset`/`use`/`override` (W1/W2),
dependency ruleset splices, the `rababa` funcall — are parsed and run by
the interscript-rs engine now (embedded, `interscript.wasm`). This suite
pins that the EMBEDDED engine, through this host and the facade, applies
them: inline sources on a `WasmEngine` for the semantics and the named
load errors, the corpus through the facade for the maps that needed them,
and the whole rs golden capture through the facade.

The regex executor's own parser suite (test_isc.py, test_engine.py) went
with the executor, after a zero-delta parity record on the whole capture
(`tests_parity/`, `src/interscript/wasm/PROVENANCE`).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

pytest.importorskip("wasmtime")

import interscript
from interscript.errors import EngineError
from interscript.wasm import WasmEngine, WasmEngineError

MAPS = Path(
    os.environ.get("INTERSCRIPT_MAPS_PATH", Path(__file__).parent.parent.parent / "maps" / "maps")
)
LIBS = MAPS.parent / "libs"
GOLDEN = Path(__file__).parent / "golden" / "isc-wf0.jsonl"

corpus = pytest.mark.skipif(not MAPS.is_dir(), reason="interscript maps repo not present")


@pytest.fixture(scope="module")
def engine() -> WasmEngine:
    with WasmEngine() as e:
        yield e


def _load(engine: WasmEngine, name: str, source: str) -> None:
    engine.load_map(name, source)


# ---------------------------------------------------------------------------
# Class A — `languages` declarations + `when` guards (W3)
# ---------------------------------------------------------------------------


def test_when_guard_selection_semantics(engine):
    """§5.1/§5.2: guards are inert without a selection; a declared
    selection activates the guarded rule and it REPLACES the unguarded
    rule sharing its from; an undeclared selection is inert."""
    _load(engine, "guard", 'system "x" {\nlanguages kur\nstage main { parallel { sub "a" "1" sub "a" "2" when kur } }\n}\n')
    assert engine.transliterate("guard", "aaa") == "111"
    assert engine.transliterate("guard", "aaa", language="kur") == "222"
    # undeclared selection: inert, like none
    assert engine.transliterate("guard", "aaa", language="zzz") == "111"
    assert engine.map_info("guard")["languages"] == ["kur"]


def test_a_language_keyword_without_identifiers_is_a_parse_error(engine):
    with pytest.raises(WasmEngineError, match=r"parse failed in langs\b"):
        _load(engine, "langs", 'system "x" {\nlanguages\nstage main { parallel { sub "a" "b" } } }\n')


@corpus
def test_iso_15919_maps_declare_their_languages():
    """The 17 iso-*-15919-2026 maps declare the three optional readings."""
    expected = {
        "iso-ben-Beng-Latn-15919-2026",
        "iso-san-Deva-Latn-15919-2026",
        "iso-tam-Taml-Latn-15919-2026",
        "iso-doi-Takr-Latn-15919-2026",
        "iso-guj-Gujr-Latn-15919-2026",
        "iso-kan-Kana-Latn-15919-2026",
        "iso-kas-Shrd-Latn-15919-2026",
        "iso-mal-Mlym-Latn-15919-2026",
        "iso-mar-Modi-Latn-15919-2026",
        "iso-new-Newa-Latn-15919-2026",
        "iso-ori-Orya-Latn-15919-2026",
        "iso-pan-Guru-Latn-15919-2026",
        "iso-pra-Brah-Latn-15919-2026",
        "iso-sin-Sinh-Latn-15919-2026",
        "iso-tel-Telu-Latn-15919-2026",
        "iso-inc-Kthi-Latn-15919-2026",
        "iso-san-Gran-Latn-15919-2026",
    }
    interscript.add_load_path(str(MAPS))
    for name in sorted(expected):
        assert interscript.load_map(name).languages == ["opt98", "opt99", "opt10"], name


@corpus
def test_iso_15919_default_and_selected_transliteration():
    """iso-ben: the unguarded row applies by default, the `when opt98`
    row only under the declared selection (the map's own tests pin the
    default; the opt98 reading comes from clause 9.8 of the spec)."""
    interscript.add_load_path(str(LIBS))
    assert interscript.transliterate("iso-ben-Beng-Latn-15919-2026", "অ") == "a"
    assert (
        interscript.transliterate("iso-ben-Beng-Latn-15919-2026", "অ", language="opt98")
        == "A"
    )


# ---------------------------------------------------------------------------
# Class B — `ruleset`/`use`/`override` expansion (W1/W2)
# ---------------------------------------------------------------------------


def test_ruleset_use_override_same_map(engine):
    """W2 child-wins on exact from-equality; unmatched overrides are
    added; the override rows join a trailing parallel block (§4.2.5) —
    one longest-match pass over base + overrides."""
    _load(
        engine,
        "override",
        'system "x" {\nruleset digraphs {\n  parallel { sub "ab" "1" sub "cd" "2" }\n}\n'
        'stage main { use digraphs override { sub "ab" "X" sub "ef" "Y" } }\n}\n',
    )
    # "ab" -> "X" (override wins), "cd" -> "2" (kept), "ef" -> "Y" (added)
    assert engine.transliterate("override", "abcd") == "X2"
    assert engine.transliterate("override", "efab") == "YX"
    assert engine.map_info("override")["rulesets"] == ["digraphs"]


def test_use_without_override_splices_ruleset(engine):
    _load(
        engine,
        "splice",
        'system "x" {\nruleset rows {\n  sub "a" "1"\n  parallel { sub "bb" "2" }\n}\nstage main { use rows }\n}\n',
    )
    assert engine.transliterate("splice", "abb") == "12"


def test_use_in_parallel_row_flattens_into_the_pass(engine):
    """§3.2: a `use` row inside a parallel block flattens the referenced
    content into that single pass."""
    _load(
        engine,
        "flat",
        'system "x" {\nruleset extra {\n  sub "c" "C"\n}\nstage main { parallel { sub "ab" "1" use extra } }\n}\n',
    )
    assert engine.transliterate("flat", "abc") == "1C"


def test_override_over_a_sequence_ruleset(engine):
    """§4.2 rule 1: multiple R rules sharing the overridden from ALL drop;
    the override row runs in their place."""
    _load(
        engine,
        "dup",
        'system "x" {\nruleset dup {\n  sequence {\n    sub "s" "1"\n    sub "s" "2"\n  }\n}\n'
        'stage dup { use dup override { sub "s" "S" } }\n}\n',
    )
    assert engine.transliterate_stage("dup", "dup", "s") == "S"


def test_use_cycle_and_unknown_ruleset_are_named_load_errors(engine):
    cycle = 'system "x" {\nruleset a { use b }\nruleset b { use a }\nstage main { use a }\n}\n'
    with pytest.raises(WasmEngineError, match="use cycle: a -> b -> a"):
        _load(engine, "cycle", cycle)
    unknown = 'system "x" { stage main { use nosuch } }\n'
    with pytest.raises(WasmEngineError, match='ruleset "nosuch" not found'):
        _load(engine, "unknown", unknown)


def test_duplicate_ruleset_declaration_is_a_named_load_error(engine):
    """WO18 G7: `ruleset a` declared twice is a named load error —
    keep-first (ruby/ts) and last-wins/merge silently hide map bugs.
    ruby, ts and rs reject; the embedded engine's word is the one that
    runs now (spec §6 item 4's load-error surface, extended to duplicate
    definition)."""
    block_use = (
        'system "x" {\n'
        "ruleset a {\n"
        '  sequence { sub "x" "1" }\n'
        "}\n"
        "ruleset a {\n"
        '  sequence { sub "z" "3" }\n'
        "}\n"
        "stage main {\n"
        "  sequence { use a }\n"
        "}\n"
        "}\n"
    )
    stage_use = (
        'system "x" {\n'
        "ruleset a {\n"
        '  parallel { sub "x" "1" }\n'
        "}\n"
        "ruleset a {\n"
        '  parallel { sub "z" "3" }\n'
        "}\n"
        "stage main { use a }\n"
        "}\n"
    )
    for i, src in enumerate((block_use, stage_use)):
        with pytest.raises(WasmEngineError, match='ruleset "a" declared more than once'):
            _load(engine, f"dup-ruleset-{i}", src)


@corpus
def test_thai_maps_load_and_splice_the_dependency_ruleset():
    """alalc-tha-2011 and bgnpcgn-tha-2002 splice a dependency's ruleset
    (the hebr/thai library pattern); their outputs are the golden's."""
    interscript.add_load_path(str(MAPS))
    assert interscript.transliterate("alalc-tha-Thai-Latn-2011", "กำ") == "kam"
    assert interscript.transliterate("alalc-tha-Thai-Latn-2011", "ไทย") == "thai"
    assert interscript.transliterate("alalc-tha-Thai-Latn-2011", "นคร") == "nkhǭn"
    assert interscript.transliterate("bgnpcgn-tha-Thai-Latn-2002", "ภาษาไทย") == "phasathai"
    assert interscript.transliterate("bgnpcgn-tha-Thai-Latn-2002", "ใหม่") == "mai"
    assert interscript.transliterate("bgnpcgn-tha-Thai-Latn-2002", "เขา") == "khao"


@corpus
def test_maps_with_use_lines_pass_their_own_tests():
    """8 maps whose `use` lines once failed to load: each loads through
    the facade and passes every one of its embedded tests."""
    interscript.add_load_path(str(LIBS))
    for name in (
        "alalc-jba-Hebr-Latn-2011",
        "alalc-jav-Arab-Latn-2012",
        "alalc-jav-Java-Latn-2012",
        "alalc-lad-Hebr-Latn-2025",
        "alalc-zsm-Arab-Latn-2011",
        "iso-ara-Arab-Latn-233-2026",
        "iso-ara-Arab-Latn-233-2026-modified",
        "odni-ara-Arab-Latn-2015",
    ):
        report = interscript.load_map(name).run_tests()
        assert report["failed"] == 0, (name, report["failures"][:3])
        assert report["passed"] > 0, name


# ---------------------------------------------------------------------------
# Class C — a funcall no runtime can run
# ---------------------------------------------------------------------------


@corpus
def test_rababa_funcall_is_unsupported_with_this_engines_build():
    """var-ara-Arab-Arab-rababa calls the rababa funcall. The native engine
    (0.4.5) loads the map — the funcall is recognised — and raises the
    named Unsupported at run (this build carries no ml feature); the
    vendored wasm engine (crate 0.4.2) refuses it at load."""
    interscript.add_load_path(str(MAPS))
    with pytest.raises(EngineError, match="rababa"):
        loaded = interscript.load_map("var-ara-Arab-Arab-rababa")
        loaded.transliterate("قطر")


# ---------------------------------------------------------------------------
# Whole corpus: every map loads, and the golden replay
# ---------------------------------------------------------------------------


@corpus
def test_full_corpus_loads():
    """Every corpus map loads through the facade (459 files at the time
    of writing; the rababa funcall is recognised since engine 0.4.5 and
    fails only when run — pinned above)."""
    files = sorted(MAPS.glob("*.isc"))
    # The corpus only grows: a floor guards a shrunken checkout without
    # pinning every new map.
    assert len(files) >= 457
    failed = []
    for path in files:
        try:
            interscript.load_map(path.stem)
        except EngineError as e:
            failed.append(f"{path.stem}: {e.message}")
    # Only the rababa funcall map may fail to load: the native engine
    # (0.4.5) recognises the funcall at load and fails at run (pinned
    # above); the vendored wasm engine (crate 0.4.2) refuses it at load.
    assert len(failed) <= 1, failed
    assert all(f.startswith("var-ara-Arab-Arab-rababa:") for f in failed), failed


corpus_and_golden = pytest.mark.skipif(
    not (MAPS.is_dir() and GOLDEN.is_file()),
    reason="interscript maps repo / golden corpus not present",
)


@corpus_and_golden
def test_golden_corpus_replay():
    """tests/golden/isc-wf0.jsonl (the rs golden corpus, 16,322 rows over
    453 maps) replays byte-identically through the facade, with no
    exclusions — the embedded engine is the engine that captured it.
    (The regex executor converged on the same 16,322/16,322 before it
    was removed.)"""
    interscript.add_load_path(str(LIBS))
    rows = [
        json.loads(line)
        for line in GOLDEN.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    engines: dict[str, object] = {}
    mismatches = []
    for row in rows:
        engine = engines.get(row["map"])
        if engine is None:
            engines[row["map"]] = engine = interscript.load_map(row["map"])
        got = engine.transliterate(row["src"])
        if got != row["out"]:
            mismatches.append((row["map"], row["src"], row["out"], got))
    assert not mismatches, mismatches[:10]
