"""``interscript.detect`` — the Levenshtein map ranking (Interscript.detect
parity): every map on the load path runs over the source, ranks by
distance to the destination, failing maps are skipped, ``map_pattern``
filters by ``*`` glob."""
from __future__ import annotations

import threading

import pytest

import interscript
import interscript.interscript as facade


def _map(system: str, src: str, dst: str) -> str:
    return 'system "%s" { stage main { parallel { sub "%s" "%s" } } }' % (system, src, dst)


@pytest.fixture
def loaded_small(tmp_path, monkeypatch):
    monkeypatch.setattr(facade, "_local", threading.local())
    monkeypatch.setattr(facade, "_load_paths", [])
    monkeypatch.setattr(facade, "_DEFAULT_ENGINE", "native")
    maps = tmp_path / "maps"
    maps.mkdir()
    (maps / "toy-a-Aaa-Bbb-2001.isc").write_text(_map("toy-a:1", "a", "x"), encoding="utf-8")
    (maps / "toy-b-Aaa-Bbb-2001.isc").write_text(_map("toy-b:1", "a", "y"), encoding="utf-8")
    (maps / "toy-c-Ccc-Ddd-2001.isc").write_text(_map("toy-c:1", "q", "x"), encoding="utf-8")
    facade.add_load_path(maps)
    return tmp_path


def test_detect_ranks_by_levenshtein(loaded_small):
    # toy-a turns "a" into the destination exactly; toy-b is one edit away;
    # toy-c does not match and leaves the source (also one edit away).
    assert interscript.detect("a", "x") == "toy-a-Aaa-Bbb-2001"
    assert interscript.detect("a", "x", multiple=True) == {
        "toy-a-Aaa-Bbb-2001": 0,
        "toy-b-Aaa-Bbb-2001": 1,
        "toy-c-Ccc-Ddd-2001": 1,
    }
    # ties order by map name after the distance
    assert list(interscript.detect("a", "x", multiple=True)) == [
        "toy-a-Aaa-Bbb-2001",
        "toy-b-Aaa-Bbb-2001",
        "toy-c-Ccc-Ddd-2001",
    ]


def test_detect_map_pattern_filters_candidates(loaded_small):
    assert interscript.detect("a", "x", map_pattern="toy-b*") == "toy-b-Aaa-Bbb-2001"
    assert interscript.detect("a", "x", map_pattern="nope-*") is None


def test_glob_and_levenshtein_helpers():
    assert facade._glob_matches("*", "anything")
    assert facade._glob_matches("ala*", "alalc-bul-Cyrl-Latn-1997")
    assert not facade._glob_matches("ala*", "odni-rus-Cyrl-Latn-2015")
    assert facade._glob_matches("*-Cyrl-Latn-*", "odni-rus-Cyrl-Latn-2015")
    assert facade._glob_matches("exact", "exact")
    assert not facade._glob_matches("exact", "exactly")
    assert facade._glob_matches("a*b*c", "axxbyyc")
    assert facade._levenshtein("kitten", "sitting") == 3
    assert facade._levenshtein("", "abc") == 3
    assert facade._levenshtein("abc", "abc") == 0
