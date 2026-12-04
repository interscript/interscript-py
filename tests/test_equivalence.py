import pytest

pytest.importorskip("wasmtime")

from interscript.equivalence import check
from interscript.wasm import WasmEngine

A = (
    'system "TSTA:xx-Latn:Latn:1" {\n'
    '  stage main { parallel {\n    sub "a" "x"\n  } }\n'
    "}\n"
)
B = (
    'system "TSTB:xx-Latn:Latn:2" {\n'
    '  stage main { parallel {\n    sub "a" "y"\n  } }\n'
    "}\n"
)
B_EQUIV = (
    'system "TSTB2:xx-Latn:Latn:3" {\n'
    '  stage main { parallel {\n    sub "a" "x"\n  } }\n'
    "}\n"
)


def test_equivalent_systems_report_ratio_one():
    r = check(A, B_EQUIV, ["ba", "a", "zzz"])
    assert r["tested"] == 3
    assert r["matched"] == 3
    assert r["ratio"] == 1.0
    assert r["distinguishing"] == []


def test_distinguishing_samples_are_collected():
    r = check(A, B, ["zzz", "ba"])
    assert r["tested"] == 2
    assert r["matched"] == 1
    assert r["ratio"] == 0.5
    assert r["distinguishing"] == [
        {"sample": "ba", "first": "bx", "second": "by"}
    ]


def test_empty_sample_set_is_vacuously_equivalent():
    assert check(A, B, [])["ratio"] == 1.0


@pytest.mark.parametrize("src", [A, B, B_EQUIV])
def test_sources_build(src):
    with WasmEngine() as engine:
        engine.load_map("probe", src)


def test_an_engine_held_by_the_caller_is_kept_open():
    with WasmEngine() as engine:
        assert check(A, B_EQUIV, ["a"], engine=engine)["ratio"] == 1.0
        assert engine.has_map("__equivalence__first")
        assert engine.has_map("__equivalence__second")
