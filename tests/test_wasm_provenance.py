"""The vendored wasm module's PROVENANCE record — no wasm runtime needed.

``src/interscript/wasm/engine_capi.wasm`` is built from ONE interscript-rs
commit by ONE build path; ``PROVENANCE`` beside it records the commit,
the toolchain and the sha256. This pins the bytes in the package to that
record: a rebuilt module must update the record, and a record must
describe the bytes (interscript-py#59; the ts repo's
``scripts/verify-engine-wasm.mjs`` is the same check for its payload).
"""
import hashlib
import re
from pathlib import Path

import pytest

WASM_DIR = Path(__file__).resolve().parent.parent / "src" / "interscript" / "wasm"
MODULE = WASM_DIR / "engine_capi.wasm"
PROVENANCE = WASM_DIR / "PROVENANCE"


def _record() -> dict[str, str]:
    fields: dict[str, str] = {}
    for line in PROVENANCE.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        key, _, value = line.partition(":")
        fields[key.strip()] = value.strip()
    return fields


@pytest.fixture(scope="module")
def record() -> dict[str, str]:
    return _record()


def test_the_module_is_vendored():
    assert MODULE.is_file(), "engine_capi.wasm is missing from the package"


def test_sha256_matches_the_record(record):
    assert hashlib.sha256(MODULE.read_bytes()).hexdigest() == record["sha256"]


def test_size_matches_the_record(record):
    assert str(MODULE.stat().st_size) == record["size"]


def test_the_record_names_the_commit_and_the_toolchain(record):
    assert re.fullmatch(r"[0-9a-f]{40}", record["commit"]), "a full commit id"
    assert record["repo"].startswith("https://github.com/interscript/interscript-rs")
    for key in ("crate", "build", "rustc", "wasm-opt", "built", "artifact"):
        assert record.get(key), f"PROVENANCE lacks {key!r}"


def test_the_record_lists_the_import_object(record):
    lines = PROVENANCE.read_text(encoding="utf-8").splitlines()
    imports = [line.partition(":")[2].strip() for line in lines if line.startswith("imports:")]
    assert len(imports) == 6, "the six wasm-bindgen runtime imports"
    assert sum("getRandomValues" in i for i in imports) == 1
    assert all(i.startswith(("__wbindgen_externref_xform__::", "__wbindgen_placeholder__::")) for i in imports)
    assert record["exports"].startswith("17")
