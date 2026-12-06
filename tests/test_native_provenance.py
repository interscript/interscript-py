"""The native engine's manifest and PROVENANCE record — no engine needed.

``ext/interscript_native`` is the package's native engine: a PyO3 binding
over the ``interscript`` crate from crates.io, declared in the repository's
``Cargo.toml`` and locked in its ``Cargo.lock``. ``PROVENANCE.md`` beside
the binding's sources records the engine's crate version and the commit it
was published from. This pins the manifest to that record, and the lock to
the manifest, so none of the three can drift apart unnoticed.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "Cargo.toml"
PROVENANCE = ROOT / "ext" / "interscript_native" / "PROVENANCE.md"
LOCK = ROOT / "Cargo.lock"
PYPROJECT = ROOT / "pyproject.toml"

pytestmark = pytest.mark.skipif(not MANIFEST.is_file(), reason="not a repository checkout")


def _pyproject(field: str) -> str:
    """A scalar of pyproject.toml, read without a TOML parser (tomllib is
    3.11+, the package's floor is 3.10)."""
    return re.search(rf'^{field} = "([^"]+)"$', PYPROJECT.read_text(encoding="utf-8"), flags=re.M).group(1)


def _manifest() -> str:
    return MANIFEST.read_text(encoding="utf-8")


def _engine_requirement() -> str:
    return re.search(r'^interscript_rs = \{(.*)\}$', _manifest(), flags=re.M).group(1)


def _record() -> dict[str, str]:
    """PROVENANCE.md's table: cell -> cell."""
    rows: dict[str, str] = {}
    for line in PROVENANCE.read_text(encoding="utf-8").splitlines():
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")] if line.startswith("|") else []
        if len(cells) == 2 and cells[0] != "---":
            rows[cells[0]] = cells[1]
    return rows


def test_the_engine_is_the_crate_provenance_records():
    version = re.search(r'version = "([^"]+)"', _engine_requirement()).group(1)
    record = _record()
    assert record["crate version (`interscript._native.version()`)"] == f"`{version}`"
    assert record["source repository"] == "`https://github.com/interscript/interscript-rs`"
    assert re.fullmatch(r"`[0-9a-f]{7}` \(.*", record["source commit"]), "the commit the crate was published from"


def test_the_engine_is_taken_alone_as_the_wasm_module_builds_it():
    requirement = _engine_requirement()
    assert 'package = "interscript"' in requirement
    assert "default-features = false" in requirement
    # `ml` and `fetch` are CLI-only: the binding must not pull ONNX Runtime
    # or the download channel into a wheel.
    assert not re.search(r"(?<!-)\bfeatures\s*=", requirement)


def test_the_lock_pins_the_engine_at_the_recorded_version():
    version = re.search(r'version = "([^"]+)"', _engine_requirement()).group(1)
    lock = LOCK.read_text(encoding="utf-8")
    assert f'name = "interscript"\nversion = "{version}"' in lock
    # Everything the wheel compiles comes from the registry, pinned.
    assert "source = \"git" not in lock


def test_the_wheel_targets_the_stable_abi_at_the_package_floor():
    """One wheel per platform serves every CPython the package accepts:
    the binding's abi3 floor is the package's requires-python floor."""
    abi = re.search(r'"(abi3-py3\d+)"', _manifest()).group(1)
    floor = _pyproject("requires-python").removeprefix(">=")
    assert abi == "abi3-py" + floor.replace(".", "")
    assert _pyproject("module-name") == "interscript._native"


def test_the_license_is_bsd_3_clause_everywhere():
    assert re.search(r'^license = "BSD-3-Clause"$', _manifest(), flags=re.M)
    assert _pyproject("license") == "BSD-3-Clause"
