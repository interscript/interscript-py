#!/usr/bin/env python3
"""Pin the native engine's dependency versions to the engine's own lock.

The engine behind the native extension (``ext/interscript_native``) is the
``interscript`` crate, a cargo dependency: the versions of everything it
compiles come from THIS repository's ``Cargo.lock``, not from the engine's.
A fresh resolve once picked ``parsanol`` 1.5.44 against the engine's own
1.5.6 — a second parser under the same map corpus. The lock is therefore
seeded from the engine's own lock (the published crate ships it), and the
check fails unless every package our lock builds for the engine is a
version the engine's own lock pins.

    python tools/native_lock_check.py          # the check
    python tools/native_lock_check.py --seed   # reseed after an engine bump

A new lock is reviewed like code: ``git diff Cargo.lock``.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

ENGINE = "interscript"
LOCK = "Cargo.lock"
ROOT = Path(__file__).resolve().parent.parent

# "[[package]]\nname = \"x\"\nversion = \"1.2.3\"" — a lockfile entry's head
_ENTRY = re.compile(r'\[\[package\]\]\nname = "([^"]+)"\nversion = "([^"]+)"')


def cargo(*args: str) -> str:
    out = subprocess.run(("cargo", *args), capture_output=True, text=True, cwd=ROOT)
    if out.returncode:
        sys.exit(out.stderr.strip())
    return out.stdout


def engine_lock_path() -> Path:
    """The engine's own lockfile, beside the manifest cargo resolved for us:
    the published crate ships it (so does a git checkout)."""
    packages = json.loads(cargo("metadata", "--format-version", "1"))["packages"]
    manifest = next(p for p in packages if p["name"] == ENGINE)["manifest_path"]
    return Path(manifest).parent / LOCK


def lock_versions(text: str) -> dict[str, set[str]]:
    """name -> the versions it is locked at (more than one for build helpers)."""
    versions: dict[str, set[str]] = {}
    for name, version in _ENTRY.findall(text):
        versions.setdefault(name, set()).add(version)
    return versions


def main() -> None:
    engine_lock = engine_lock_path()
    if "--seed" in sys.argv:
        shutil.copyfile(engine_lock, ROOT / LOCK)
        # Re-resolve: the engine's versions are kept, the extension's are added
        cargo("metadata", "--format-version", "1")

    # What this lock builds for the engine: "parsanol v1.5.6", ...
    tree = cargo(
        "tree", "--locked", "-p", ENGINE, "--edges", "normal", "--prefix", "none", "--format", "{p}"
    )
    ours = set(re.findall(r"^(\S+) v(\S+)", tree, flags=re.M))
    engine = lock_versions(engine_lock.read_text(encoding="utf-8"))

    drift = sorted((name, version) for name, version in ours if version not in engine.get(name, set()))
    if drift:
        listed = "\n".join(
            f"  {name} {version} (the engine's lock: {', '.join(sorted(engine.get(name, []))) or 'absent'})"
            for name, version in drift
        )
        sys.exit(f"{len(drift)} engine dependency version(s) are not what the engine's own lock pins:\n{listed}")
    print(f"Cargo.lock: {len(ours)} engine runtime dependency versions, all pinned by the engine's own lock")


if __name__ == "__main__":
    main()
