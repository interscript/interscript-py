# PROVENANCE — the native engine's crate

`ext/interscript_native` holds the sources of the package's native engine: a
PyO3 binding over the interscript-rs core, compiled into
`interscript._native` and the default engine behind
`interscript.load_map`/`transliterate` (`interscript.native`). The engine is
not vendored — it is the `interscript` crate from crates.io, a cargo
dependency required in the repository's `Cargo.toml` and locked in the
repository's `Cargo.lock`.

It is the SAME engine the `iscrs` CLI, the npm `@interscript/engine-wasm`
package and the vendored `engine_capi.wasm` run — the wasm module is built
from this same crate version and commit — and both are byte-identical on
the whole rs golden capture (`tests_parity/`). There is no second engine
and no Python transliteration logic behind it.

| | |
| --- | --- |
| source repository | `https://github.com/interscript/interscript-rs` |
| crate version (`interscript._native.version()`) | `0.4.8` |
| source commit | `eb10963` (the `release: bump to 0.4.8` commit the crate was published from) |
| engine features | none (`default-features = false`, as the wasm module builds it) |
| engine dependencies | the engine's own `Cargo.lock` at that commit (`python tools/native_lock_check.py`) |
| declared in | `Cargo.toml` (the repository root), locked in `Cargo.lock` |
| binding | PyO3 against the stable ABI (`abi3-py310`): one wheel per platform, every CPython >= 3.10 |

`tests/test_native_provenance.py` pins the version named here to the one in
the manifest, so the two cannot drift apart unnoticed.

## Why 0.4.8

0.4.2 predates the engine API this binding calls (`Engine::info`/`MapInfo`);
0.4.4 adds the detector and the reversed-name lookup; 0.4.5 adds
`transliterate_each` and the rule-sequence perf line; 0.4.7 adds the
`transliterate_each` / reverse C-ABI exports; 0.4.8 adds the precompiled
map bundle (`load_compiled_bundle`). An engine bump is a version change
here, a reseed, a parity run — never a `cargo update`.

## Why the lock is seeded, not resolved

The engine is a dependency, so the versions of everything it compiles come
from THIS repository's `Cargo.lock`. A fresh resolve once picked `parsanol`
1.5.44 against the engine's own 1.5.6 — a second parser under the same map
corpus. The lock is therefore seeded from the engine's own lock, and
`tools/native_lock_check.py` fails when the engine's runtime dependencies are
not the versions the engine's lock builds.

## Bumping the engine

Bumping the version is an owner decision: it changes the engine every
`interscript.transliterate` call runs (`src/interscript/wasm/PROVENANCE` holds
the same rule for the wasm module).

```sh
# Cargo.toml: the new version
python tools/native_lock_check.py --seed   # the engine's versions, the binding's packages
python tools/native_lock_check.py
PARITY_FULL=1 pytest tests_parity/         # the whole capture, through both engines
```

A new lock is reviewed like code: `git diff Cargo.lock`.
