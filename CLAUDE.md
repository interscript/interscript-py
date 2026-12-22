# CLAUDE.md — interscript-py

The official Python runtime: deterministic transliteration over the
ISC map corpus, parsing the map DSL directly. Project purpose and
direction: `interscript-models` README.

## Facts that bite

- The engines parse `.isc`/`.iml` sources directly — no precompiled map
  modules, no monorepo bootstrap in the runtime path; a legacy `.imp`
  map does not load.
- Release = push `v*` tag → PyPI trusted publishing: one abi3 wheel per
  platform plus the sdist, each wheel smoked on its platform before
  anything is published. The publisher is
  currently registered against the archived `secryst/secryst-py` and
  must be re-registered by the owner to this repo before any release
  can exchange credentials — the reason the v0.3.0 tag run built and
  passed everything and still failed at publish (`invalid-publisher`);
  PyPI shows 0.1.0. Until then v0.3.0 is distributed through its GitHub
  release (the tag run's wheels + sdist + `SHA256SUMS`, owner-approved
  notes); once the publish goes through, a dispatch of `release.yml` on
  the tag publishes and adds the SBOM to that same release. A dispatch
  on a branch is a rehearsal that publishes nothing.
  The release matrix is macOS universal2, manylinux2014
  x86_64/aarch64/armv7l/i686/ppc64le/s390x, musllinux_1_2
  x86_64/aarch64/armv7l/i686, and Windows win32/win_amd64/win_arm64 plus
  the sdist; it landed after the v0.3.0 tag, whose run built the earlier
  seven wheels. A tag run uses the workflow at the tag's commit, so the
  full matrix first ships with the next tag. Cross-built arches are
  smoked under QEMU; wasmtime has native builds only for x86_64 and
  aarch64 (its pure-Python wheel installs everywhere and refuses the
  other arches at import — the native engine is the default).
- Maps that need vocalized input dispatch to a crystal through the
  optional phonological layer (`secryst` stdlib function); an engine
  without it cannot execute maps that declare a vocalization step.
- Measured coverage is stated against maps' own embedded tests — keep
  that honest; document gaps in the suite, not in prose.
- The native engine (`src/interscript/native/` over `interscript._native`,
  a PyO3 binding whose sources are `ext/interscript_native/`) is the
  interscript-rs engine linked into the package — a HOST, no engine
  logic — and the DEFAULT behind `load_map`/`transliterate`. The engine
  is the `interscript` crate from crates.io, never a path dependency: the
  version in `Cargo.toml` must match `ext/interscript_native/PROVENANCE.md`,
  and `Cargo.lock` is seeded from the engine's own lock — after an engine
  bump run `python tools/native_lock_check.py --seed`, then the check;
  never `cargo update`. The wheel is built against the stable ABI
  (`abi3-py310`, the package's floor).
- The wasm engine (`src/interscript/wasm/`) is the same engine embedded
  through wasmtime — a HOST, no engine logic — and the FALLBACK: the
  default routes to it wherever `interscript.native.available()` is
  False, and `engine="wasm"` selects it. `engine_capi.wasm` is vendored
  with a `PROVENANCE` record (commit + sha256 + parity) and is rebuilt
  ONLY from that commit with interscript-rs `tools/wasm/build.sh`;
  replacing the module means re-recording the provenance AND the parity
  record. Its imports are stubbed by role, never by wasm-bindgen's
  per-build hash. The load-path loader, `src/interscript/loader.py`, is
  shared by both engines.
- The regex executor (`engine.py`, `isc.py`, `parser.py`, `expr.py`) is
  REMOVED — the owner's decision, taken after the removal gate held: a
  green `parity-full.yml` dispatch with `strict_re=true` on `main` (run
  49049194962, zero deltas on every leg of the whole capture). The
  surface now: `engine="re"` raises naming the removal;
  `on_unsupported` is accepted on `load_map` and inert;
  `ExecutionError` is an alias of `interscript.errors.EngineError`;
  `Engine`/`parse_file` went with the executor;
  `equivalence.check` runs both systems on one engine;
  `map_exist`/`map_list` follow the loader (`.isc`, then `.iml`,
  libraries included). The parity-full workflow has no `strict_re`
  input anymore; the nightly gates the embedded tests at zero failures.

## Laws

- PRs only, never commit to main. Versions are owner decisions.
- No unconditional sibling-repo paths: dependencies resolve from the
  registry; local paths are conditional fallbacks only.
- Package immutability at runtime: no writes into the installed
  package.
