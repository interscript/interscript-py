# CLAUDE.md — interscript-py

The official Python runtime: deterministic transliteration over the
ISC map corpus, parsing the map DSL directly. Project purpose and
direction: `interscript-models` README.

## Facts that bite

- The engine parses `.imp`/`.isc` directly — no precompiled map
  modules, no monorepo bootstrap in the runtime path.
- Release = push `v*` tag → PyPI trusted publishing. The publisher is
  currently registered against the archived `secryst/secryst-py` and
  must be re-registered by the owner to this repo before any release
  can exchange credentials (the 0.2.1 blocker).
- Maps that need vocalized input dispatch to a crystal through the
  optional phonological layer (`secryst` stdlib function); an engine
  without it cannot execute maps that declare a vocalization step.
- Measured coverage is stated against maps' own embedded tests — keep
  that honest; document gaps in the suite, not in prose.
- The wasm engine (`src/interscript/wasm/`) is the interscript-rs engine
  embedded through wasmtime — a HOST, no engine logic — and the default
  behind `load_map`/`transliterate`. `engine_capi.wasm` is vendored
  with a `PROVENANCE` record (commit + sha256 + parity) and is rebuilt
  ONLY from that commit with interscript-rs `tools/wasm/build.sh`;
  replacing the module means re-recording the provenance AND the parity
  record. Its imports are stubbed by role, never by wasm-bindgen's
  per-build hash.
- The regex executor (`engine.py`, `isc.py`, `parser.py`, `expr.py`) is
  DEPRECATED: an explicit opt-in (`engine="re"` / `INTERSCRIPT_ENGINE=re`)
  that warns, kept because it was byte-identical on the whole golden
  capture. Removing it (`Engine`, `ExecutionError`, `parse_file` are
  public names; `equivalence.check` is built on it) is an owner
  decision gated on a green `parity-full.yml` dispatch with
  `strict_re=true`.

## Laws

- PRs only, never commit to main. Versions are owner decisions.
- No unconditional sibling-repo paths: dependencies resolve from the
  registry; local paths are conditional fallbacks only.
- Package immutability at runtime: no writes into the installed
  package.
