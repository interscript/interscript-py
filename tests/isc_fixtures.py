"""The fixtures of interscript-rs ``tests/wasm_capi.rs``, in the ISC a host
hands over — shared by the host test modules (wasm, native)."""

from __future__ import annotations

from pathlib import Path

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


def write_corpus(root: Path) -> Path:
    """A corpus in the release layout under ``root``: ``<root>/maps`` +
    ``<root>/libs``. The library ships both twins, as the corpus's
    libraries do — the engines load the .isc (locate's order), and the
    .iml twin exists so `map_list`/`list_sources` see both spellings."""
    (root / "maps").mkdir()
    (root / "libs").mkdir()
    (root / "maps" / "m-dep.isc").write_text(NEEDS_LIB, encoding="utf-8")
    (root / "libs" / "tlib-chars.isc").write_text(LIB, encoding="utf-8")
    (root / "libs" / "tlib-chars.iml").write_text(
        'aliases {\n  def_alias upper, any("AÉΣ")\n  def_alias digit, any("0123456789")\n}\n',
        encoding="utf-8",
    )
    (root / "maps" / "m-legacy.imp").write_text('stage { parallel { sub "a" "b" } }', encoding="utf-8")
    (root / "maps" / "m-cycle.isc").write_text(
        'system "T:cyc:1" { dependency "m-cycle" stage main { parallel { sub "a" "b" } } }', encoding="utf-8"
    )
    return root
