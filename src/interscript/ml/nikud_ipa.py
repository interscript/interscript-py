"""nikud->IPA: deterministic Hebrew phonemization rules (WO07).

Standard Israeli reading over letter x nikud-cluster pairs. Cluster
order is the corpus convention (as written); shin/sin dots carry their
own meaning. Rules are word-local: each Hebrew run in the input is
phonemized as a standalone word, so a word-initial sheva is mobile, a
word-final heh is silent and the qamats-qatan lexicon applies inside
multi-word text (the word-level contract the unit tests pin).

Documented limitations: no spoken-norm variation (that is the ReNikud
audio-supervised territory), no teamim. Qamats-qatan is lexicon-resolved;
overrides beat rules. Lexical stress is off by default; ``stress=True``
adds the deterministic stress layer (hebrew_stress.py, v0).
"""

from __future__ import annotations

import re

from interscript.ml import hebrew_stress

NIKUD = set("ְֱֲֳִֵֶַָֹֺֻּֽֿׁׂ")
DAGESH = "ּ"
_HEBREW_LETTERS = "אבגדהוזחטיכלמנסעפצקרשתךםןףץ"
_RUN_RE = re.compile(
    "[" + "".join(sorted(set(_HEBREW_LETTERS) | NIKUD)) + "]+"
)

_LETTERS = {
    "א": "", "ב": "v", "בּ": "b", "ג": "g", "ד": "d", "ה": "h",
    "ו": "v", "ז": "z", "ח": "x", "ט": "t", "י": "j",
    "כ": "x", "כּ": "k", "ך": "x", "ל": "l", "מ": "m", "ם": "m",
    "נ": "n", "ן": "n", "ס": "s", "ע": "", "פ": "f", "פּ": "p",
    "ף": "f", "צ": "t͡s", "ץ": "t͡s", "ק": "k", "ר": "ʁ", "שׁ": "ʃ",
    "שׂ": "s", "ש": "ʃ", "ת": "t", "תּ": "t",
}
_VOWELS = {
    "ַ": "a", "ָ": "a", "ֲ": "a", "ֱ": "e", "ֳ": "o", "ִ": "i",
    "ֵ": "e", "ֶ": "e", "ֹ": "o", "ֻ": "u", "ְ": "",
}
_LEXICON = {
    "כָּל": "kol",   # qamats qatan
    "נָא": "na",
}
_FINAL_FORMS = set("ךםןףץ")
_VOWEL_IPA = set("aeiouə")


def _parse(text: str) -> list[tuple[str, str]]:
    units: list[tuple[str, str]] = []
    for ch in text:
        if ch in NIKUD and ch not in "ׁׂ":
            if units:
                units[-1] = (units[-1][0], units[-1][1] + ch)
            else:
                units.append(("\x00", ch))
            continue
        if units and units[-1][0] in ("ש", "שׁ", "שׂ") and ch in "ׁׂ":
            units[-1] = ("ש" + ch, units[-1][1])
            continue
        units.append((ch, ""))
    return units


def _render_units(units: list[tuple[str, str]]) -> list[str]:
    """Render one word's units to per-unit IPA segments (aligned 1:1)."""
    out: list[str] = []
    prev = ""  # last emitted segment (skipped matres do not reset it)
    for i, (letter, cluster) in enumerate(units):
        last = i == len(units) - 1
        vowels = "".join(_VOWELS.get(c, "") for c in cluster if c in _VOWELS)

        if letter == "\x00":  # leading marks: emit the vowel only
            prev = vowels
            out.append(vowels)
            continue

        if letter == "ו" and cluster:
            if DAGESH in cluster:  # shuruk
                prev = "u"
                out.append("u")
                continue
            if "ֹ" in cluster:  # holam on vav
                prev = "o"
                out.append("o")
                continue

        if letter == "י":
            if "ִ" in cluster:
                seg = "i" if prev and prev[-1] in _VOWEL_IPA else "ji"
                prev = seg
                out.append(seg)
                continue
            if not cluster and prev and prev[-1] in _VOWEL_IPA:
                # bare yod after a vowel: silent lengthener (keep alignment)
                out.append("")
                continue
            if "ֵ" in cluster:
                prev = vowels  # yod as tsere-mater
                out.append(vowels)
                continue

        if letter in ("א", "ע"):
            # gutturals carry ʔ when vocalized (Israeli/TTS convention),
            # fully silent when bare
            seg = "ʔ" + vowels if vowels else ""
            prev = seg
            out.append(seg)
            continue

        if letter == "ה" and last:
            prev = vowels
            out.append(vowels)  # final heh is silent
            continue

        # begadkefat: the dagesh spelling is the hard-stop key
        if DAGESH in cluster:
            base = _LETTERS.get(letter + DAGESH, _LETTERS.get(letter, ""))
        else:
            base = _LETTERS.get(letter, "")
        if not base and letter not in _LETTERS and not cluster:
            prev = letter
            out.append(letter)  # non-Hebrew: pass through
            continue
        if not vowels and "ְ" in cluster:
            # sheva: word-initial onset = ə, otherwise silent
            if not out and letter not in _FINAL_FORMS:
                vowels = "ə"
        seg = base + vowels
        prev = seg
        out.append(seg)
    return out


def _render_run(run: str, stress: bool) -> str:
    if run in _LEXICON:
        ipa = _LEXICON[run]
        if stress:
            ipa = hebrew_stress.mark_stress(
                ipa, hebrew_stress.lexicon_stress_from_end(run) or 1
            )
        return ipa
    units = _parse(run)
    segments = _render_units(units)
    ipa = "".join(segments)
    if stress:
        ipa = hebrew_stress.apply_stress(ipa, run, units, segments)
    return ipa


def nikud_to_ipa(text: str, stress: bool = False) -> str:
    """Pointed Hebrew -> IPA.  ``stress=True`` adds lexical stress marks."""
    parts: list[str] = []
    pos = 0
    for match in _RUN_RE.finditer(text):
        if match.start() > pos:
            parts.append(text[pos:match.start()])
        parts.append(_render_run(match.group(0), stress))
        pos = match.end()
    if pos < len(text):
        parts.append(text[pos:])
    return "".join(parts)


def plane_to_ipa(model, text: str, stress: bool = False) -> str:
    """Chain a plane model's nikud restoration into the IPA rules."""
    return nikud_to_ipa(model.translate(text), stress=stress)
