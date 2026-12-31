"""Hebrew lexical stress layer v0 (deterministic, zero-training).

Convention (phonikud/heb-g2p-benchmark, espeak-IPA surface): every
Hebrew word carries one stress mark ``ˈ`` placed immediately before
the stressed vowel of the IPA output (``hˈu``, ``tsafˈa``, ``ʔˈet``).
Stress is decided on the pointed (nikud) word; the layer only selects
which vowel nucleus of the rendered IPA receives the mark.

Rule priority (first match wins; each rule returns the stressed
syllable counted from the end, 1 = final / milra, 2 = penultimate /
milel):

1. ``STRESS_LEXICON`` - hand-curated standard Israeli Hebrew function
   words and irregulars, keyed by the unpointed consonant skeleton so
   niqqud disagreements do not disable an entry.  Leading clitics
   (ו ה ב ל כ מ ש) are stripped when the remainder is an entry, because
   proclitics never move stress (וְאֵלֶּה -> אֵלֶּה).  Not derived from
   any benchmark corpus.
2. One vowel nucleus - stress it.
3. Furtive patach - final ח/ע bearing ַ/ֲ (or final ה with mappiq and
   patach): the last vowel is epenthetic, stress the vowel before it
   (רוּחַ rˈuaχ, תַּפּוּחַ tapˈuaχ, מַדּוּעַ madˈua).
4. Dual -ַיִם and CáyiC segolates - a patach + yod-hiriq + closed
   final consonant: יָדַיִם jadˈajim, מַיִם mˈajim, שָׁמַיִם ʃamˈajim,
   בַּיִת bˈait, עָלַיִךְ ʕalˈajiχ.
5. Possessive suffixes -ֶיךָ/-ֶיהָ (segol + bare yod + kaf/he qamats)
   and -ֵינוּ (tsere + bare yod + nun + shuruk) are penultimate:
   עָלֶיךָ ʕalˈeχa, אֵלֶיהָ elˈea, עָלֵינוּ ʕalˈenu.
6. Past 1cs -תִּי - historical penultimate stress of the suffix
   (כָּתַבְתִּי kaˈtavti) when the stem ends in sheva (regular),
   a hollow root's bare aleph/he (בָּאתִי bˈati), a bare mater after
   hiriq (שָׁתִיתִי ʃatˈiti, הָיִיתִי haˈiti) or the geminate patach
   (נָתַתִּי natˈati).  A qamats-final stem (הַצָּרְפָתִי final) or a
   tsere mater (בֵּיתִי betˈi) is not the past suffix.
   Past 1cp -נוּ likewise after a sheva stem (וְאָכַלְנוּ) or a hollow
   bare yod after hiriq (אָמִינוּ ʔamˈinu).
7. Segolate class - last nucleus is segol ֶ, or patach ַ after a
   segolate-class vowel, or patach after patach on a guttural, in a
   closed final syllable:
     - last nucleus segol ֶ: penult.  With 3+ nuclei the vowel before
       the final segol must be a full (non-hataf) vowel, so prefixed
       segolates and the present-participle feminine / -et nouns carry
       penult (בְּסֶרֶט bəsˈeʁet, הַדֶּרֶךְ hadˈeʁex, כּוֹתֶבֶת
       kotˈevet, מִשְׁמֶרֶת miʃmˈeʁet) while a prefixed hataf-initial
       base stays final (בֶּאֱמֶת beʔemˈet).  With 2 nuclei the first
       vowel must be segolate-class (ֶ ֵ ֹ ִ ֻ): סֵפֶר sˈefeʁ,
       בֹּקֶר bˈokeʁ, יֶלֶד jˈeled, but not אֱמֶת ʔemˈet or
       אַתֶּם ʔatˈem;
     - patach ַ on the closed final syllable directly after a segol
       nucleus, before a final guttural/resh (פֶּרַח pˈeʁax, רֶגַע
       ʁˈega).  A holam first vowel is not matched because it overlaps
       yiqtol verbs (אֹמַר ʔoˈmaʁ is final);
     - patach-patach on a guttural (נַעַר nˈaʔaʁ, שַׁעַר ʃˈaʔaʁ,
       טַעַם tˈaʔam, פַּחַד pˈaxad);
     - pronoun suffix endings -כם/-כן, -תם/-תן, -הם/-הן (and the
       homographic 2mp/2fp) stay final: עֲלֵיכֶם ʔalexˈem.
8. Default - final stress (milra), the majority class.

Documented limits (v0): no audio or spoken-norm evidence is used;
loanword plurals/adjectives and loanword antepenultima (מוֹדֶלִים,
מוֹדֶרְנִי, אָמֶרִיקָה) are not modelled beyond the lexicon; construct-
state stress shifts are not modelled; a word the plane leaves unpointed
has no vowels to stress; homographs with different stress (e.g. שֵׁנִי
"second" vs שְׁנֵי "two of") resolve to the default.
"""

from __future__ import annotations

from collections.abc import Sequence

STRESS_MARK = "ˈ"
VOWEL_IPA = frozenset("aeiouə")

# Hebrew points (Unicode).
SHEVA = "\u05b0"
HATAF_SEGOL = "\u05b1"
HATAF_PATACH = "\u05b2"
HATAF_QAMATS = "\u05b3"
HIRIQ = "\u05b4"
TSERE = "\u05b5"
SEGOL = "\u05b6"
PATACH = "\u05b7"
QAMATS = "\u05b8"
HOLAM = "\u05b9"
QUBUTS = "\u05bb"
DAGESH = "\u05bc"

_FULL_VOWEL_MARKS = frozenset(
    (
        HATAF_SEGOL,
        HATAF_PATACH,
        HATAF_QAMATS,
        HIRIQ,
        TSERE,
        SEGOL,
        PATACH,
        QAMATS,
        HOLAM,
        QUBUTS,
    )
)
# First-syllable vowels of the segolate class (hataf vowels excluded:
# אֱמֶת is final-stressed).
_SEGOLATE_FIRST = frozenset((SEGOL, TSERE, HOLAM, HIRIQ, QUBUTS))
_HATAF_VOWELS = frozenset((HATAF_SEGOL, HATAF_PATACH, HATAF_QAMATS))
_GUTTURALS = frozenset("חעהא")
_VOWEL_LETTERS = frozenset("אהוי")
_HEBREW_LETTERS = frozenset("אבגדהוזחטיכלמנסעפצקרשתךםןףץ")
_FINAL_TO_REGULAR = str.maketrans("ךםןףץ", "כמנפצ")
_CLITICS = frozenset("והבלכמש")

# Standard Israeli Hebrew function words and irregulars.  Values are
# the stressed syllable counted from the end (1 = final, 2 = penult,
# 3 = antepenult).  Not derived from any benchmark corpus.
_LEXICON_RAW: dict[str, int] = {
    # pronouns, demonstratives, question words
    "אני": 1,       # aˈni
    "אתה": 1,       # aˈta
    "אתם": 1,       # aˈtem
    "אתן": 1,       # aˈten
    "אנחנו": 2,     # aˈnaχnu
    "אלה": 2,       # ˈele
    "אלו": 2,       # ˈelu
    "למה": 2,       # ˈlama
    "כמה": 2,       # ˈkama
    "איפה": 2,      # ˈefo
    "משהו": 3,      # ˈmaʃehu
    "מישהו": 3,     # ˈmiʃehu
    "מישהי": 3,     # ˈmiʃehi
    # particles and irregulars whose surface pattern misfires the
    # general rules
    "אשר": 1,       # aˈʃeʁ (segol-final, final stress)
    "אחר": 1,       # aˈχaʁ (patach-patach, final stress)
    "אחת": 1,       # aˈχat
    "אחד": 1,       # eˈχad
    "מים": 2,       # ˈmajim (dual in form)
    "חיים": 1,      # χaˈjim (geminate yod, final)
    "קרקע": 2,      # ˈkarkaʕ (patach-patach, silent final ayin)
    "שלנו": 2,      # ʃeˈlanu
    "כולנו": 2,     # kulˈanu (ktiv male spelling)
    "כלנו": 2,      # kulˈanu (pointed spelling without the vav)
    "ממנו": 2,      # miˈmenu
    # Aramaic kinship terms (penultimate in Israeli Hebrew)
    "אמא": 2,       # ˈima
    "אבא": 2,       # ˈaba
    "סבא": 2,       # ˈsaba
    "סבתא": 2,      # ˈsavta
}


def _skeleton(word: str) -> str:
    """Unpointed consonant skeleton with final forms folded."""
    return "".join(ch for ch in word if ch in _HEBREW_LETTERS).translate(
        _FINAL_TO_REGULAR
    )


STRESS_LEXICON: dict[str, int] = {
    _skeleton(word): position for word, position in _LEXICON_RAW.items()
}


def lexicon_stress_from_end(word: str) -> int | None:
    """Stressed syllable from the end for a lexicon word, or None.

    Tries the exact skeleton first, then strips up to two leading
    proclitics (ו ה ב ל כ מ ש) when the remainder is a lexicon entry.
    """
    skel = _skeleton(word)
    for _ in range(3):
        position = STRESS_LEXICON.get(skel)
        if position is not None:
            return position
        if not skel or skel[0] not in _CLITICS:
            return None
        skel = skel[1:]
    return None


def _base(letter: str) -> str:
    """Base consonant of a unit letter (drops a shin/sin dot)."""
    return letter[0] if letter else ""


def _has_vowel(segment: str) -> bool:
    return any(ch in VOWEL_IPA for ch in segment)


def _vowel_marks(cluster: str) -> list[str]:
    return [ch for ch in cluster if ch in _FULL_VOWEL_MARKS]


def _strict_closed(letter: str, cluster: str) -> bool:
    """Final consonant closing the syllable: no vowel (dagesh allowed)."""
    return _base(letter) not in _VOWEL_LETTERS and all(
        ch == DAGESH for ch in cluster
    )


def _segol_closed(letter: str, cluster: str) -> bool:
    """Closed final consonant; a trailing sheva is tolerated."""
    return _base(letter) not in _VOWEL_LETTERS and all(
        ch in (DAGESH, SHEVA) for ch in cluster
    )


def _last_vowel_unit(
    units: Sequence[tuple[str, str]], segments: Sequence[str]
) -> int:
    for i in range(len(units) - 1, -1, -1):
        if _has_vowel(segments[i]):
            return i
    return -1


def _prev_vowel_unit(
    units: Sequence[tuple[str, str]], segments: Sequence[str], before: int
) -> int:
    for i in range(before - 1, -1, -1):
        if _has_vowel(segments[i]):
            return i
    return -1


def _vowel_count(segments: Sequence[str]) -> int:
    return sum(1 for seg in segments for ch in seg if ch in VOWEL_IPA)


def rule_stress_from_end(
    units: Sequence[tuple[str, str]], segments: Sequence[str]
) -> int:
    """Stressed syllable from the end by the rule table (1 final, 2 penult)."""
    if not units:
        return 1
    last_letter, last_cluster = units[-1]
    base_last = _base(last_letter)

    # 3. furtive patach: final ח/ע with patach, or final ה mappiq+patach
    if base_last in ("ח", "ע") and (
        PATACH in last_cluster or HATAF_PATACH in last_cluster
    ):
        return 2
    if base_last == "ה" and DAGESH in last_cluster and PATACH in last_cluster:
        return 2

    # 4. dual -ַיִם / CáyiC with patach + yod-hiriq + closed consonant
    if len(units) >= 3:
        _, c3 = units[-3]
        l2, c2 = units[-2]
        l1, c1 = units[-1]
        if (
            _base(l2) == "י"
            and HIRIQ in c2
            and PATACH in c3
            and _segol_closed(l1, c1)
        ):
            return 2

    # 5. possessive -ֶיךָ / -ֶיהָ (segol + bare yod + qamats letter)
    if len(units) >= 3:
        l3, c3 = units[-3]
        l2, c2 = units[-2]
        l1, c1 = units[-1]
        if (
            SEGOL in c3
            and _base(l2) == "י"
            and not _vowel_marks(c2)
            and _base(l1) in ("ך", "ה")
            and QAMATS in c1
        ):
            return 2
    # -ֵינוּ (tsere + bare yod + nun + shuruk)
    if len(units) >= 4:
        l4, c4 = units[-4]
        l3, c3 = units[-3]
        l2, c2 = units[-2]
        l1, c1 = units[-1]
        if (
            TSERE in c4
            and _base(l3) == "י"
            and not _vowel_marks(c3)
            and _base(l2) == "נ"
            and not c2
            and _base(l1) == "ו"
            and DAGESH in c1
        ):
            return 2

    # 6. past 1cs -תִּי (tav hiriq + bare yod); the letter before the
    # suffix is a sheva-final stem consonant (כָּתַבְתִּי), a hollow
    # root's aleph/he (בָּאתִי), a bare mater after hiriq/qubuts
    # (שָׁתִיתִי, הָיִיתִי) or the geminate patach (נָתַתִּי).  It is
    # not a noun's qamats-final stem (הַצָּרְפָתִי is final) nor a
    # tsere mater (בֵּיתִי is final).
    if len(units) >= 3:
        l2, c2 = units[-2]
        l1, c1 = units[-1]
        if (
            _base(l2) == "ת"
            and HIRIQ in c2
            and _base(l1) == "י"
            and all(ch == DAGESH for ch in c1)
        ):
            l0, c0 = units[-3]
            m0 = _vowel_marks(c0)
            if SHEVA in c0 and not m0:
                return 2
            if PATACH in m0:
                return 2
            if not m0 and SHEVA not in c0:
                if _base(l0) in ("א", "ה"):
                    return 2
                if _base(l0) in ("י", "ו") and len(units) >= 4:
                    m_prev = _vowel_marks(units[-4][1])
                    if HIRIQ in m_prev or QUBUTS in m_prev:
                        return 2

    # 6b. past 1cp -נוּ (nun + shuruk) after a sheva-final stem
    # (וְאָכַלְנוּ) or a hollow stem's bare yod after hiriq (אָמִינוּ).
    if len(units) >= 3:
        l2, c2 = units[-2]
        l1, c1 = units[-1]
        if (
            _base(l1) == "ו"
            and DAGESH in c1
            and _base(l2) == "נ"
            and not _vowel_marks(c2)
            and SHEVA not in c2
        ):
            l0, c0 = units[-3]
            if SHEVA in c0 and not _vowel_marks(c0):
                return 2
            if (
                not _vowel_marks(c0)
                and _base(l0) == "י"
                and len(units) >= 4
                and HIRIQ in _vowel_marks(units[-4][1])
            ):
                return 2

    # 7. segolate class
    lv = _last_vowel_unit(units, segments)
    if 0 <= lv < len(units) - 1:
        lv_letter, lv_cluster = units[lv]
        base_lv = _base(lv_letter)
        n = _vowel_count(segments)

        # pronoun suffixed endings stay final: -כם/-כן, -תם/-תן, -הם/-הן
        if lv == len(units) - 2:
            l2, c2 = units[-2]
            l1, c1 = units[-1]
            if (
                _base(l2) in ("כ", "ה", "ת")
                and SEGOL in c2
                and _base(l1) in ("ם", "ן")
                and _strict_closed(l1, c1)
            ):
                if _base(l2) == "כ":
                    return 1
                if _base(l2) == "ת" and (DAGESH in c2 or n >= 3):
                    return 1
                if _base(l2) == "ה" and n >= 3:
                    return 1

        pv = _prev_vowel_unit(units, segments, lv)
        pv_marks = _vowel_marks(units[pv][1]) if pv >= 0 else []
        adjacent = pv >= 0 and lv == pv + 1
        if SEGOL in lv_cluster and _segol_closed(last_letter, last_cluster):
            if n >= 3:
                # a prefixed hataf-initial base (בֶּאֱמֶת) stays final:
                # the vowel before the final segol must be full (non-hataf)
                if any(m not in _HATAF_VOWELS for m in pv_marks):
                    return 2
            elif any(m in _SEGOLATE_FIRST for m in pv_marks):
                return 2
        if PATACH in lv_cluster and _strict_closed(last_letter, last_cluster):
            if adjacent and base_last in ("ח", "ע", "ר") and SEGOL in pv_marks:
                # segolate noun with patach second vowel before a
                # guttural/resh (פֶּרַח, רֶגַע); a holam first vowel is
                # NOT matched because it overlaps yiqtol verbs (אֹמַר)
                return 2
            if adjacent and PATACH in pv_marks and base_lv in _GUTTURALS:
                # patach-patach segolates (נַעַר, שַׁעַר, טַעַם)
                return 2

    # 8. default: final stress
    return 1


def mark_stress(ipa: str, from_end: int) -> str:
    """Insert the stress mark before the ``from_end``-th vowel nucleus."""
    vowels = [i for i, ch in enumerate(ipa) if ch in VOWEL_IPA]
    if not vowels:
        return ipa
    idx = len(vowels) - max(1, from_end)
    if idx < 0:
        idx = 0
    at = vowels[idx]
    return ipa[:at] + STRESS_MARK + ipa[at:]


def apply_stress(
    ipa: str,
    word: str,
    units: Sequence[tuple[str, str]],
    segments: Sequence[str],
) -> str:
    """Apply the stress layer to one word's rendered IPA."""
    from_end = lexicon_stress_from_end(word)
    if from_end is None:
        from_end = rule_stress_from_end(units, segments)
    return mark_stress(ipa, from_end)
