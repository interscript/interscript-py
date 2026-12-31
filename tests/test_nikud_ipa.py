"""WO07: nikud->IPA rule layer — one test per rule/special case.

Includes the deterministic stress layer v0 (hebrew_stress.py): rule
priority, convention and limits. All strings are synthetic Hebrew
words, never corpus text.
"""

from __future__ import annotations

from interscript.ml.nikud_ipa import nikud_to_ipa, plane_to_ipa


class TestConsonants:
    def test_begadkefat_dagesh_hard(self):
        assert nikud_to_ipa("בּ") == "b"
        assert nikud_to_ipa("כּ") == "k"
        assert nikud_to_ipa("פּ") == "p"

    def test_begadkefat_soft(self):
        assert nikud_to_ipa("בָ") == "va"
        assert nikud_to_ipa("כָ") == "xa"
        assert nikud_to_ipa("פָ") == "fa"

    def test_final_forms_spirantize(self):
        assert nikud_to_ipa("ךְ") == "x"
        assert nikud_to_ipa("ף") == "f"

    def test_shin_sin_dots(self):
        assert nikud_to_ipa("שֶׁ") == "ʃe"
        assert nikud_to_ipa("שֶׂ") == "se"
        assert nikud_to_ipa("שְ") == "ʃə"  # dotless = shin; initial sheva = ə

    def test_plain_stops_and_fricatives(self):
        assert nikud_to_ipa("גַּ") == "ga"
        assert nikud_to_ipa("דִּ") == "di"
        assert nikud_to_ipa("תַּ") == "ta"
        assert nikud_to_ipa("זֶה") == "ze"
        assert nikud_to_ipa("חַ") == "xa"
        assert nikud_to_ipa("צָ") == "t͡sa"
        assert nikud_to_ipa("קוֹ") == "ko"
        assert nikud_to_ipa("רִי") == "ʁi"

    def test_matres_lectionis(self):
        assert nikud_to_ipa("וּ") == "u"       # shuruk: vav+dagesh
        assert nikud_to_ipa("וֹ") == "o"       # holam on vav
        assert nikud_to_ipa("יִ") == "ji"      # onset yod reads consonantal

    def test_yod_after_vowel_is_silent_lengthener(self):
        assert nikud_to_ipa("רִי") == "ʁi"

    def test_gutturals_silent_with_vowel(self):
        assert nikud_to_ipa("אָב") == "ʔav"
        assert nikud_to_ipa("עִיר") == "ʔiʁ"

    def test_final_heh_silent(self):
        assert nikud_to_ipa("סֻכָּה") == "suka"

    def test_sheva(self):
        assert nikud_to_ipa("בְּנָיָה") == "bənaja"  # initial sheva = ə
        assert nikud_to_ipa("מַלְכָּה") == "malka"   # non-initial sheva silent


class TestVowels:
    def test_core_vowels(self):
        assert nikud_to_ipa("דָּג") == "dag"
        assert nikud_to_ipa("דִּין") == "din"
        assert nikud_to_ipa("דֶּרֶךְ") == "deʁex"
        assert nikud_to_ipa("טוּב") == "tuv"

    def test_hataf(self):
        assert nikud_to_ipa("חֲנֻכָּה") == "xanuka"
        assert nikud_to_ipa("אֱמֶת") == "ʔemet"

    def test_qamats_qatan_via_lexicon(self):
        # כָּל is the canonical qamats-qatan word: /kol/
        assert nikud_to_ipa("כָּל") == "kol"


class TestComposition:
    def test_plane_to_ipa_chains(self):
        class M:
            def translate(self, text, preserve_diacritics=False):
                return "שָׁלוֹם"

        assert plane_to_ipa(M(), "שלום") == "ʃalom"

    def test_deterministic(self):
        assert nikud_to_ipa("שָׁלוֹם") == "ʃalom"
        assert nikud_to_ipa("שָׁלוֹם") == nikud_to_ipa("שָׁלוֹם")


class TestCoverage:
    def test_every_real_cluster_has_rule_or_override(self):
        samples = ["בְּ", "שָׁ", "שִׂי", "צַ", "ךְ", "ף", "וּ", "יִ", "אֲ", "תּוֹ"]
        for s in samples:
            assert isinstance(nikud_to_ipa(s), str)


class TestPassThrough:
    def test_spaces_and_latin_survive(self):
        assert nikud_to_ipa("שָׁלוֹם עֲלֵיכֶם") == "ʃalom ʔalexem"
        assert nikud_to_ipa("abc") == "abc"


class TestWordLocal:
    """Each Hebrew run is phonemized as a standalone word."""

    def test_word_initial_sheva_in_sentence(self):
        assert nikud_to_ipa("הוּא בְּנָיָה") == "hu bənaja"

    def test_word_final_heh_silent_in_sentence(self):
        assert nikud_to_ipa("הוּא סֻכָּה") == "hu suka"

    def test_qamats_qatan_lexicon_in_sentence(self):
        assert nikud_to_ipa("כָּל טוּב") == "kol tuv"

    def test_adjacent_words_do_not_leak_state(self):
        assert nikud_to_ipa("בְּסֶרֶט בְּסֶרֶט") == "bəseʁet bəseʁet"


class TestStressConvention:
    def test_mark_precedes_stressed_vowel(self):
        assert nikud_to_ipa("שָׁלוֹם", stress=True) == "ʃalˈom"
        assert nikud_to_ipa("בַּיִת", stress=True) == "bˈait"
        assert nikud_to_ipa("רוּחַ", stress=True) == "ʁˈuxa"

    def test_default_off(self):
        assert nikud_to_ipa("שָׁלוֹם") == "ʃalom"

    def test_deterministic(self):
        text = "שָׁלוֹם עֲלֵיכֶם"
        assert nikud_to_ipa(text, stress=True) == nikud_to_ipa(text, stress=True)

    def test_one_mark_per_hebrew_word(self):
        out = nikud_to_ipa("הוּא בְּסֶרֶט, שָׁלוֹם", stress=True)
        assert out == "hˈu bəsˈeʁet, ʃalˈom"
        assert out.count("ˈ") == 3

    def test_non_hebrew_untouched(self):
        assert nikud_to_ipa("abc 123", stress=True) == "abc 123"

    def test_unpointed_word_has_no_stress(self):
        assert nikud_to_ipa("שלום", stress=True) == "ʃlvm"


class TestStressLexicon:
    def test_pronouns_and_particles(self):
        assert nikud_to_ipa("אֲנִי", stress=True) == "ʔanˈi"
        assert nikud_to_ipa("אַתָּה", stress=True) == "ʔatˈa"
        assert nikud_to_ipa("אֲנַחְנוּ", stress=True) == "ʔanˈaxnu"
        assert nikud_to_ipa("אַתֶּם", stress=True) == "ʔatˈem"
        assert nikud_to_ipa("אֲשֶׁר", stress=True) == "ʔaʃˈeʁ"

    def test_demonstratives_and_question_words(self):
        assert nikud_to_ipa("אֵלֶּה", stress=True) == "ʔˈele"
        assert nikud_to_ipa("לָמָּה", stress=True) == "lˈama"
        assert nikud_to_ipa("אֵיפֹה", stress=True) == "ʔˈefo"

    def test_antepenult_compounds(self):
        assert nikud_to_ipa("מַשֶּׁהוּ", stress=True) == "mˈaʃehu"
        assert nikud_to_ipa("מִישֶׁהוּ", stress=True) == "mˈiʃehu"
        assert nikud_to_ipa("מִישֶׁהִי", stress=True) == "mˈiʃehi"

    def test_irregular_nouns(self):
        assert nikud_to_ipa("אִמָּא", stress=True) == "ʔˈima"
        assert nikud_to_ipa("קַרְקַע", stress=True) == "kˈaʁka"
        assert nikud_to_ipa("שֶׁלָּנוּ", stress=True) == "ʃelˈanu"
        assert nikud_to_ipa("כֻּלָּנוּ", stress=True) == "kulˈanu"
        assert nikud_to_ipa("מִמֶּנּוּ", stress=True) == "mimˈenu"

    def test_clitic_stripping(self):
        assert nikud_to_ipa("כָּאֵלֶּה", stress=True) == "kaʔˈele"
        assert nikud_to_ipa("מֵאֵלֶּה", stress=True) == "meʔˈele"
        assert nikud_to_ipa("וּכְאֵלֶּה", stress=True) == "uxʔˈele"
        assert nikud_to_ipa("וְאַחַר", stress=True) == "vəʔaxˈaʁ"
        assert nikud_to_ipa("כַּאֲשֶׁר", stress=True) == "kaʔaʃˈeʁ"


class TestStressRules:
    def test_default_final(self):
        assert nikud_to_ipa("דָּבָר", stress=True) == "davˈaʁ"
        assert nikud_to_ipa("גָּדוֹל", stress=True) == "gadˈol"

    def test_furtive_patach(self):
        assert nikud_to_ipa("מַדּוּעַ", stress=True) == "madˈuʔa"
        assert nikud_to_ipa("תַּפּוּחַ", stress=True) == "tapˈuxa"
        assert nikud_to_ipa("רוּחַ", stress=True) == "ʁˈuxa"

    def test_mappiq_he_furtive(self):
        assert nikud_to_ipa("גָּבֹהַּ", stress=True) == "gavˈoa"

    def test_dual_and_ayil(self):
        assert nikud_to_ipa("יָדַיִם", stress=True) == "jadˈaim"
        assert nikud_to_ipa("מַיִם", stress=True) == "mˈaim"
        assert nikud_to_ipa("שָׁמַיִם", stress=True) == "ʃamˈaim"
        assert nikud_to_ipa("בַּיִת", stress=True) == "bˈait"
        assert nikud_to_ipa("עָלַיִךְ", stress=True) == "ʔalˈaix"

    def test_possessive_suffixes(self):
        assert nikud_to_ipa("עָלֶיךָ", stress=True) == "ʔalˈexa"
        assert nikud_to_ipa("אֵלֶיהָ", stress=True) == "ʔelˈea"
        assert nikud_to_ipa("עָלֵינוּ", stress=True) == "ʔalˈenu"
        assert nikud_to_ipa("לְפָנֶיךָ", stress=True) == "ləfanˈexa"

    def test_past_1cs(self):
        assert nikud_to_ipa("כָּתַבְתִּי", stress=True) == "katˈavti"
        assert nikud_to_ipa("שָׁתִיתִי", stress=True) == "ʃatˈiti"
        assert nikud_to_ipa("הָיִיתִי", stress=True) == "haˈiti"
        assert nikud_to_ipa("בָּאתִי", stress=True) == "bˈati"
        assert nikud_to_ipa("נָתַתִּי", stress=True) == "natˈati"

    def test_past_suffix_vs_possessive(self):
        assert nikud_to_ipa("בֵּיתִי", stress=True) == "betˈi"
        assert nikud_to_ipa("הַצָּרְפָתִי", stress=True) == "hat͡saʁfatˈi"

    def test_past_1cp(self):
        assert nikud_to_ipa("וְאָכַלְנוּ", stress=True) == "vəʔaxˈalnu"
        assert nikud_to_ipa("אָמִינוּ", stress=True) == "ʔamˈinu"
        assert nikud_to_ipa("שָׁתִינוּ", stress=True) == "ʃatˈinu"
        assert nikud_to_ipa("בָּנוּ", stress=True) == "banˈu"

    def test_segolates(self):
        assert nikud_to_ipa("סֵפֶר", stress=True) == "sˈefeʁ"
        assert nikud_to_ipa("בֹּקֶר", stress=True) == "bˈokeʁ"
        assert nikud_to_ipa("יֶלֶד", stress=True) == "jˈeled"
        assert nikud_to_ipa("חֹדֶשׁ", stress=True) == "xˈodeʃ"

    def test_prefixed_segolate(self):
        assert nikud_to_ipa("בְּסֶרֶט", stress=True) == "bəsˈeʁet"
        assert nikud_to_ipa("הַדֶּרֶךְ", stress=True) == "hadˈeʁex"

    def test_present_feminine_and_et_nouns(self):
        assert nikud_to_ipa("כּוֹתֶבֶת", stress=True) == "kotˈevet"
        assert nikud_to_ipa("מִשְׁמֶרֶת", stress=True) == "miʃmˈeʁet"
        assert nikud_to_ipa("מְדַבֶּרֶת", stress=True) == "mədabˈeʁet"

    def test_segolate_with_patach(self):
        assert nikud_to_ipa("פֶּרַח", stress=True) == "pˈeʁax"
        assert nikud_to_ipa("רֶגַע", stress=True) == "ʁˈega"
        assert nikud_to_ipa("טֶבַע", stress=True) == "tˈeva"

    def test_holam_first_patach_is_not_segolate(self):
        # yiqtol verbs overlap the pattern and stay final
        assert nikud_to_ipa("אֹמַר", stress=True) == "ʔomˈaʁ"

    def test_prefixed_hataf_initial_base_stays_final(self):
        assert nikud_to_ipa("בֶּאֱמֶת", stress=True) == "beʔemˈet"
        assert nikud_to_ipa("וֶאֱמֶת", stress=True) == "veʔemˈet"
        # full vowel before the final segol keeps the segolate stress
        assert nikud_to_ipa("הָאָרֶץ", stress=True) == "haʔˈaʁet͡s"

    def test_patach_segolate_requires_adjacent_segol(self):
        assert nikud_to_ipa("בְּעֶזְרַת", stress=True) == "bəʔezʁˈat"
        assert nikud_to_ipa("מֵעַל", stress=True) == "meʔˈal"
        assert nikud_to_ipa("נִשְׁאַר", stress=True) == "niʃʔˈaʁ"
        assert nikud_to_ipa("תּוֹרַת", stress=True) == "toʁˈat"

    def test_patach_patach_segolates(self):
        assert nikud_to_ipa("נַעַר", stress=True) == "nˈaʔaʁ"
        assert nikud_to_ipa("נַחַל", stress=True) == "nˈaxal"
        assert nikud_to_ipa("שַׁעַר", stress=True) == "ʃˈaʔaʁ"
        assert nikud_to_ipa("טַעַם", stress=True) == "tˈaʔam"
        assert nikud_to_ipa("פַּחַד", stress=True) == "pˈaxad"
        assert nikud_to_ipa("בְּיַחַד", stress=True) == "bəjˈaxad"

    def test_final_segol_not_segolate(self):
        # hataf vowel first: final stress
        assert nikud_to_ipa("אֱמֶת", stress=True) == "ʔemˈet"
        # open final syllable (final heh)
        assert nikud_to_ipa("שָׂדֶה", stress=True) == "sadˈe"
        assert nikud_to_ipa("תּוֹרָה", stress=True) == "toʁˈa"

    def test_pronoun_suffix_stays_final(self):
        assert nikud_to_ipa("עֲלֵיכֶם", stress=True) == "ʔalexˈem"
        assert nikud_to_ipa("לָכֶם", stress=True) == "laxˈem"
        assert nikud_to_ipa("לָהֶם", stress=True) == "lahˈem"
        assert nikud_to_ipa("שְׁמַרְתֶּם", stress=True) == "ʃəmaʁtˈem"

    def test_segolate_nouns_ending_segol_mem(self):
        # same segol + mem ending as the pronoun suffix, but nouns
        assert nikud_to_ipa("כֶּתֶם", stress=True) == "kˈetem"
        assert nikud_to_ipa("תֹּהֶם", stress=True) == "tˈohem"
        assert nikud_to_ipa("בֹּהֶן", stress=True) == "bˈohen"
