"""Phase 3.2A (Tier 2) offline tests: E2-1, E2-2, E2-3 in strangelang_translate."""

from __future__ import annotations

import random
import unicodedata

import pytest

from strangelang_translate.models.lexicon import Lexeme
from strangelang_translate.models.morphosyntax import affix_conditioning_matches
from strangelang_translate.models.phonology import (
    IPASegmenter,
    PhonologyConfig,
    ProsodyConfig,
    RegisterComplex,
    ToneSandhiRule,
    WordGenConfig,
    get_feature_engine,
)
from strangelang_translate.models.segment import (
    CANONICAL_TONES,
    EXTENDED_TONE_TO_DIACRITIC,
    GLOBAL_FALL_CHAR,
    GLOBAL_RISE_CHAR,
    UPSTEP_CHAR,
    parse_segment,
)
from strangelang_translate.models.state import LanguageMetadata, LanguageState
from strangelang_translate.runtime.sound_eval import (
    SoundRuleSyntaxError,
    apply_phrase_tone_sandhi,
    apply_simultaneous_sound_rules,
    apply_sound_rule_to_phones,
    apply_tone_sandhi,
    compute_metrical_stress,
    parse_sound_rule,
)
from strangelang_translate.runtime.word_gen import (
    apply_register_complex,
    partition_consonant_harmony,
    partition_vowel_harmony,
    synthesise_word_phones,
)
from strangelang_translate.translation.generator import ConlangGenerator
from strangelang_translate.translation.ir import SentenceIR, TokenIR


def test_e2_1_extended_suprasegmentals_and_diacritics():
    eng = get_feature_engine()

    # Upstep, half-long, extra-short, global rise/fall
    seg_up = parse_segment(f"a{UPSTEP_CHAR}")
    assert seg_up.upstep is True
    assert UPSTEP_CHAR in seg_up.canonical_str(include_prosody=True)
    assert eng.matches(f"a{UPSTEP_CHAR}", {"upstep": True})
    assert eng.apply_features("a", {"upstep": True}) == f"a{UPSTEP_CHAR}"

    seg_hl = parse_segment("aˑ")
    assert seg_hl.length == "half_long"
    assert eng.matches("aˑ", {"half_long": True})

    seg_xs = parse_segment("a\u0306")
    assert seg_xs.length == "extra_short"
    assert seg_xs.tone is None
    assert eng.matches("a\u0306", {"extra_short": True})

    # Global intonation arrows do not break IPA segmentation
    assert IPASegmenter.segment(f"ma{GLOBAL_RISE_CHAR} pa{GLOBAL_FALL_CHAR}") == ["m", "a", "p", "a"]

    # Contour pre-gesture + release modifiers + all 31 Official IPA diacritics survive AST round-trip
    for sym in (
        "ᵐb", "ⁿd", "ᵑɡ", "ᵖm", "ᵗn", "tˡ", "dⁿ", "tˢ",
        "t̪", "t̺", "t̻", "t̼", "a̹", "a̜", "a̟", "a̠", "ä", "a̽",
        "n̩", "ɪ̯", "a̤", "a̰", "l̴", "e̝", "e̞", "e̘", "e̙", "ã", "t̚",
        "tʰ", "kʼ", "tʲ", "kʷ", "kˠ", "tˤ", "a˞", "n̥", "s̬",
    ):
        s = parse_segment(sym)
        emitted = s.canonical_str(include_prosody=True)
        assert emitted, f"Empty canonical_str for {sym}"
        assert parse_segment(emitted).base_str == s.base_str


def test_e2_1_four_level_tones_distinct_chao_and_orthography_roundtrip():
    eng = get_feature_engine()
    assert "HM" in CANONICAL_TONES and "LM" in CANONICAL_TONES
    assert eng.extract_tone("a˥") == "H"
    assert eng.extract_tone("a˦") == "HM"
    assert eng.extract_tone("a˧") == "M"
    assert eng.extract_tone("a˨") == "LM"
    assert eng.extract_tone("a˩") == "L"

    # Official 4/5-level diacritic scale when HM/LM is in inventory
    ph = PhonologyConfig(
        vowels=["a", "i", "u"],
        consonants=["m", "p", "t"],
        prosody=ProsodyConfig(
            system="tone",
            tones=["H", "HM", "LM", "L"],
            ipa_tone_style="diacritics",
            orthography_marking="diacritics",
        ),
    )
    for code, chao in (("H", "˥"), ("HM", "˦"), ("LM", "˨"), ("L", "˩")):
        ipa_tok = f"a{chao}"
        fmt = ph.format_ipa(["m", ipa_tok])
        expected_diac = unicodedata.normalize("NFC", "a" + EXTENDED_TONE_TO_DIACRITIC[code])
        assert fmt == f"m{expected_diac}"
        surf = ph.ipa_to_orthography(["m", ipa_tok])
        cands = ph.orthography_to_ipa_candidates(surf)
        assert any(eng.extract_tone(c[1]) == code for c in cands if len(c) == 2), (
            f"Round-trip failed for {code}: surf={surf}, cands={cands}"
        )


def test_e2_1_moraic_tbu_register_complex_and_tone_sandhi():
    eng = get_feature_engine()

    # Moraic TBU: open CV syllables only get level tones
    ph_mora = PhonologyConfig(
        vowels=["a", "i", "u"],
        consonants=["p", "t", "k", "m", "n"],
        prosody=ProsodyConfig(system="tone", tones=["H", "L", "LH", "HL"], tbu="mora"),
        word_gen=WordGenConfig(seed=7, max_syllables=1),
        phonotactics={"max_onset": 1, "max_coda": 0},
    )
    rng = random.Random(123)
    for _ in range(30):
        word, _ = synthesise_word_phones(ph_mora, rng, target_syllables=1, engine=eng)
        vowels = [p for p in word if eng.matches(p, {"syl": True})]
        for v in vowels:
            t = eng.extract_tone(v)
            assert t in {"H", "L", None}, f"Contour tone assigned to monomoraic CV: {v}"

    # Register complex bundles phonation + pitch + vowel shift
    rc = RegisterComplex(name="breathy_low", phonation="breathy", pitch="L", vowel_shift="lowered")
    out_p = apply_register_complex("a", rc, eng)
    assert eng.matches(out_p, {"breathy": True, "low_tone": True, "lowered": True})

    # Word-domain tone sandhi: L + L -> H + L
    w_rules = [ToneSandhiRule(target_tone="L", replacement_tone="H", right_tone="L", domain="word")]
    assert apply_tone_sandhi(["m", "a˩", "p", "a˩"], w_rules, eng, domain="word") == ["m", "a˥", "p", "a˩"]

    # Phrase-domain tone sandhi (Mandarin T3+T3 -> T2+T3 across words)
    p_rules = [ToneSandhiRule(target_tone="HLH", replacement_tone="LH", right_tone="HLH", domain="phrase")]
    res = apply_phrase_tone_sandhi([["n", "i˨˩˦"], ["x", "a˨˩˦"]], p_rules, eng)
    assert eng.extract_tone(res[0][1]) == "LH"
    assert eng.extract_tone(res[1][1]) == "HLH"

    # End-to-end phrase tone sandhi inside ConlangGenerator
    st = LanguageState(
        metadata=LanguageMetadata(node_id="mand", name="Mandarin-like"),
        phonology=PhonologyConfig(
            vowels=["a", "i", "u"],
            consonants=["m", "n", "p", "t", "s"],
            prosody=ProsodyConfig(system="tone", tones=["H", "LH", "HLH"], tone_sandhi_rules=p_rules),
        ),
        lexicon={
            "ni": Lexeme(lexeme_id="ni", ipa=["n", "i˨˩˦"], pos="PRON", concepts=["you|PRON"]),
            "see": Lexeme(lexeme_id="see", ipa=["s", "a˨˩˦"], pos="VERB", concepts=["see|VERB"]),
        },
    )
    ir = SentenceIR(
        tokens=[
            TokenIR(token_id=0, lemma="you", concept_id="you|PRON", pos="PRON", dep_rel="nsubj", head_id=1),
            TokenIR(token_id=1, lemma="see", concept_id="see|VERB", pos="VERB", dep_rel="ROOT", head_id=-1),
        ]
    )
    gen_out = ConlangGenerator().generate(ir, st, oov_mode="flag", disambiguation_mode="auto")
    assert "˧˥" in gen_out.ipa and "˨˩˦" in gen_out.ipa


def test_e2_2_extended_vowel_and_consonant_harmony():
    eng = get_feature_engine()

    # Height, nasal, pharyngeal vowel harmony partitions
    hi, lo, neut_h = partition_vowel_harmony(["i", "u", "e", "o", "a"], "height", eng)
    assert set(hi) == {"i", "u"} and set(lo) == {"e", "o"} and "a" in neut_h

    nas_v, oral_v, _ = partition_vowel_harmony(["a", "a\u0303", "i", "i\u0303"], "nasal", eng)
    assert set(nas_v) == {"a\u0303", "i\u0303"} and set(oral_v) == {"a", "i"}

    ph_v, pl_v, neut_p = partition_vowel_harmony(["i", "e", "ɑ", "ɔ", "ə"], "pharyngeal", eng)
    assert {"ɑ", "ɔ"} <= set(ph_v) and {"i", "e"} <= set(pl_v) and "ə" in neut_p

    # Consonant harmony partitions
    ant_s, post_s, neut_s = partition_consonant_harmony(["s", "z", "ʃ", "ʒ", "p", "t"], "sibilant", eng)
    assert set(ant_s) == {"s", "z"} and set(post_s) == {"ʃ", "ʒ"} and {"p", "t"} <= set(neut_s)

    lat_l, rho_l, _ = partition_consonant_harmony(["l", "r", "m"], "liquid", eng)
    assert lat_l == ["l"] and rho_l == ["r"]

    # Directionality (progressive vs regressive) & transparent vs opaque neutral vowels
    assert affix_conditioning_matches("harmony:front:transparent", ["i", "t", "o"], eng) is False
    assert affix_conditioning_matches("harmony:back:transparent", ["i", "t", "o"], eng) is True
    assert affix_conditioning_matches("harmony:back:opaque", ["o", "t", "i"], eng) is False
    assert affix_conditioning_matches("harmony:front:opaque", ["o", "t", "i"], eng) is True
    assert affix_conditioning_matches("harmony:front:regressive", ["y", "t", "o"], eng) is True
    assert affix_conditioning_matches("harmony:back:regressive", ["y", "t", "o"], eng) is False

    # Consonant harmony conditioning
    assert affix_conditioning_matches("harmony:sibilant_ant", ["s", "a", "t"], eng) is True
    assert affix_conditioning_matches("harmony:sibilant_post", ["s", "a", "t"], eng) is False
    assert affix_conditioning_matches("harmony:sibilant_post", ["ʃ", "a", "t"], eng) is True
    assert affix_conditioning_matches("harmony:laryngeal_marked", ["kʼ", "a"], eng) is True
    assert affix_conditioning_matches("harmony:velar", ["k", "a"], eng) is True
    assert affix_conditioning_matches("harmony:uvular", ["q", "a"], eng) is True

    # Word synthesis with sibilant harmony never mixes s and ʃ in one word
    ph_sib = PhonologyConfig(
        vowels=["a", "i"],
        consonants=["s", "ʃ", "t", "k"],
        word_gen=WordGenConfig(seed=11, consonant_harmony="sibilant", min_syllables=3, max_syllables=3),
    )
    rng = random.Random(11)
    for _ in range(20):
        w, _ = synthesise_word_phones(ph_sib, rng, target_syllables=3, engine=eng)
        assert not ("s" in w and "ʃ" in w), f"Sibilant harmony violated in {w}"


def test_e2_2_rhythmic_feet_and_extrametricality():
    eng = get_feature_engine()
    # 4 light syllables: p a t a k a m a (vowels at 1, 3, 5, 7)
    phones = ["p", "a", "t", "a", "k", "a", "m", "a"]

    # Trochaic L->R, rightmost foot primary: (ˈpata)(ˌkama) -> prim={5}, sec={1}
    prim, sec = compute_metrical_stress(
        phones, "penultimate", eng, foot_type="trochaic", foot_direction="left_to_right"
    )
    assert prim == {5} and sec == {1}

    # Trochaic L->R, initial primary: (ˈpata)(ˌkama) -> prim={1}, sec={5}
    prim_i, sec_i = compute_metrical_stress(
        phones, "initial", eng, foot_type="trochaic", foot_direction="left_to_right"
    )
    assert prim_i == {1} and sec_i == {5}

    # Iambic L->R, initial primary: (paˈta)(kaˌma) -> prim={3}, sec={7}
    prim_ia, sec_ia = compute_metrical_stress(
        phones, "initial", eng, foot_type="iambic", foot_direction="left_to_right"
    )
    assert prim_ia == {3} and sec_ia == {7}

    # Final extrametricality on 3-syllable word p a t a k a -> visible [1, 3] -> penult = 1
    p3 = ["p", "a", "t", "a", "k", "a"]
    prim_ex, _ = compute_metrical_stress(p3, "ultimate", eng, extrametrical_edge="final")
    assert prim_ex == {3}

    # Moraic heavy foot: p a t aː k a -> (p a)(t aː)(k a) -> heavy syllable stays solo foot
    pm = ["p", "a", "t", "aː", "k", "a"]
    prim_m, sec_m = compute_metrical_stress(
        pm, "initial", eng, foot_type="trochaic", foot_direction="left_to_right", foot_moraic=True
    )
    assert prim_m == {1} and 3 in sec_m

    # Sound rule matching [+secondary_stress]
    r_sec = parse_sound_rule("sound V[+secondary_stress] -> e")
    out_sec = apply_sound_rule_to_phones(
        phones, r_sec, stress_rule="initial", engine=eng,
        foot_type="trochaic", foot_direction="left_to_right",
    )
    assert out_sec[5] == "e" and out_sec[1] == "a"


def test_e2_3_captures_metathesis_alpha_exceptions_and_simultaneous():
    eng = get_feature_engine()

    # Metathesis with implicit positional captures
    r_meta = parse_sound_rule("sound r a -> $2 $1")
    assert apply_sound_rule_to_phones(["p", "r", "a", "t"], r_meta, engine=eng) == ["p", "a", "r", "t"]

    # Metathesis with explicit typed captures
    r_meta2 = parse_sound_rule("sound $1:[+liquid] $2:V -> $2 $1 / C _ C")
    assert apply_sound_rule_to_phones(["k", "r", "o", "p"], r_meta2, engine=eng) == ["k", "o", "r", "p"]

    # Degemination & gemination
    r_degem = parse_sound_rule("sound $1 $1 -> $1")
    assert apply_sound_rule_to_phones(["a", "t", "t", "a"], r_degem, engine=eng) == ["a", "t", "a"]
    r_gem = parse_sound_rule("sound C -> $1 $1 / V _ V")
    assert apply_sound_rule_to_phones(["a", "t", "a"], r_gem, engine=eng) == ["a", "t", "t", "a"]

    # Compensatory lengthening
    r_cl = parse_sound_rule("sound V C -> $1[+long] / _ #")
    assert apply_sound_rule_to_phones(["k", "a", "t"], r_cl, engine=eng) == ["k", "aː"]

    # B1-8 trap MUST still fail (literal + bare feature bracket without $N)
    with pytest.raises(SoundRuleSyntaxError):
        parse_sound_rule("sound a -> e [+long]")

    # Alpha feature agreement: voicing assimilation (apda -> abda)
    r_alpha = parse_sound_rule("sound [+stop] -> [αvoi] / _ [+stop, αvoi]")
    assert apply_sound_rule_to_phones(["a", "p", "d", "a"], r_alpha, engine=eng) == ["a", "b", "d", "a"]
    assert apply_sound_rule_to_phones(["a", "b", "t", "a"], r_alpha, engine=eng) == ["a", "p", "t", "a"]

    # Dahl's-law dissimilation with negated alpha (-αvoi)
    r_dahl = parse_sound_rule("sound [+stop] -> [-αvoi] / _ V [+stop, αvoi]")
    assert apply_sound_rule_to_phones(["k", "a", "t", "a"], r_dahl, engine=eng) == ["ɡ", "a", "t", "a"]

    # Exception clause (//): palatalise k before i/e EXCEPT after s
    r_exc = parse_sound_rule("sound k -> t͡ʃ / _ [i, e] // s _")
    assert apply_sound_rule_to_phones(["k", "i"], r_exc, engine=eng) == ["t͡ʃ", "i"]
    assert apply_sound_rule_to_phones(["s", "k", "i"], r_exc, engine=eng) == ["s", "k", "i"]

    # Exception clause without main environment
    r_exc2 = parse_sound_rule("sound a -> o // _ #")
    assert apply_sound_rule_to_phones(["k", "a", "t", "a"], r_exc2, engine=eng) == ["k", "o", "t", "a"]

    # Simultaneous chain shift: a->e and e->i on /pate/ yields /peti/ (NOT /piti/)
    r1 = parse_sound_rule("sound a -> e")
    r2 = parse_sound_rule("sound e -> i")
    assert apply_simultaneous_sound_rules(["p", "a", "t", "e"], [r1, r2], engine=eng) == ["p", "e", "t", "i"]
