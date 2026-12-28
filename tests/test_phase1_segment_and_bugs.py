"""Targeted regression tests for Phase 1 foundations (F1-1, F1-2) and bug fixes (B1-*, B2-*)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from strangelang_translate.models.lexicon import Lexeme
from strangelang_translate.models.morphosyntax import AffixRule, MorphParadigm, SyntaxProfile
from strangelang_translate.models.phonology import (
    IPASegmenter,
    OrthographyRule,
    PhonologyConfig,
    PhonotacticsProfile,
    ProsodyConfig,
    WordNormalisationConfig,
    get_feature_engine,
)
from strangelang_translate.models.segment import parse_segment
from strangelang_translate.models.state import LanguageMetadata, LanguageState
from strangelang_translate.orthography.adaptive import detect_rule_collisions, resolve_orthography
from strangelang_translate.runtime.oov_eval import apply_word_normalisation
from strangelang_translate.runtime.sound_eval import (
    SoundRuleSyntaxError,
    apply_sound_rule_to_phones,
    parse_sound_rule,
    syllabify_phones,
)
from strangelang_translate.translation.analyser import ConlangAnalyser, ReverseIndex
from strangelang_translate.translation.ir import SentenceIR, TokenIR
from strangelang_translate.translation.realiser import EnglishRealiser


def test_canonical_ipa_table_and_feature_geometry() -> None:
    path = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "strangelang_translate"
        / "data"
        / "ipa_features.json"
    )
    segs = json.loads(path.read_text(encoding="utf-8"))["segments"]
    # 127 canonical IPA 2020 segments + 44 Phase 4 Tier 3 ExtIPA (17) & Para-IPA (27) segments
    assert len(segs) == 171
    assert "g" not in segs and "ɡ" in segs
    assert "g͡b" not in segs and "ɡ͡b" in segs
    assert segs["ʁ"]["rhotic"] is False
    assert segs["ʍ"]["son"] is False
    assert segs["f"]["labiodental"] is True and segs["β"]["bilabial"] is True
    assert segs["ɪ"]["near_high"] is True and segs["æ"]["near_low"] is True
    assert segs["i"]["atr"] is True and segs["ɪ"]["atr"] is False

    eng = get_feature_engine()
    assert eng.get_features("ɡ͡b")["velar"] is True
    assert eng.get_features("ɡ͡b")["bilabial"] is True
    assert eng.get_features("ɡ͡b")["voi"] is True
    assert eng.apply_features("b", {"fricative": True}) == "β"
    assert eng.apply_features("ɢ", {"fricative": True}) == "ʁ"


def test_b1_1_aspiration_and_b1_5_devoiced_clearing() -> None:
    eng = get_feature_engine()
    rule = parse_sound_rule("sound [+stop, -voice] -> [+aspirated]")
    assert apply_sound_rule_to_phones(["p", "t", "k"], rule, engine=eng) == ["pʰ", "tʰ", "kʰ"]
    assert eng.apply_features("n\u0325", {"voi": True}) == "n"
    assert eng.compose_phone("p", {"sg": True, "stress": True}, "\u02c8") == "ˈpʰ"


def test_b1_2_strict_modifier_matching_and_b1_3_prosody_preservation() -> None:
    eng = get_feature_engine()
    r_kw = parse_sound_rule("sound kʷ -> p")
    assert apply_sound_rule_to_phones(["k", "kʷ", "kʲ", "kʼ"], r_kw, engine=eng) == [
        "k",
        "p",
        "kʲ",
        "kʼ",
    ]
    r_set = parse_sound_rule("sound [pʰ, tʰ] -> f")
    assert apply_sound_rule_to_phones(["p", "t", "pʰ", "tʰ"], r_set, engine=eng) == [
        "p",
        "t",
        "f",
        "f",
    ]
    r_vow = parse_sound_rule("sound a -> e")
    assert apply_sound_rule_to_phones(["a", "aː", "ã", "a˥", "ˈa"], r_vow, engine=eng) == [
        "e",
        "eː",
        "ẽ",
        "e˥",
        "ˈe",
    ]
    # Explicit length on LHS shortens vowel
    r_len = parse_sound_rule("sound aː -> a")
    assert apply_sound_rule_to_phones(["a", "aː"], r_len, engine=eng) == ["a", "a"]


def test_b1_4_oov_stress_override_preserves_aspiration() -> None:
    state = LanguageState(
        metadata=LanguageMetadata(node_id="t", name="T"),
        phonology=PhonologyConfig(vowels=["a", "i"], consonants=["p", "pʰ"]),
    )
    cfg = WordNormalisationConfig(stress_override="initial")
    out, _ = apply_word_normalisation(["ˈpʰ", "a", "p", "i"], state, cfg)
    assert out == ["pʰ", "ˈa", "p", "i"]


def test_b1_6_b2_2_segmenter_tiebars_pregestures_releases_and_b1_11_diphthongs() -> None:
    eng = get_feature_engine()
    assert IPASegmenter.segment("t̪͡s̪") == ["t̪͡s̪"]
    assert parse_segment("t̪͡s̪").canonical_str() == "t̪͡s̪"
    assert eng.get_features("t̪͡s̪")["dental"] is True
    assert IPASegmenter.segment("ⁿd") == ["ⁿd"]
    assert IPASegmenter.segment("tˡ") == ["tˡ"]
    assert IPASegmenter.segment("a͡ɪ") == ["a͡ɪ"]
    assert IPASegmenter.segment("paɪ̯k") == ["p", "aɪ̯", "k"]

    # Core + all 18 extended Official IPA 2020 diacritics preserve base features AND expose booleans (B1-7, B2-3)
    for tok, feat_key in [
        ("t̪", "dental"),
        ("a̤", "breathy"),
        ("a̰", "creaky"),
        ("n̩", "syl"),
        ("tˤ", "pharyngealised"),
        ("kˠ", "velarised"),
        ("a̘", "atr"),
        ("a̙", "rtr"),
        ("a̟", "advanced"),
        ("a̠", "retracted"),
        ("ä", "centralised"),
        ("a̽", "mid_centralised"),
        ("o̹", "more_rounded"),
        ("o̜", "less_rounded"),
        ("e̝", "raised"),
        ("e̞", "lowered"),
        ("t̺", "apical"),
        ("t̻", "laminal"),
        ("t̼", "linguolabial"),
        ("t̚", "unreleased"),
        ("a˞", "rhoticised"),
        ("l̴", "velarised"),
    ]:
        feats = eng.get_features(tok)
        assert feats[feat_key] is True, f"Expected {feat_key}=True for {tok}"
        assert feats["cons"] or feats["syl"], f"Base features zeroed for {tok}"

    # Diphthong syllabification under all 3 encodings (B1-11)
    assert len(syllabify_phones(["p", "a", "ɪ̯", "k"], eng).nucleus_indices) == 2
    assert syllabify_phones(["p", "a", "ɪ̯", "k"], eng).coda_indices == frozenset({3})
    assert syllabify_phones(["p", "a͡ɪ", "k"], eng).nucleus_indices == frozenset({1})
    assert syllabify_phones(["p", "aɪ̯", "k"], eng).nucleus_indices == frozenset({1})


def test_b1_8_sound_rule_spe_syntax() -> None:
    eng = get_feature_engine()
    r_v = parse_sound_rule("sound V[+stress] -> [+long]")
    assert apply_sound_rule_to_phones(["ˈa", "a"], r_v, stress_rule="lexical", engine=eng) == [
        "ˈaː",
        "a",
    ]
    r_sl = parse_sound_rule("sound /p/ -> /f/")
    assert apply_sound_rule_to_phones(["p", "a"], r_sl, engine=eng) == ["f", "a"]
    r_set = parse_sound_rule("sound [ptk] -> 0 / _ #")
    assert apply_sound_rule_to_phones(["a", "t"], r_set, engine=eng) == ["a"]
    with pytest.raises(SoundRuleSyntaxError):
        parse_sound_rule("sound a -> e [+long]")
    with pytest.raises(SoundRuleSyntaxError):
        parse_sound_rule("sound a -> [+onset]")


def test_b2_1_tone_lhl_hlh_extrashort_and_syllabic_nasal() -> None:
    eng = get_feature_engine()
    # LHL = peaking (rising-falling ˧˦˧ / ◌᷈); HLH = dipping (falling-rising ˨˩˦ / ◌᷉)
    assert eng.extract_tone("a˧˦˧") == "LHL"
    assert eng.extract_tone("a\u1dc8") == "LHL"
    assert eng.get_features("a\u1dc8")["peaking_tone"] is True
    assert eng.extract_tone("a˨˩˦") == "HLH"
    assert eng.extract_tone("a\u1dc9") == "HLH"
    assert eng.get_features("a\u1dc9")["dipping_tone"] is True
    # Extra-short breve U+0306 is NOT a tone!
    assert eng.extract_tone("a\u0306") is None
    assert eng.get_features("a\u0306")["extra_short"] is True
    # Syllabic/sonorant nasal carries tone; obstruents č/ś do not
    assert eng.extract_tone("n\u0301") == "H"
    assert eng.extract_tone("č") is None
    assert eng.extract_tone("ś") is None


def test_b1_10_b1_12_to_b1_18_orthography_fixes() -> None:
    # B1-10: pitch accent class 2 in accent_mark mode must not emit ˈ̂
    pa_cfg = PhonologyConfig(
        vowels=["a", "e", "i", "o", "u"],
        consonants=["p", "t", "k"],
        prosody=ProsodyConfig(
            system="pitch_accent",
            accent_classes=["1", "2"],
            ipa_accent_style="accent_mark",
        ),
    )
    ipa_out = pa_cfg.format_ipa(["p", "a", "t", "a"], accent="2")
    assert "\u02c8\u0302" not in ipa_out

    # B1-12: single canonical ordering across segment, strip, and adaptive map
    s1 = parse_segment("kʰʷ").canonical_str(include_prosody=False)
    s2 = parse_segment("kʷʰ").canonical_str(include_prosody=False)
    assert s1 == s2 == "kʷʰ"

    # B1-13: geminate doubling runs before secondary suffixes; stacked modifiers don't collide
    stack_cfg = PhonologyConfig(
        vowels=["a", "i"],
        consonants=["k", "kʷ", "kʰ", "kʷʰ", "kʷː", "t", "tʲ", "tʲː"],
        orthography_style="readable",
    )
    pm = resolve_orthography(stack_cfg).phoneme_map
    assert pm["kʷː"] == "kkw"
    assert pm["tʲː"] == "tty"
    assert len(set(pm.values())) == len(pm)

    # B1-15: pitch_accent + readable + hiatus must NOT lose accent mark to macron
    pa_hiatus = PhonologyConfig(
        vowels=["a", "aː", "e", "i", "o", "u"],
        consonants=["p", "t"],
        phonotactics=PhonotacticsProfile(allow_vowel_hiatus=True),
        prosody=ProsodyConfig(system="pitch_accent", orthography_marking="diacritics"),
        orthography_style="readable",
    )
    res_pa = resolve_orthography(pa_hiatus)
    assert res_pa.feature_strategies.get("vowel_length") != "macron"
    surf_pa = pa_hiatus.ipa_to_orthography(["p", "aː", "t", "a"], accent="1")
    assert "ā" not in surf_pa and "á" in surf_pa

    # B1-16: devoiced sonorants don't collapse onto voiced
    dev_cfg = PhonologyConfig(vowels=["a"], consonants=["n", "n\u0325"])
    assert dev_cfg.ipa_to_orthography(["n\u0325", "a"]) != dev_cfg.ipa_to_orthography(["n", "a"])

    # B1-17: multi-phone custom rule collision detection
    coll_cfg = PhonologyConfig(
        vowels=["a", "i"],
        consonants=["j"],
        phonotactics=PhonotacticsProfile(allow_vowel_hiatus=True),
    )
    errs = detect_rule_collisions(
        OrthographyRule(ipa_pattern=["a", "i"], grapheme="ay"), coll_cfg
    )
    assert errs

    # B1-17: ejective ' vs /ʔ/ -> "'"
    ej_cfg = PhonologyConfig(
        vowels=["a"],
        consonants=["k", "kʼ", "ʔ"],
        orthography_rules=[OrthographyRule(ipa_pattern=["ʔ"], grapheme="'")],
    )
    ej_pm = resolve_orthography(ej_cfg).phoneme_map
    assert ej_pm["kʼ"] != "k'"

    # B1-18: reverse lookup handles numbers & combined ã́
    tone_num_cfg = PhonologyConfig(
        vowels=["a", "ã"],
        consonants=["m"],
        prosody=ProsodyConfig(system="tone", tones=["H", "L"], orthography_marking="numbers"),
    )
    assert tone_num_cfg.orthography_to_ipa_candidates("ma1") == [["m", "a˥"]]
    tone_diac_cfg = PhonologyConfig(
        vowels=["a", "ã"],
        consonants=["m"],
        prosody=ProsodyConfig(system="tone", tones=["H", "L"], orthography_marking="diacritics"),
        orthography_style="diacritic_compact",
    )
    cand_nas = tone_diac_cfg.orthography_to_ipa_candidates("ã́")[0]
    assert get_feature_engine().extract_tone(cand_nas[0]) == "H"
    assert get_feature_engine().get_features(cand_nas[0])["nasalised"] is True


def test_b1_22_to_b1_26_translation_and_realiser_fixes() -> None:
    # B1-24: realiser supports Prog, Prf, acomp, nummod, Dual pluralisation, and ? inversion
    realiser = EnglishRealiser()
    ir_prog = SentenceIR(
        raw_text="The dog is running.",
        root_id=1,
        tokens=[
            TokenIR(token_id=0, concept_id="dog|NOUN", source_span="dog", pos="NOUN", head_id=1, dep_rel="nsubj", features={"Number": "Dual", "Definiteness": "Def"}),
            TokenIR(token_id=1, concept_id="run|VERB", source_span="running", pos="VERB", head_id=-1, dep_rel="root", features={"Tense": "Pres", "Aspect": "Prog", "Person": "3", "Number": "Plur"}),
        ],
    )
    assert realiser.realise(ir_prog).text == "The two dogs are running."

    ir_q = SentenceIR(
        raw_text="Does the dog see the cat?",
        punctuation="?",
        root_id=1,
        tokens=[
            TokenIR(token_id=0, concept_id="dog|NOUN", source_span="dog", pos="NOUN", head_id=1, dep_rel="nsubj", features={"Number": "Sing", "Definiteness": "Def"}),
            TokenIR(token_id=1, concept_id="see|VERB", source_span="see", pos="VERB", head_id=-1, dep_rel="root", features={"Tense": "Pres", "Person": "3", "Number": "Sing"}),
            TokenIR(token_id=2, concept_id="cat|NOUN", source_span="cat", pos="NOUN", head_id=1, dep_rel="obj", features={"Number": "Sing", "Definiteness": "Def"}),
        ],
    )
    assert realiser.realise(ir_q).text == "Does the dog see the cat?"

    ir_comp = SentenceIR(
        raw_text="The dog is big.",
        root_id=1,
        tokens=[
            TokenIR(token_id=0, concept_id="dog|NOUN", source_span="dog", pos="NOUN", head_id=1, dep_rel="nsubj", features={"Number": "Sing", "Definiteness": "Def"}),
            TokenIR(token_id=1, concept_id="be|VERB", source_span="is", pos="VERB", head_id=-1, dep_rel="root", features={"Tense": "Pres", "Person": "3", "Number": "Sing"}),
            TokenIR(token_id=2, concept_id="big|ADJ", source_span="big", pos="ADJ", head_id=1, dep_rel="acomp"),
        ],
    )
    assert realiser.realise(ir_comp).text == "The dog is big."

    # B1-26: analyser OOV fallback strips prefixes and infixes as well as suffixes
    state = LanguageState(
        metadata=LanguageMetadata(node_id="pf", name="PF"),
        phonology=PhonologyConfig(vowels=["a", "i", "u"], consonants=["p", "t", "k", "m", "n", "s", "l"]),
        paradigms={
            "p_v": MorphParadigm(
                paradigm_id="p_v",
                pos="VERB",
                inflection_class="default",
                affixes=[
                    AffixRule(rule_id="pref_pl", position="prefix", slot=1, ipa=["k", "a"], features={"Number": "Plur"}),
                    AffixRule(rule_id="inf_prf", position="infix", slot=2, infix_anchor="after_onset", ipa=["u", "m"], features={"Aspect": "Prf"}),
                ],
            )
        },
        syntax=SyntaxProfile(),
    )
    ridx = ReverseIndex.build(state)
    analyser = ConlangAnalyser()
    res_pref = analyser.analyse("kapala.", state, reverse_index=ridx)
    assert res_pref.ir.tokens[0].features.get("Number") == "Plur"
    res_inf = analyser.analyse("tumala.", state, reverse_index=ridx)
    assert res_inf.ir.tokens[0].features.get("Aspect") == "Prf"
