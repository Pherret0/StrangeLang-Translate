"""Regression tests for the v0.4.0 pre-release comprehensive audit (translate/ repo)."""

from __future__ import annotations

import unicodedata

from strangelang_translate.models.extipa_voqs import parse_extipa_transcription
from strangelang_translate.models.lexicon import Lexeme
from strangelang_translate.models.morphosyntax import AffixRule, CliticRule, MorphParadigm, SyntaxProfile
from strangelang_translate.models.phonology import (
    PhonologyConfig,
    PhonotacticsProfile,
    WordGenConfig,
    compose_click_segment,
    get_feature_engine,
    IPASegmenter,
)
from strangelang_translate.models.state import LanguageMetadata, LanguageState
from strangelang_translate.models.stem_mutations import build_preset_stem_mutation
from strangelang_translate.runtime.sound_eval import (
    apply_sound_rule_to_phones,
    compute_metrical_stress,
    parse_sound_rules,
)
from strangelang_translate.translation.analyser import ConlangAnalyser, ReverseIndex
from strangelang_translate.translation.generator import ConlangGenerator
from strangelang_translate.translation.ir import SentenceIR, TokenIR
from strangelang_translate.translation.mwe import MWENormaliser
from strangelang_translate.translation.numerals import compose_numeral_value
from strangelang_translate.translation.parsers.base import RawUDParse, RawUDToken
from strangelang_translate.translation.realiser import EnglishRealiser


def test_overlong_vowel_roundtrip_and_orthography() -> None:
    eng = get_feature_engine()
    assert eng.compose_phone(*eng.split_phone("aːː")) == "aːː"

    cfg = PhonologyConfig(vowels=["a", "aː", "aːː", "i", "u"], consonants=["p", "t", "k"])
    pm = cfg.resolve_orthography().phoneme_map
    assert pm["a"] != pm["aː"]
    assert pm["aː"] != pm["aːː"]
    assert pm["a"] != pm["aːː"]


def test_click_accompaniment_features_and_affricated_segmentation() -> None:
    eng = get_feature_engine()
    for acc in ("voiced", "nasal", "breathy", "uvular_vl", "uvular_vd", "affricated"):
        sym = compose_click_segment("ǃ", acc)
        assert eng.get_features(sym)["click"] is True, f"click=False for {acc}: {sym!r}"
    aff = compose_click_segment("ǃ", "affricated")
    assert IPASegmenter.segment(aff) == [aff]


def test_onset_weight_forwarded_in_sound_rule() -> None:
    eng = get_feature_engine()
    pt = PhonotacticsProfile(onset_weight="voiceless_heavy")
    phones = ["b", "a", "p", "a"]
    stressed, _ = compute_metrical_stress(phones, "weight_sensitive", eng, phonotactics=pt)
    assert stressed == {3}
    rule = parse_sound_rules("sound [+syl, +stress] -> [+long]")[0]
    out = apply_sound_rule_to_phones(phones, rule, "weight_sensitive", eng, phonotactics=pt)
    assert out == ["b", "a", "p", "aː"]


def test_voqs_degree_and_indeterminate_symbols() -> None:
    parsed_v1 = parse_extipa_transcription("{V! p a V!}")
    assert any(sp.kind == "voqs" and sp.quality == "V!" for sp in parsed_v1.spans)
    assert parsed_v1.clean_segments == ["p", "a"]

    parsed_v2 = parse_extipa_transcription("{L̝2 p a L̝2}")
    assert any(sp.kind == "voqs" and sp.quality == "L̝2" for sp in parsed_v2.spans)
    assert parsed_v2.clean_segments == ["p", "a"]

    parsed_ind = parse_extipa_transcription("p Ⓟ Ⓕ Ⓝ Ⓡ a")
    assert parsed_ind.clean_segments == ["p", "a"]
    assert sum(1 for sp in parsed_ind.spans if sp.kind == "indeterminate") == 4


def test_mwe_auxiliary_tense_propagation() -> None:
    mwe = MWENormaliser()
    cases = [
        ("He has seen.", "has", "have", "VBZ", "Pres", "aux", "seen", "see", "VBN", {"Tense": "Pres", "Aspect": "Prf"}),
        ("He had seen.", "had", "have", "VBD", "Past", "aux", "seen", "see", "VBN", {"Tense": "Past", "Aspect": "Prf"}),
        ("He is seen.", "is", "be", "VBZ", "Pres", "aux:pass", "seen", "see", "VBN", {"Tense": "Pres", "Voice": "Pass"}),
        ("He was seen.", "was", "be", "VBD", "Past", "aux:pass", "seen", "see", "VBN", {"Tense": "Past", "Voice": "Pass"}),
        ("He is running.", "is", "be", "VBZ", "Pres", "aux", "running", "run", "VBG", {"Tense": "Pres", "Aspect": "Prog"}),
        ("He was running.", "was", "be", "VBD", "Past", "aux", "running", "run", "VBG", {"Tense": "Past", "Aspect": "Prog"}),
    ]
    for raw, aux_tx, aux_lem, aux_tag, aux_t, aux_dep, v_tx, v_lem, v_tag, expected in cases:
        parse = RawUDParse(
            raw_text=raw,
            tokens=[
                RawUDToken(token_id=0, text="He", lemma="he", upos="PRON", dep_rel="nsubj", head_id=2, features={"Person": "3", "Number": "Sing"}),
                RawUDToken(token_id=1, text=aux_tx, lemma=aux_lem, upos="AUX", dep_rel=aux_dep, head_id=2, features={"Tense": aux_t, "VerbForm": "Fin"}),
                RawUDToken(token_id=2, text=v_tx, lemma=v_lem, upos="VERB", dep_rel="root", head_id=-1, features={"VerbForm": "Part", "Tense": "Past"}),
            ],
        )
        ir = mwe.normalise(parse)
        root = ir.by_id(ir.root_id)
        assert root is not None
        for k, v in expected.items():
            assert root.features.get(k) == v, f"{raw}: expected {k}={v}, got {root.features}"


def test_analyser_tier2_tier3_clause_orders_no_crash() -> None:
    for order in ("V2", "topic_focus_verb", "s_aux_o_v_x", "free"):
        st = LanguageState(
            metadata=LanguageMetadata(node_id="n1", name="T"),
            phonology=PhonologyConfig(vowels=["a", "i", "u"], consonants=["k", "m", "n", "s", "t"]),
            syntax=SyntaxProfile(clause_order=order),
            lexicon={
                "l_dog": Lexeme(lexeme_id="l_dog", ipa=["k", "a"], pos="NOUN", concepts=["dog|NOUN"]),
                "l_cat": Lexeme(lexeme_id="l_cat", ipa=["m", "i"], pos="NOUN", concepts=["cat|NOUN"]),
                "l_see": Lexeme(lexeme_id="l_see", ipa=["t", "u"], pos="VERB", concepts=["see|VERB"]),
            },
            paradigms={
                "p_n": MorphParadigm(
                    paradigm_id="p_n",
                    pos="NOUN",
                    affixes=[
                        AffixRule(rule_id="c_nom", position="suffix", slot=1, ipa=["n"], features={"Case": "Nom"}),
                    ],
                )
            },
        )
        res = ConlangAnalyser().analyse("kan min tu.", st)
        assert res.ir.root_id >= 0


def test_lazy_stem_mutation_and_homograph_lookup() -> None:
    st = LanguageState(
        metadata=LanguageMetadata(node_id="n1", name="LazySM"),
        phonology=PhonologyConfig(vowels=["a", "e", "i", "o", "u", "ɛ"], consonants=["k", "m", "n", "t", "w"]),
        lexicon={
            "l_man": Lexeme(lexeme_id="l_man", ipa=["m", "a", "n"], pos="NOUN", concepts=["man|NOUN"]),
            "l_cat": Lexeme(lexeme_id="l_cat", ipa=["k", "a", "t"], pos="NOUN", concepts=["cat|NOUN"]),
        },
        paradigms={
            "p_n": MorphParadigm(
                paradigm_id="p_n",
                pos="NOUN",
                stem_mutations=[build_preset_stem_mutation("germanic_umlaut", {"Number": "Plur"})],
                affixes=[
                    AffixRule(rule_id="pl", position="suffix", slot=1, ipa=["w", "u"], features={"Number": "Plur"}),
                    AffixRule(rule_id="dat", position="suffix", slot=2, ipa=["r"], features={"Case": "Dat"}),
                ],
            )
        },
    )
    idx = ReverseIndex.build(st)
    # Clear eager surface_map to simulate large lazy paradigm
    idx.surface_map.clear()
    hits = idx.lookup_candidates("mènwur", st)
    assert any(h.concept_id == "man|NOUN" and h.features.get("Number") == "Plur" and h.features.get("Case") == "Dat" for h in hits)


def test_bipartite_negation_and_three_way_dem_and_any_clitic() -> None:
    st = LanguageState(
        metadata=LanguageMetadata(node_id="n1", name="T2"),
        phonology=PhonologyConfig(vowels=["a", "e", "i", "o", "u"], consonants=["k", "m", "n", "p", "s", "t"]),
        syntax=SyntaxProfile(
            negation_strategy="bipartite",
            demonstrative_system="three_way",
            analytic_markers={
                "Polarity=Neg:post": "l_pas",
                "Deixis=Med": "l_med",
                "Deixis=Dist": "l_dist",
            },
            clitics=[
                CliticRule(clitic_id="cl_q", ipa=["k", "a"], placement="wackernagel_2p", host_pos="ANY", gloss_label="CL")
            ],
        ),
        lexicon={
            "l_run": Lexeme(lexeme_id="l_run", ipa=["t", "a", "k"], pos="VERB", concepts=["run|VERB"]),
            "l_dog": Lexeme(lexeme_id="l_dog", ipa=["m", "a"], pos="NOUN", concepts=["dog|NOUN"]),
            "l_pas": Lexeme(lexeme_id="l_pas", ipa=["p", "a", "s"], pos="PART", concepts=["not_post|PART"]),
            "l_med": Lexeme(lexeme_id="l_med", ipa=["s", "e"], pos="DET", concepts=["that_med|DET"]),
            "l_dist": Lexeme(lexeme_id="l_dist", ipa=["s", "o"], pos="DET", concepts=["that_dist|DET"]),
            "l_that": Lexeme(lexeme_id="l_that", ipa=["s", "u"], pos="DET", concepts=["that|DET"]),
        },
        paradigms={
            "p_v": MorphParadigm(
                paradigm_id="p_v",
                pos="VERB",
                affixes=[AffixRule(rule_id="v_neg", position="prefix", slot=1, ipa=["n", "e"], features={"Polarity": "Neg"})],
            )
        },
    )
    ir = SentenceIR(
        root_id=0,
        tokens=[
            TokenIR(token_id=0, head_id=-1, dep_rel="root", concept_id="run|VERB", pos="VERB", features={"Polarity": "Neg", "Tense": "Pres"}),
            TokenIR(token_id=1, head_id=0, dep_rel="nsubj", concept_id="dog|NOUN", pos="NOUN", features={"Number": "Sing"}),
            TokenIR(token_id=2, head_id=1, dep_rel="det", concept_id="that|DET", pos="DET", features={"Deixis": "Med"}),
        ],
    )
    out = ConlangGenerator().generate(ir, st)
    txt = out.text.lower()
    assert "se" in txt
    assert "netak" in txt
    assert "pas" in txt
    assert "=ka" in txt or "ka" in txt


def test_construct_state_suppresses_redundant_of_and_switch_ref_ss() -> None:
    st = LanguageState(
        metadata=LanguageMetadata(node_id="n1", name="CS"),
        phonology=PhonologyConfig(vowels=["a", "e", "i", "o", "u"], consonants=["k", "m", "n", "p", "s", "t"]),
        syntax=SyntaxProfile(
            construct_state=True,
            possession_locus="dependent",
            clause_chaining="switch_reference",
            analytic_markers={"Role=Possessor": "l_of"},
        ),
        lexicon={
            "l_house": Lexeme(lexeme_id="l_house", ipa=["k", "a"], pos="NOUN", concepts=["house|NOUN"]),
            "l_man": Lexeme(lexeme_id="l_man", ipa=["m", "a"], pos="NOUN", concepts=["man|NOUN"]),
            "l_of": Lexeme(lexeme_id="l_of", ipa=["p", "u", "m"], pos="ADP", concepts=["of|ADP"]),
            "l_run": Lexeme(lexeme_id="l_run", ipa=["t", "a"], pos="VERB", concepts=["run|VERB"]),
            "l_fall": Lexeme(lexeme_id="l_fall", ipa=["s", "a"], pos="VERB", concepts=["fall|VERB"]),
            "l_and": Lexeme(lexeme_id="l_and", ipa=["n", "e"], pos="CCONJ", concepts=["and|CCONJ"]),
        },
        paradigms={
            "p_n": MorphParadigm(
                paradigm_id="p_n",
                pos="NOUN",
                affixes=[AffixRule(rule_id="n_cstr", position="suffix", slot=1, ipa=["p", "i"], features={"State": "Const"})],
            ),
            "p_v": MorphParadigm(
                paradigm_id="p_v",
                pos="VERB",
                affixes=[
                    AffixRule(rule_id="v_ss", position="suffix", slot=1, ipa=["s", "s"], features={"SwitchRef": "SS"}),
                    AffixRule(rule_id="v_ds", position="suffix", slot=1, ipa=["d", "s"], features={"SwitchRef": "DS"}),
                ],
            ),
        },
    )
    ir_cs = SentenceIR(
        root_id=0,
        tokens=[
            TokenIR(token_id=0, head_id=-1, dep_rel="root", concept_id="see|VERB", pos="VERB", features={"Tense": "Pres"}),
            TokenIR(token_id=1, head_id=0, dep_rel="obj", concept_id="house|NOUN", pos="NOUN", features={"Number": "Sing"}),
            TokenIR(token_id=2, head_id=1, dep_rel="nmod:poss", concept_id="man|NOUN", pos="NOUN", semantic_role="Possessor", features={"PossForm": "Analytic", "Number": "Sing"}),
        ],
    )
    out_cs = ConlangGenerator().generate(ir_cs, st).text.lower()
    assert "kapi" in out_cs
    assert "pum" not in out_cs

    # Coordinated verb with omitted subject inherits matrix subject -> SS (not DS)
    ir_sr = SentenceIR(
        root_id=1,
        tokens=[
            TokenIR(token_id=0, head_id=1, dep_rel="nsubj", concept_id="man|NOUN", pos="NOUN", coref_group="g1", features={"Number": "Sing"}),
            TokenIR(token_id=1, head_id=-1, dep_rel="root", concept_id="run|VERB", pos="VERB", features={"Tense": "Past"}),
            TokenIR(token_id=2, head_id=1, dep_rel="cc", concept_id="and|CCONJ", pos="CCONJ"),
            TokenIR(token_id=3, head_id=1, dep_rel="conj", concept_id="fall|VERB", pos="VERB", features={"Tense": "Past"}),
        ],
    )
    out_sr = ConlangGenerator().generate(ir_sr, st).text.lower()
    assert "sass" in out_sr
    assert "sads" not in out_sr


def test_weather_and_plural_prodrop_realiser() -> None:
    st = LanguageState(
        metadata=LanguageMetadata(node_id="n1", name="W"),
        phonology=PhonologyConfig(vowels=["a", "i", "u"], consonants=["k", "m", "n", "t"]),
        syntax=SyntaxProfile(weather_strategy="expletive", pro_drop=True),
        lexicon={
            "l_rain": Lexeme(lexeme_id="l_rain", ipa=["t", "a"], pos="VERB", concepts=["rain|VERB"]),
            "l_see": Lexeme(lexeme_id="l_see", ipa=["k", "u"], pos="VERB", concepts=["see|VERB"]),
        },
        paradigms={
            "p_v": MorphParadigm(
                paradigm_id="p_v",
                pos="VERB",
                affixes=[
                    AffixRule(rule_id="v_rec", position="suffix", slot=1, ipa=["m", "a"], features={"Voice": "Recip"}),
                    AffixRule(rule_id="v_3pl", position="suffix", slot=2, ipa=["n", "i"], features={"Person": "3", "Number": "Plur"}),
                ],
            )
        },
    )
    ir_w = SentenceIR(
        root_id=0,
        tokens=[TokenIR(token_id=0, head_id=-1, dep_rel="root", concept_id="rain|VERB", pos="VERB", features={"Person": "3", "Number": "Sing", "Tense": "Pres"})],
    )
    assert EnglishRealiser().realise(ir_w, source_state=st, disambiguation_mode="auto").text == "It rains."

    ir_rec = SentenceIR(
        root_id=0,
        tokens=[TokenIR(token_id=0, head_id=-1, dep_rel="root", concept_id="see|VERB", pos="VERB", features={"Voice": "Recip", "Person": "3", "Number": "Plur", "Tense": "Pres"})],
    )
    assert EnglishRealiser().realise(ir_rec, source_state=st, disambiguation_mode="auto").text == "They see each other."


def test_numerals_greedy_fallback_no_empty_ipa() -> None:
    st = LanguageState(
        metadata=LanguageMetadata(node_id="n1", name="Num"),
        phonology=PhonologyConfig(vowels=["a", "i", "u"], consonants=["k", "m", "n", "t"]),
        syntax=SyntaxProfile(numeral_base="vigesimal"),
        lexicon={
            "n1": Lexeme(lexeme_id="n1", ipa=["k", "a"], pos="NUM", concepts=["one|NUM"]),
            "n2": Lexeme(lexeme_id="n2", ipa=["m", "a"], pos="NUM", concepts=["two|NUM"]),
            "n5": Lexeme(lexeme_id="n5", ipa=["t", "a"], pos="NUM", concepts=["five|NUM"]),
            "n10": Lexeme(lexeme_id="n10", ipa=["n", "a"], pos="NUM", concepts=["ten|NUM"]),
            "n20": Lexeme(lexeme_id="n20", ipa=["k", "u"], pos="NUM", concepts=["twenty|NUM"]),
        },
    )
    parts_15 = compose_numeral_value(15, "vigesimal", st)
    assert parts_15 is not None and all(ipa for _, ipa, _ in parts_15)
    parts_bp = compose_numeral_value(7, "body_part_tally", st)
    assert parts_bp is not None and all(ipa for _, ipa, _ in parts_bp)


def test_opaque_vowel_harmony_via_word_gen() -> None:
    wg = WordGenConfig(harmony_direction="progressive", harmony_neutral_behavior="opaque")
    par = MorphParadigm(
        paradigm_id="p_n",
        pos="NOUN",
        affixes=[
            AffixRule(rule_id="pl_f", position="suffix", slot=1, ipa=["l", "i"], conditioning_env="harmony:front", features={"Number": "Plur"}),
            AffixRule(rule_id="pl_b", position="suffix", slot=1, ipa=["l", "u"], conditioning_env="harmony:back", features={"Number": "Plur"}),
        ],
    )
    lx = Lexeme(lexeme_id="lx1", ipa=["k", "a", "t", "i"], pos="NOUN", concepts=["test|NOUN"])
    out_ipa, _ = par.inflect(lx, {"Number": "Plur"}, word_gen=wg)
    assert out_ipa == ["k", "a", "t", "i", "l", "i"]
    assert unicodedata.normalize("NFC", "".join(out_ipa)) == "katili"
