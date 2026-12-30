"""Tests for harmony contrast helpers, conjoined comparative, verb-morph polar Q, non-tonal register, and 24-perm NP order."""

from __future__ import annotations

from strangelang_translate.models.lexicon import Lexeme
from strangelang_translate.models.morphosyntax import AffixRule, MorphParadigm, SyntaxProfile, derive_binary_np_orders
from strangelang_translate.models.phonology import PhonologyConfig, ProsodyConfig, RegisterComplex, get_feature_engine
from strangelang_translate.models.state import LanguageMetadata, LanguageState
from strangelang_translate.runtime.word_gen import (
    apply_register_complex,
    has_valid_consonant_harmony_contrast,
    has_valid_vowel_harmony_contrast,
)
from strangelang_translate.translation.generator import ConlangGenerator
from strangelang_translate.translation.ir import SentenceIR, TokenIR


def test_harmony_contrast_validators_reject_fake_and_degenerate_sets() -> None:
    eng = get_feature_engine()
    # Pharyngeal fake-schwa bug: must be False with zero RTR/pharyngeal vowels
    assert not has_valid_vowel_harmony_contrast(["a", "e", "i", "o", "u", "ə"], "pharyngeal", eng)
    assert has_valid_vowel_harmony_contrast(["a", "e", "i", "o", "u", "ɔ"], "pharyngeal", eng)

    # Nasal harmony requires actual nasalised vowels
    assert not has_valid_vowel_harmony_contrast(["a", "e", "i", "o", "u"], "nasal", eng)
    assert has_valid_vowel_harmony_contrast(["a", "e", "i", "o", "u", "a\u0303"], "nasal", eng)

    # Consonant harmony requires two non-empty groups
    assert not has_valid_consonant_harmony_contrast(["p", "t", "k", "s", "l"], "sibilant", eng)
    assert has_valid_consonant_harmony_contrast(["p", "t", "k", "s", "ʃ"], "sibilant", eng)
    assert not has_valid_consonant_harmony_contrast(["p", "t", "k", "m", "n"], "dorsal", eng)
    assert has_valid_consonant_harmony_contrast(["p", "t", "k", "q", "m", "n"], "dorsal", eng)


def test_non_tonal_register_complex_omits_pitch() -> None:
    eng = get_feature_engine()
    reg = RegisterComplex(name="breathy", phonation="breathy", pitch=None, vowel_shift="lowered")
    out = apply_register_complex("e", reg, eng)
    feats = eng.get_features(out)
    assert feats.get("breathy")
    assert not feats.get("hi_tone")
    assert not feats.get("lo_tone")


def test_syntax_profile_syncs_binary_orders_from_np_modifier_order() -> None:
    sp = SyntaxProfile(np_modifier_order="N_Dem_Num_Adj")
    assert (sp.det_noun_order, sp.num_noun_order, sp.adj_noun_order) == (
        "noun_det",
        "noun_num",
        "noun_adj",
    )
    assert derive_binary_np_orders("Dem_N_Adj_Num") == ("det_noun", "noun_num", "noun_adj")
    assert derive_binary_np_orders("auto") is None


def _make_mini_state(syntax: SyntaxProfile) -> LanguageState:
    lex = {
        "n_dog": Lexeme(lexeme_id="n_dog", ipa=["k", "a"], pos="NOUN", concepts=["dog|NOUN"]),
        "n_cat": Lexeme(lexeme_id="n_cat", ipa=["m", "i"], pos="NOUN", concepts=["cat|NOUN"]),
        "a_big": Lexeme(lexeme_id="a_big", ipa=["t", "u"], pos="ADJ", concepts=["big|ADJ"]),
        "num_two": Lexeme(lexeme_id="num_two", ipa=["l", "a"], pos="NUM", concepts=["two|NUM"]),
        "d_this": Lexeme(lexeme_id="d_this", ipa=["s", "e"], pos="DET", concepts=["this|DET"]),
        "v_see": Lexeme(lexeme_id="v_see", ipa=["p", "o"], pos="VERB", concepts=["see|VERB"]),
        "part_neg": Lexeme(lexeme_id="part_neg", ipa=["n", "e"], pos="PART", concepts=["not|PART"]),
    }
    p_verb = MorphParadigm(
        paradigm_id="p_verb",
        pos="VERB",
        affixes=[
            AffixRule(
                rule_id="v_int",
                position="suffix",
                slot=1,
                ipa=["k", "i"],
                features={"Mood": "Int"},
                gloss_label="INT",
            )
        ],
    )
    return LanguageState(
        metadata=LanguageMetadata(node_id="test", name="TestLang"),
        phonology=PhonologyConfig(
            vowels=["a", "e", "i", "o", "u"],
            consonants=["p", "t", "k", "m", "n", "s", "l"],
            prosody=ProsodyConfig(system="stress"),
        ),
        lexicon=lex,
        paradigms={"VERB": p_verb},
        syntax=syntax,
    )


def test_conjoined_comparative_verb_morph_polar_q_and_np_order_realisation() -> None:
    # 1. Exact 24-perm NP modifier ordering: Dem_N_Num_Adj (inside a verbal clause)
    st_np = _make_mini_state(SyntaxProfile(clause_order="SVO", np_modifier_order="Dem_N_Num_Adj"))
    ir_np = SentenceIR(
        root_id=10,
        question_type="none",
        tokens=[
            TokenIR(token_id=10, head_id=-1, dep_rel="root", concept_id="see|VERB", pos="VERB"),
            TokenIR(token_id=1, head_id=10, dep_rel="nsubj", concept_id="dog|NOUN", pos="NOUN", features={"Number": "Sing"}),
            TokenIR(token_id=2, head_id=1, dep_rel="det", concept_id="this|DET", pos="DET"),
            TokenIR(token_id=3, head_id=1, dep_rel="nummod", concept_id="two|NUM", pos="NUM"),
            TokenIR(token_id=4, head_id=1, dep_rel="amod", concept_id="big|ADJ", pos="ADJ"),
        ],
    )
    gen = ConlangGenerator()
    res_np = gen.generate(ir_np, st_np)
    assert res_np.text.lower().rstrip(".?").split() == ["se", "ka", "la", "tu", "po"]

    # Reverse postnominal order: N_Adj_Num_Dem
    st_np2 = _make_mini_state(SyntaxProfile(clause_order="SVO", np_modifier_order="N_Adj_Num_Dem"))
    res_np2 = gen.generate(ir_np, st_np2)
    assert res_np2.text.lower().rstrip(".?").split() == ["ka", "tu", "la", "se", "po"]

    # 2. Verb-morphology polar question inflects verb with Mood=Int suffix (-ki)
    st_q = _make_mini_state(SyntaxProfile(clause_order="SVO", polar_q_strategy="verb_morphology"))
    ir_q = SentenceIR(
        root_id=1,
        sentence_type="interrogative",
        question_type="polar",
        punctuation="?",
        tokens=[
            TokenIR(token_id=1, head_id=-1, dep_rel="root", concept_id="see|VERB", pos="VERB", features={}),
            TokenIR(token_id=2, head_id=1, dep_rel="nsubj", concept_id="dog|NOUN", pos="NOUN", features={"Number": "Sing"}),
        ],
    )
    res_q = gen.generate(ir_q, st_q)
    assert "poki" in res_q.text.lower().rstrip(".?").split()

    # 3. Conjoined comparative emits "[standard] [neg] [positive-adj]"
    st_cmp = _make_mini_state(
        SyntaxProfile(
            clause_order="SVO",
            comparison_strategy="conjoined",
            analytic_markers={"Polarity=Neg": "part_neg"},
        )
    )
    ir_cmp = SentenceIR(
        root_id=10,
        question_type="none",
        tokens=[
            TokenIR(token_id=10, head_id=-1, dep_rel="root", concept_id="see|VERB", pos="VERB"),
            TokenIR(token_id=1, head_id=10, dep_rel="nsubj", concept_id="dog|NOUN", pos="NOUN", features={"Number": "Sing"}),
            TokenIR(token_id=2, head_id=1, dep_rel="amod", concept_id="big|ADJ", pos="ADJ", features={"Degree": "Cmp"}),
            TokenIR(token_id=3, head_id=2, dep_rel="obl:cmp", concept_id="cat|NOUN", pos="NOUN", features={"Number": "Sing"}),
        ],
    )
    res_cmp = gen.generate(ir_cmp, st_cmp)
    assert res_cmp.text.lower().rstrip(".?").split()[:4] == ["tu", "mi", "ne", "tu"]
