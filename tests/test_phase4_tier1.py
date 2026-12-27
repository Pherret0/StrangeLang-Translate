"""Phase 4 Tier 1 tests: Alienability/Possession Locus (N1-1) & Reciprocal/Reflexive Voice (N1-2)."""

from __future__ import annotations

import pytest

from strangelang_translate.models.lexicon import Lexeme
from strangelang_translate.models.morphosyntax import (
    AffixRule,
    MorphParadigm,
    SyntaxProfile,
    resolve_poss_type,
)
from strangelang_translate.models.phonology import PhonologyConfig
from strangelang_translate.models.state import LanguageMetadata, LanguageState
from strangelang_translate.translation.analyser import ConlangAnalyser, ReverseIndex
from strangelang_translate.translation.generator import ConlangGenerator
from strangelang_translate.translation.ir import SentenceIR, TokenIR
from strangelang_translate.translation.mwe import MWENormaliser
from strangelang_translate.translation.parsers.base import RawUDParse, RawUDToken
from strangelang_translate.translation.parsers.spacy_adapter import (
    SpacyParserAdapter,
    spacy_model_is_installed,
)
from strangelang_translate.translation.realiser import EnglishRealiser


def _make_base_state(
    *,
    possession_locus: str = "dependent",
    alienability_distinction: bool = False,
    with_poss_affixes: bool = False,
    with_al_poss_type_affixes: bool = False,
    with_al_classifier: bool = False,
    inflected_al_classifier: bool = False,
    with_refl_voice: bool = False,
    with_recip_voice: bool = False,
    analytic_voice_markers: bool = False,
    with_self_poss: bool = False,
    genitive_order: str = "possessor_possessed",
    clause_order: str = "SVO",
    with_articles: bool = True,
) -> LanguageState:
    lexicon: dict[str, Lexeme] = {
        "lex_i": Lexeme(
            lexeme_id="lex_i", ipa=["m", "i"], pos="PRON", concepts=["i|PRON"],
            inherent_features={"Person": "1", "Number": "Sing"}, frequency=7.0,
        ),
        "lex_you": Lexeme(
            lexeme_id="lex_you", ipa=["t", "u"], pos="PRON", concepts=["you|PRON"],
            inherent_features={"Person": "2", "Number": "Sing"}, frequency=7.0,
        ),
        "lex_he": Lexeme(
            lexeme_id="lex_he", ipa=["s", "a"], pos="PRON", concepts=["he|PRON"],
            inherent_features={"Person": "3", "Number": "Sing", "Gender": "Masc"}, frequency=7.0,
        ),
        "lex_she": Lexeme(
            lexeme_id="lex_she", ipa=["s", "i"], pos="PRON", concepts=["she|PRON"],
            inherent_features={"Person": "3", "Number": "Sing", "Gender": "Fem"}, frequency=7.0,
        ),
        "lex_it": Lexeme(
            lexeme_id="lex_it", ipa=["s", "o"], pos="PRON", concepts=["it|PRON"],
            inherent_features={"Person": "3", "Number": "Sing", "Gender": "Neut"}, frequency=7.0,
        ),
        "lex_they": Lexeme(
            lexeme_id="lex_they", ipa=["l", "a"], pos="PRON", concepts=["they|PRON"],
            inherent_features={"Person": "3", "Number": "Plur"}, frequency=7.0,
        ),
        "lex_man": Lexeme(
            lexeme_id="lex_man", ipa=["v", "i", "r"], pos="NOUN", concepts=["man|NOUN"], frequency=6.0,
        ),
        "lex_hand": Lexeme(
            lexeme_id="lex_hand", ipa=["m", "a", "n"], pos="NOUN", concepts=["hand|NOUN"], frequency=6.2,
        ),
        "lex_mother": Lexeme(
            lexeme_id="lex_mother", ipa=["m", "a", "t"], pos="NOUN", concepts=["mother|NOUN"], frequency=6.0,
        ),
        "lex_dog": Lexeme(
            lexeme_id="lex_dog", ipa=["k", "a", "n"], pos="NOUN", concepts=["dog|NOUN"], frequency=6.0,
        ),
        "lex_sword": Lexeme(
            lexeme_id="lex_sword", ipa=["g", "l", "a", "d"], pos="NOUN", concepts=["sword|NOUN"], frequency=5.5,
        ),
        "lex_custom_inal": Lexeme(
            lexeme_id="lex_custom_inal", ipa=["r", "e", "l"], pos="NOUN", concepts=["spear|NOUN"],
            inherent_features={"PossType": "Inal"}, frequency=5.0,
        ),
        "lex_gift": Lexeme(
            lexeme_id="lex_gift", ipa=["d", "o", "n"], pos="NOUN", concepts=["gift|NOUN"], frequency=5.5,
        ),
        "lex_forest": Lexeme(
            lexeme_id="lex_forest", ipa=["s", "i", "l"], pos="NOUN", concepts=["forest|NOUN"], frequency=5.5,
        ),
        "lex_see": Lexeme(
            lexeme_id="lex_see", ipa=["v", "i", "d"], pos="VERB", concepts=["see|VERB"], frequency=6.5,
        ),
        "lex_speak": Lexeme(
            lexeme_id="lex_speak", ipa=["l", "o", "k"], pos="VERB", concepts=["speak|VERB"], frequency=6.2,
        ),
        "lex_give": Lexeme(
            lexeme_id="lex_give", ipa=["d", "a", "r"], pos="VERB", concepts=["give|VERB"], frequency=6.2,
        ),
        "lex_know": Lexeme(
            lexeme_id="lex_know", ipa=["s", "k", "i"], pos="VERB", concepts=["know|VERB"], frequency=6.2,
        ),
        "lex_think": Lexeme(
            lexeme_id="lex_think", ipa=["p", "e", "n"], pos="VERB", concepts=["think|VERB"], frequency=6.2,
        ),
        "lex_that": Lexeme(
            lexeme_id="lex_that", ipa=["k", "e"], pos="SCONJ", concepts=["that|SCONJ"], frequency=6.8,
        ),
        "lex_in": Lexeme(
            lexeme_id="lex_in", ipa=["i", "n"], pos="ADP", concepts=["in|ADP"], frequency=7.0,
        ),
        "lex_to": Lexeme(
            lexeme_id="lex_to", ipa=["a", "d"], pos="ADP", concepts=["to|ADP"], frequency=7.0,
        ),
        "lex_of": Lexeme(
            lexeme_id="lex_of", ipa=["d", "e"], pos="ADP", concepts=["of|ADP"], frequency=7.0,
        ),
        "lex_self": Lexeme(
            lexeme_id="lex_self", ipa=["k", "e", "n"], pos="PRON", concepts=["self|PRON"],
            inherent_features={"Reflex": "Yes"}, frequency=6.5,
        ),
        "lex_recip": Lexeme(
            lexeme_id="lex_recip", ipa=["t", "o", "p"], pos="PRON", concepts=["each_other|PRON"],
            inherent_features={"Recip": "Yes", "Person": "3", "Number": "Plur"}, frequency=6.5,
        ),
    }
    if with_articles:
        lexicon["lex_the"] = Lexeme(
            lexeme_id="lex_the", ipa=["t", "e"], pos="DET", concepts=["the|DET"], frequency=7.0,
        )

    noun_affixes = [
        AffixRule(rule_id="c_nom", position="suffix", slot=1, ipa=[], features={"Case": "Nom"}, gloss_label="NOM"),
        AffixRule(rule_id="c_acc", position="suffix", slot=1, ipa=["m"], features={"Case": "Acc"}, gloss_label="ACC"),
        AffixRule(rule_id="c_gen", position="suffix", slot=1, ipa=["s"], features={"Case": "Gen"}, gloss_label="GEN"),
        AffixRule(rule_id="c_dat", position="suffix", slot=1, ipa=["d"], features={"Case": "Dat"}, gloss_label="DAT"),
        AffixRule(rule_id="c_loc", position="suffix", slot=1, ipa=["l"], features={"Case": "Loc"}, gloss_label="LOC"),
    ]
    poss_affixes = [
        AffixRule(rule_id="p_1s", position="suffix", slot=2, ipa=["n", "i"], features={"PossPerson": "1", "PossNumber": "Sing"}, gloss_label="1SG.POSS"),
        AffixRule(rule_id="p_2s", position="suffix", slot=2, ipa=["t", "i"], features={"PossPerson": "2", "PossNumber": "Sing"}, gloss_label="2SG.POSS"),
        AffixRule(rule_id="p_3s", position="suffix", slot=2, ipa=["s", "i"], features={"PossPerson": "3", "PossNumber": "Sing"}, gloss_label="3SG.POSS"),
        AffixRule(rule_id="p_3p", position="suffix", slot=2, ipa=["l", "i"], features={"PossPerson": "3", "PossNumber": "Plur"}, gloss_label="3PL.POSS"),
    ]
    if with_poss_affixes:
        noun_affixes.extend(poss_affixes)
    elif with_al_poss_type_affixes:
        noun_affixes.extend([
            AffixRule(rule_id="pi_1s", position="suffix", slot=2, ipa=["n"], features={"PossType": "Inal", "PossPerson": "1", "PossNumber": "Sing"}, gloss_label="1SG.INAL"),
            AffixRule(rule_id="pa_1s", position="suffix", slot=2, ipa=["k", "a", "n"], features={"PossType": "Al", "PossPerson": "1", "PossNumber": "Sing"}, gloss_label="1SG.AL"),
        ])

    pron_affixes = [
        AffixRule(rule_id="pc_nom", position="suffix", slot=1, ipa=[], features={"Case": "Nom"}, gloss_label="NOM"),
        AffixRule(rule_id="pc_acc", position="suffix", slot=1, ipa=["m"], features={"Case": "Acc"}, gloss_label="ACC"),
        AffixRule(rule_id="pc_gen", position="suffix", slot=1, ipa=["s"], features={"Case": "Gen"}, gloss_label="GEN"),
        AffixRule(rule_id="pc_dat", position="suffix", slot=1, ipa=["d"], features={"Case": "Dat"}, gloss_label="DAT"),
    ]
    if with_self_poss:
        pron_affixes.extend(poss_affixes)

    verb_affixes = [
        AffixRule(rule_id="v_prs", position="suffix", slot=2, ipa=[], features={"Tense": "Pres"}, gloss_label="PRS"),
        AffixRule(rule_id="v_pst", position="suffix", slot=2, ipa=["t", "a"], features={"Tense": "Past"}, gloss_label="PST"),
    ]
    if with_refl_voice and not analytic_voice_markers:
        verb_affixes.append(
            AffixRule(rule_id="v_refl", position="suffix", slot=1, ipa=["s", "e"], features={"Voice": "Refl"}, gloss_label="REFL"),
        )
    if with_recip_voice and not analytic_voice_markers:
        verb_affixes.append(
            AffixRule(rule_id="v_recip", position="suffix", slot=1, ipa=["r", "e"], features={"Voice": "Recip"}, gloss_label="RECIP"),
        )

    paradigms: dict[str, MorphParadigm] = {
        "n_def": MorphParadigm(paradigm_id="n_def", pos="NOUN", inflection_class="default", affixes=noun_affixes),
        "p_def": MorphParadigm(paradigm_id="p_def", pos="PRON", inflection_class="default", affixes=pron_affixes),
        "v_def": MorphParadigm(paradigm_id="v_def", pos="VERB", inflection_class="default", affixes=verb_affixes),
    }

    analytic_markers: dict[str, str] = {
        "Role=Possessor": "lex_of",
        "Role=Recipient": "lex_to",
        "Role=Location": "lex_in",
    }
    if with_articles:
        analytic_markers["Definiteness=Def"] = "lex_the"
    if analytic_voice_markers:
        if with_refl_voice:
            analytic_markers["Voice=Refl"] = "lex_refl_part"
            lexicon["lex_refl_part"] = Lexeme(
                lexeme_id="lex_refl_part", ipa=["s", "e"], pos="PART", concepts=["refl|PART"], frequency=7.5,
            )
        if with_recip_voice:
            analytic_markers["Voice=Recip"] = "lex_recip_part"
            lexicon["lex_recip_part"] = Lexeme(
                lexeme_id="lex_recip_part", ipa=["r", "e"], pos="PART", concepts=["recip|PART"], frequency=7.5,
            )
    if with_al_classifier:
        lexicon["lex_al"] = Lexeme(
            lexeme_id="lex_al", ipa=["k", "o"], pos="PART", concepts=["poss_al|PART"],
            inflection_class="poss_al", frequency=7.5,
        )
        analytic_markers["Poss=Al"] = "lex_al"
        if inflected_al_classifier:
            paradigms["al_clf"] = MorphParadigm(
                paradigm_id="al_clf",
                pos="PART",
                inflection_class="poss_al",
                affixes=[p.model_copy(update={"rule_id": f"al_{p.rule_id}", "slot": 1}) for p in poss_affixes],
            )

    syntax = SyntaxProfile(
        clause_order=clause_order,  # type: ignore[arg-type]
        genitive_order=genitive_order,  # type: ignore[arg-type]
        possession_locus=possession_locus,  # type: ignore[arg-type]
        alienability_distinction=alienability_distinction,
        analytic_markers=analytic_markers,
    )
    return LanguageState(
        metadata=LanguageMetadata(node_id="t1", name="TestLang", checkpoint=0),
        phonology=PhonologyConfig(
            vowels=["a", "e", "i", "o", "u"],
            consonants=["d", "g", "k", "l", "m", "n", "p", "r", "s", "t", "v"],
            orthography_mode="romanisation",
        ),
        lexicon=lexicon,
        paradigms=paradigms,
        syntax=syntax,
    )


def _ir_i_see_poss_noun(noun_cid: str, *, poss_pron: str | None = "i|PRON", poss_noun: str | None = None) -> SentenceIR:
    toks = [
        TokenIR(token_id=0, head_id=-1, dep_rel="root", concept_id="see|VERB", pos="VERB", features={"Tense": "Pres"}),
        TokenIR(token_id=1, head_id=0, dep_rel="nsubj", concept_id="i|PRON", pos="PRON", features={"Person": "1", "Number": "Sing"}),
        TokenIR(token_id=2, head_id=0, dep_rel="obj", concept_id=noun_cid, pos="NOUN", features={"Number": "Sing", "Definiteness": "Def"}),
    ]
    if poss_noun is not None:
        toks.append(
            TokenIR(token_id=3, head_id=2, dep_rel="nmod:poss", concept_id=poss_noun, pos="NOUN", features={"Number": "Sing", "Definiteness": "Def"}),
        )
    elif poss_pron is not None:
        p_map = {"i|PRON": ("1", "Sing"), "he|PRON": ("3", "Sing"), "they|PRON": ("3", "Plur")}
        pp, pn = p_map[poss_pron]
        toks.append(
            TokenIR(token_id=3, head_id=2, dep_rel="nmod:poss", concept_id=poss_pron, pos="PRON", features={"Person": pp, "Number": pn}),
        )
    return SentenceIR(tokens=toks, root_id=0)


# ── N1-1: Alienability & Possession Marking Locus ────────────────────────────


def test_resolve_poss_type_prefers_explicit_feature() -> None:
    explicit_inal = Lexeme(lexeme_id="x", ipa=["a"], pos="NOUN", concepts=["spear|NOUN"], inherent_features={"PossType": "Inal"})
    explicit_al = Lexeme(lexeme_id="y", ipa=["b"], pos="NOUN", concepts=["hand|NOUN"], inherent_features={"PossType": "Al"})
    assert resolve_poss_type(explicit_inal, "spear|NOUN") == "Inal"
    assert resolve_poss_type(explicit_al, "hand|NOUN") == "Al"
    assert resolve_poss_type(None, "mother|NOUN") == "Inal"
    assert resolve_poss_type(None, "dog|NOUN") == "Al"


def test_n1_1_all_four_possession_loci_and_no_spurious_article() -> None:
    gen = ConlangGenerator()
    ir_pron = _ir_i_see_poss_noun("hand|NOUN", poss_pron="i|PRON")
    ir_nom = _ir_i_see_poss_noun("hand|NOUN", poss_noun="man|NOUN")

    # dependent (default): pronoun takes GEN, noun takes GEN
    st_dep = _make_base_state(possession_locus="dependent", with_poss_affixes=True)
    out_dep = gen.generate(ir_pron, st_dep)
    assert "mis" in out_dep.text.lower()
    assert "manm" in out_dep.text.lower()
    assert "ni" not in out_dep.text.lower()

    # head: pronoun absorbed, head noun takes 1SG.POSS, NO spurious 'the' article!
    st_head = _make_base_state(possession_locus="head", with_poss_affixes=True)
    out_head = gen.generate(ir_pron, st_head)
    words_head = [w.strip(".").lower() for w in out_head.text.split()]
    assert "te" not in words_head
    assert "mi" == words_head[0]
    assert words_head.count("mi") == 1
    assert "manmni" in words_head
    # nominal possessor unmarked (Nom), possessed noun takes 3SG.POSS
    out_head_nom = gen.generate(ir_nom, st_head)
    assert "virs" not in out_head_nom.text.lower()
    assert "vir" in out_head_nom.text.lower().split()
    assert "manmsi" in out_head_nom.text.lower()

    # double: BOTH possessor GEN AND possessed 1SG.POSS
    st_dbl = _make_base_state(possession_locus="double", with_poss_affixes=True)
    out_dbl = gen.generate(ir_pron, st_dbl)
    assert "mis" in out_dbl.text.lower()
    assert "manmni" in out_dbl.text.lower()

    # zero: juxtaposition with unmarked possessor and unmarked possessed
    st_zero = _make_base_state(possession_locus="zero", with_poss_affixes=True)
    out_zero = gen.generate(ir_nom, st_zero)
    assert "virs" not in out_zero.text.lower()
    assert "manmsi" not in out_zero.text.lower()
    assert "vir" in out_zero.text.lower()
    assert "manm" in out_zero.text.lower()


def test_n1_1_alienability_split_strategies_and_explicit_override() -> None:
    gen = ConlangGenerator()

    # 1. Head-marking inalienable vs dependent Case=Gen alienable
    st_split = _make_base_state(possession_locus="head", alienability_distinction=True, with_poss_affixes=True)
    out_inal = gen.generate(_ir_i_see_poss_noun("hand|NOUN"), st_split)
    out_al = gen.generate(_ir_i_see_poss_noun("dog|NOUN"), st_split)
    out_ov = gen.generate(_ir_i_see_poss_noun("spear|NOUN"), st_split)
    assert "manmni" in out_inal.text.lower()
    assert "mis" not in out_inal.text.lower()
    assert "mis" in out_al.text.lower()
    assert "kanmni" not in out_al.text.lower()
    # Explicit PossType="Inal" overrides non-kin/body lemma 'spear'
    assert "relmni" in out_ov.text.lower()
    assert "mis" not in out_ov.text.lower()

    # 2. PossType-specific affixes on noun paradigm
    st_aff = _make_base_state(possession_locus="head", alienability_distinction=True, with_al_poss_type_affixes=True)
    assert "manmn" in gen.generate(_ir_i_see_poss_noun("hand|NOUN"), st_aff).text.lower()
    assert "kanmkan" in gen.generate(_ir_i_see_poss_noun("dog|NOUN"), st_aff).text.lower()

    # 3. Inflected Oceanic-style Poss=Al classifier
    st_clf = _make_base_state(
        possession_locus="head", alienability_distinction=True,
        with_poss_affixes=True, with_al_classifier=True, inflected_al_classifier=True,
    )
    out_clf_inal = gen.generate(_ir_i_see_poss_noun("mother|NOUN"), st_clf)
    out_clf_al = gen.generate(_ir_i_see_poss_noun("sword|NOUN"), st_clf)
    assert "matmni" in out_clf_inal.text.lower()
    assert "koni" not in out_clf_inal.text.lower()
    assert "koni" in out_clf_al.text.lower()
    assert "gladmni" not in out_clf_al.text.lower()

    # 4. Invariable Poss=Al linker particle
    st_lnk = _make_base_state(
        possession_locus="head", alienability_distinction=True,
        with_poss_affixes=True, with_al_classifier=True, inflected_al_classifier=False,
    )
    out_lnk_al = gen.generate(_ir_i_see_poss_noun("dog|NOUN"), st_lnk)
    assert "mi ko kanm" in out_lnk_al.text.lower()


def test_n1_1_reverse_analysis_and_realisation_round_trips() -> None:
    analyser = ConlangAnalyser()
    realiser = EnglishRealiser()

    # Head-marking pronominal possessor round-trip
    st_head = _make_base_state(possession_locus="head", with_poss_affixes=True, with_articles=False)
    idx_head = ReverseIndex.build(st_head)
    res_p = analyser.analyse("Mi vid manmni.", st_head, reverse_index=idx_head)
    txt_p = realiser.realise(res_p.ir, source_state=st_head).text.lower()
    assert "my hand" in txt_p

    # Head-marking nominal possessor round-trip
    res_n = analyser.analyse("Mi vid vir mansi.", st_head, reverse_index=idx_head)
    txt_n = realiser.realise(res_n.ir, source_state=st_head).text.lower()
    assert "hand of" in txt_n and "man" in txt_n

    # Double-marking must NOT duplicate 'my'
    st_dbl = _make_base_state(possession_locus="double", with_poss_affixes=True, with_articles=False)
    idx_dbl = ReverseIndex.build(st_dbl)
    res_d = analyser.analyse("Mi vid mis manmni.", st_dbl, reverse_index=idx_dbl)
    txt_d = realiser.realise(res_d.ir, source_state=st_dbl).text.lower()
    assert txt_d.count("my") == 1
    assert "my hand" in txt_d

    # Inflected Oceanic Poss=Al classifier round-trip
    st_clf = _make_base_state(
        possession_locus="head", alienability_distinction=True,
        with_poss_affixes=True, with_al_classifier=True, inflected_al_classifier=True, with_articles=False,
    )
    idx_clf = ReverseIndex.build(st_clf)
    res_c = analyser.analyse("Mi vid koni kanm.", st_clf, reverse_index=idx_clf)
    txt_c = realiser.realise(res_c.ir, source_state=st_clf).text.lower()
    assert "my dog" in txt_c


# ── N1-2: Reciprocal Voice & Reflexive/Reciprocal Pronouns ───────────────────


def test_n1_2_mwe_collapses_reciprocals_and_reflexives() -> None:
    norm = MWENormaliser()

    # "They see each other."
    p_recip = RawUDParse(
        tokens=[
            RawUDToken(token_id=0, text="They", lemma="they", upos="PRON", head_id=1, dep_rel="nsubj", features={"Person": "3", "Number": "Plur"}),
            RawUDToken(token_id=1, text="see", lemma="see", upos="VERB", head_id=-1, dep_rel="root", features={"Tense": "Pres"}),
            RawUDToken(token_id=2, text="each", lemma="each", upos="DET", head_id=3, dep_rel="det"),
            RawUDToken(token_id=3, text="other", lemma="other", upos="ADJ", head_id=1, dep_rel="obj"),
        ],
        raw_text="They see each other.",
    )
    ir_recip = norm.normalise(p_recip)
    obj_r = next(t for t in ir_recip.tokens if t.dep_rel == "obj")
    assert obj_r.concept_id == "each_other|PRON"
    assert obj_r.pos == "PRON"
    assert obj_r.features.get("Recip") == "Yes"

    # "They spoke to each other." (prepositional reciprocal)
    p_obl = RawUDParse(
        tokens=[
            RawUDToken(token_id=0, text="They", lemma="they", upos="PRON", head_id=1, dep_rel="nsubj", features={"Person": "3", "Number": "Plur"}),
            RawUDToken(token_id=1, text="spoke", lemma="speak", upos="VERB", head_id=-1, dep_rel="root", features={"Tense": "Past"}),
            RawUDToken(token_id=2, text="to", lemma="to", upos="ADP", head_id=1, dep_rel="prep"),
            RawUDToken(token_id=3, text="each", lemma="each", upos="DET", head_id=4, dep_rel="det"),
            RawUDToken(token_id=4, text="other", lemma="other", upos="ADJ", head_id=2, dep_rel="pobj"),
        ],
        raw_text="They spoke to each other.",
    )
    ir_obl = norm.normalise(p_obl)
    rc_obl = next(t for t in ir_obl.tokens if t.concept_id == "each_other|PRON")
    assert rc_obl.dep_rel == "iobj"
    assert rc_obl.semantic_role == "Recipient"
    assert rc_obl.features.get("Recip") == "Yes"

    # "You saw yourself." -> singular Number, NOT underspecified!
    p_refl = RawUDParse(
        tokens=[
            RawUDToken(token_id=0, text="You", lemma="you", upos="PRON", head_id=1, dep_rel="nsubj", features={"Person": "2"}, underspecified_features=["Number"]),
            RawUDToken(token_id=1, text="saw", lemma="see", upos="VERB", head_id=-1, dep_rel="root", features={"Tense": "Past"}),
            RawUDToken(token_id=2, text="yourself", lemma="yourself", upos="PRON", head_id=1, dep_rel="obj", features={"Person": "2"}, underspecified_features=["Number"]),
        ],
        raw_text="You saw yourself.",
    )
    ir_refl = norm.normalise(p_refl)
    self_tok = next(t for t in ir_refl.tokens if t.dep_rel == "obj")
    assert self_tok.concept_id == "self|PRON"
    assert self_tok.features.get("Reflex") == "Yes"
    assert self_tok.features.get("Number") == "Sing"
    assert "Number" not in self_tok.underspecified_features


def test_n1_2_verbal_voice_and_subordinate_clauses_and_fallback() -> None:
    gen = ConlangGenerator()

    ir_recip_main = SentenceIR(
        tokens=[
            TokenIR(token_id=0, head_id=-1, dep_rel="root", concept_id="see|VERB", pos="VERB", features={"Tense": "Pres"}),
            TokenIR(token_id=1, head_id=0, dep_rel="nsubj", concept_id="they|PRON", pos="PRON", features={"Person": "3", "Number": "Plur"}),
            TokenIR(token_id=2, head_id=0, dep_rel="obj", concept_id="each_other|PRON", pos="PRON", features={"Recip": "Yes", "Person": "3", "Number": "Plur"}),
        ],
        root_id=0,
    )
    ir_recip_sub = SentenceIR(
        tokens=[
            TokenIR(token_id=0, head_id=-1, dep_rel="root", concept_id="know|VERB", pos="VERB", features={"Tense": "Pres"}),
            TokenIR(token_id=1, head_id=0, dep_rel="nsubj", concept_id="i|PRON", pos="PRON", features={"Person": "1", "Number": "Sing"}),
            TokenIR(token_id=2, head_id=0, dep_rel="ccomp", concept_id="see|VERB", pos="VERB", features={"Tense": "Pres"}),
            TokenIR(token_id=3, head_id=2, dep_rel="mark", concept_id="that|SCONJ", pos="SCONJ"),
            TokenIR(token_id=4, head_id=2, dep_rel="nsubj", concept_id="they|PRON", pos="PRON", features={"Person": "3", "Number": "Plur"}),
            TokenIR(token_id=5, head_id=2, dep_rel="obj", concept_id="each_other|PRON", pos="PRON", features={"Recip": "Yes", "Person": "3", "Number": "Plur"}),
        ],
        root_id=0,
    )
    ir_refl_sub = SentenceIR(
        tokens=[
            TokenIR(token_id=0, head_id=-1, dep_rel="root", concept_id="think|VERB", pos="VERB", features={"Tense": "Pres"}),
            TokenIR(token_id=1, head_id=0, dep_rel="nsubj", concept_id="she|PRON", pos="PRON", features={"Person": "3", "Number": "Sing", "Gender": "Fem"}),
            TokenIR(token_id=2, head_id=0, dep_rel="ccomp", concept_id="see|VERB", pos="VERB", features={"Tense": "Past"}),
            TokenIR(token_id=3, head_id=2, dep_rel="mark", concept_id="that|SCONJ", pos="SCONJ"),
            TokenIR(token_id=4, head_id=2, dep_rel="nsubj", concept_id="he|PRON", pos="PRON", features={"Person": "3", "Number": "Sing", "Gender": "Masc"}),
            TokenIR(token_id=5, head_id=2, dep_rel="obj", concept_id="self|PRON", pos="PRON", features={"Reflex": "Yes", "Person": "3", "Number": "Sing", "Gender": "Masc"}),
        ],
        root_id=0,
    )
    ir_give_recip = SentenceIR(
        tokens=[
            TokenIR(token_id=0, head_id=-1, dep_rel="root", concept_id="give|VERB", pos="VERB", features={"Tense": "Past"}),
            TokenIR(token_id=1, head_id=0, dep_rel="nsubj", concept_id="they|PRON", pos="PRON", features={"Person": "3", "Number": "Plur"}),
            TokenIR(token_id=2, head_id=0, dep_rel="obj", concept_id="gift|NOUN", pos="NOUN", features={"Number": "Sing"}),
            TokenIR(token_id=3, head_id=0, dep_rel="iobj", concept_id="each_other|PRON", pos="PRON", semantic_role="Recipient", features={"Recip": "Yes", "Person": "3", "Number": "Plur"}),
        ],
        root_id=0,
    )

    # Synthetic Voice=Recip & Voice=Refl
    st_syn = _make_base_state(with_refl_voice=True, with_recip_voice=True, with_articles=False)
    out_rm = gen.generate(ir_recip_main, st_syn)
    assert "vidre" in out_rm.text.lower()
    assert "top" not in out_rm.text.lower()

    out_rs = gen.generate(ir_recip_sub, st_syn)
    assert "vidre" in out_rs.text.lower()
    assert "top" not in out_rs.text.lower()

    out_rfs = gen.generate(ir_refl_sub, st_syn)
    assert "vidseta" in out_rfs.text.lower()
    assert "ken" not in out_rfs.text.lower()

    out_gr = gen.generate(ir_give_recip, st_syn)
    assert "darreta" in out_gr.text.lower()
    assert "top" not in out_gr.text.lower()

    # Analytic Voice=Recip & Voice=Refl markers
    st_ana = _make_base_state(with_refl_voice=True, with_recip_voice=True, analytic_voice_markers=True, with_articles=False)
    out_ana_r = gen.generate(ir_recip_main, st_ana)
    assert "re" in out_ana_r.text.lower().split()
    assert "top" not in out_ana_r.text.lower()

    # Pronominal fallback (no verbal Voice=Recip/Refl), including possessive-inflected self-1SG.POSS
    st_pron = _make_base_state(with_self_poss=True, with_articles=False)
    out_fb_recip = gen.generate(ir_recip_main, st_pron)
    assert "topm" in out_fb_recip.text.lower()

    ir_i_see_myself = SentenceIR(
        tokens=[
            TokenIR(token_id=0, head_id=-1, dep_rel="root", concept_id="see|VERB", pos="VERB", features={"Tense": "Pres"}),
            TokenIR(token_id=1, head_id=0, dep_rel="nsubj", concept_id="i|PRON", pos="PRON", features={"Person": "1", "Number": "Sing"}),
            TokenIR(token_id=2, head_id=0, dep_rel="obj", concept_id="self|PRON", pos="PRON", features={"Reflex": "Yes", "Person": "1", "Number": "Sing"}),
        ],
        root_id=0,
    )
    out_fb_self = gen.generate(ir_i_see_myself, st_pron)
    assert "kenmni" in out_fb_self.text.lower()


def test_n1_2_analyser_and_realiser_round_trips_and_no_syncretism_prompt() -> None:
    analyser = ConlangAnalyser()
    realiser = EnglishRealiser()

    # Verbal Voice=Recip & Voice=Refl round-trip
    st_syn = _make_base_state(with_refl_voice=True, with_recip_voice=True, with_articles=False)
    idx_syn = ReverseIndex.build(st_syn)
    r_recip = analyser.analyse("La vidre.", st_syn, reverse_index=idx_syn)
    assert "each other" in realiser.realise(r_recip.ir, source_state=st_syn).text.lower()

    r_refl_f = analyser.analyse("Si vidse.", st_syn, reverse_index=idx_syn)
    assert "herself" in realiser.realise(r_refl_f.ir, source_state=st_syn).text.lower()

    r_refl_n = analyser.analyse("So vidse.", st_syn, reverse_index=idx_syn)
    assert "itself" in realiser.realise(r_refl_n.ir, source_state=st_syn).text.lower()

    # Standalone each_other|PRON / self|PRON: no false syncretism prompt & clean subject assignment
    st_pron = _make_base_state(with_articles=False)
    idx_pron = ReverseIndex.build(st_pron)
    r_eo = analyser.analyse("La vid top.", st_pron, reverse_index=idx_pron, disambiguation_mode="prompt_payload")
    assert not [p for p in r_eo.unresolved_prompts if p.kind == "morphosyntactic_syncretism"]
    assert realiser.realise(r_eo.ir, source_state=st_pron).text.lower() == "they see each other."

    r_sf = analyser.analyse("Si vid ken.", st_pron, reverse_index=idx_pron, disambiguation_mode="prompt_payload")
    assert not [p for p in r_sf.unresolved_prompts if p.kind == "morphosyntactic_syncretism"]
    assert realiser.realise(r_sf.ir, source_state=st_pron).text.lower() == "she sees herself."


@pytest.mark.skipif(not spacy_model_is_installed("en_core_web_md"), reason="spaCy en_core_web_md not installed")
def test_n1_2_live_spacy_reciprocal_and_yourself() -> None:
    parser = SpacyParserAdapter(model_name="en_core_web_md")
    norm = MWENormaliser()

    parses_eo = parser.parse("They see each other.")
    ir_eo = norm.normalise(parses_eo[0])
    assert any(t.concept_id == "each_other|PRON" and t.features.get("Recip") == "Yes" for t in ir_eo.tokens)

    parses_oa = parser.parse("The warriors fought one another.")
    ir_oa = norm.normalise(parses_oa[0])
    assert any(t.concept_id == "each_other|PRON" and t.features.get("Recip") == "Yes" for t in ir_oa.tokens)

    parses_ys = parser.parse("You saw yourself.")
    ir_ys = norm.normalise(parses_ys[0])
    ys_tok = next(t for t in ir_ys.tokens if t.dep_rel == "obj")
    assert ys_tok.concept_id == "self|PRON"
    assert ys_tok.features.get("Number") == "Sing"
    assert "Number" not in ys_tok.underspecified_features
