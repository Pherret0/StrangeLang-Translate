"""Phase 4 Tier 2 tests covering N2-1 through N2-10."""

from __future__ import annotations

from strangelang_translate.models.lexicon import Lexeme
from strangelang_translate.models.morphosyntax import AffixRule, MorphParadigm, SyntaxProfile
from strangelang_translate.models.phonology import PhonologyConfig
from strangelang_translate.models.state import LanguageMetadata, LanguageState
from strangelang_translate.models.stem_mutations import build_preset_stem_mutation
from strangelang_translate.translation.analyser import ConlangAnalyser, ReverseIndex
from strangelang_translate.translation.disambiguation import AsymmetryDetector
from strangelang_translate.translation.generator import ConlangGenerator
from strangelang_translate.translation.ir import SentenceIR, TokenIR
from strangelang_translate.translation.realiser import EnglishRealiser


def _base_state(syntax_overrides: dict | None = None, *, extra_verb_affixes: list[AffixRule] | None = None, extra_noun_affixes: list[AffixRule] | None = None, extra_lex: dict[str, Lexeme] | None = None, extra_markers: dict[str, str] | None = None, extra_paradigms: dict[str, MorphParadigm] | None = None, stem_mutations_noun: list | None = None, stem_mutations_verb: list | None = None) -> LanguageState:
    lexicon: dict[str, Lexeme] = {
        "lex_i": Lexeme(lexeme_id="lex_i", ipa=["m", "i"], pos="PRON", concepts=["i|PRON"], inherent_features={"Person": "1", "Number": "Sing"}, frequency=7.0),
        "lex_you": Lexeme(lexeme_id="lex_you", ipa=["t", "u"], pos="PRON", concepts=["you|PRON"], inherent_features={"Person": "2", "Number": "Sing"}, frequency=7.0),
        "lex_you_f": Lexeme(lexeme_id="lex_you_f", ipa=["v", "o", "s"], pos="PRON", concepts=["you|PRON"], inherent_features={"Person": "2", "Number": "Sing", "Polite": "Form"}, register="formal", frequency=6.5),
        "lex_he": Lexeme(lexeme_id="lex_he", ipa=["s", "a"], pos="PRON", concepts=["he|PRON"], inherent_features={"Person": "3", "Number": "Sing", "Gender": "Masc"}, frequency=7.0),
        "lex_she": Lexeme(lexeme_id="lex_she", ipa=["s", "i"], pos="PRON", concepts=["she|PRON"], inherent_features={"Person": "3", "Number": "Sing", "Gender": "Fem"}, frequency=7.0),
        "lex_it": Lexeme(lexeme_id="lex_it", ipa=["s", "o"], pos="PRON", concepts=["it|PRON"], inherent_features={"Person": "3", "Number": "Sing", "Gender": "Neut"}, frequency=7.0),
        "lex_they": Lexeme(lexeme_id="lex_they", ipa=["l", "a"], pos="PRON", concepts=["they|PRON"], inherent_features={"Person": "3", "Number": "Plur"}, frequency=7.0),
        "lex_dog": Lexeme(lexeme_id="lex_dog", ipa=["k", "a", "n"], pos="NOUN", concepts=["dog|NOUN"], frequency=6.0),
        "lex_sword": Lexeme(lexeme_id="lex_sword", ipa=["p", "a", "t", "a"], pos="NOUN", concepts=["sword|NOUN"], frequency=6.0),
        "lex_water": Lexeme(lexeme_id="lex_water", ipa=["a", "k", "u"], pos="NOUN", concepts=["water|NOUN"], frequency=6.0),
        "lex_man": Lexeme(lexeme_id="lex_man", ipa=["p", "a", "l"], pos="NOUN", concepts=["man|NOUN"], frequency=6.0),
        "lex_house": Lexeme(lexeme_id="lex_house", ipa=["k", "a", "s"], pos="NOUN", concepts=["house|NOUN"], frequency=6.0),
        "lex_rain_n": Lexeme(lexeme_id="lex_rain_n", ipa=["p", "l", "u", "v"], pos="NOUN", concepts=["rain|NOUN"], frequency=5.5),
        "lex_sky": Lexeme(lexeme_id="lex_sky", ipa=["k", "e", "l"], pos="NOUN", concepts=["sky|NOUN"], frequency=5.5),
        "lex_big": Lexeme(lexeme_id="lex_big", ipa=["m", "a", "g"], pos="ADJ", concepts=["big|ADJ"], frequency=6.0),
        "lex_two": Lexeme(lexeme_id="lex_two", ipa=["d", "u", "o"], pos="NUM", concepts=["two|NUM"], frequency=6.5),
        "lex_see": Lexeme(lexeme_id="lex_see", ipa=["v", "i", "d"], pos="VERB", concepts=["see|VERB"], frequency=6.5),
        "lex_eat": Lexeme(lexeme_id="lex_eat", ipa=["e", "t", "a"], pos="VERB", concepts=["eat|VERB"], frequency=6.2),
        "lex_run": Lexeme(lexeme_id="lex_run", ipa=["k", "u", "r"], pos="VERB", concepts=["run|VERB"], frequency=6.0),
        "lex_fall": Lexeme(lexeme_id="lex_fall", ipa=["k", "a", "d"], pos="VERB", concepts=["fall|VERB"], frequency=6.0),
        "lex_make": Lexeme(lexeme_id="lex_make", ipa=["f", "a", "k"], pos="VERB", concepts=["make|VERB"], frequency=6.5),
        "lex_give": Lexeme(lexeme_id="lex_give", ipa=["d", "a", "r"], pos="VERB", concepts=["give|VERB"], frequency=6.5),
        "lex_rain_v": Lexeme(lexeme_id="lex_rain_v", ipa=["p", "l", "u"], pos="VERB", concepts=["rain|VERB"], frequency=5.5),
        "lex_be": Lexeme(lexeme_id="lex_be", ipa=["e", "s"], pos="VERB", concepts=["be|VERB"], frequency=7.0),
        "lex_have": Lexeme(lexeme_id="lex_have", ipa=["h", "a", "b"], pos="VERB", concepts=["have|VERB"], frequency=6.8),
        "lex_in": Lexeme(lexeme_id="lex_in", ipa=["i", "n"], pos="ADP", concepts=["in|ADP"], frequency=7.0),
        "lex_at": Lexeme(lexeme_id="lex_at", ipa=["a", "t"], pos="ADP", concepts=["at|ADP"], frequency=7.0),
        "lex_for": Lexeme(lexeme_id="lex_for", ipa=["p", "r", "o"], pos="ADP", concepts=["for|ADP"], frequency=7.0),
        "lex_with": Lexeme(lexeme_id="lex_with", ipa=["k", "u", "m"], pos="ADP", concepts=["with|ADP"], frequency=7.0),
        "lex_of": Lexeme(lexeme_id="lex_of", ipa=["d", "e"], pos="ADP", concepts=["of|ADP"], frequency=7.0),
        "lex_the": Lexeme(lexeme_id="lex_the", ipa=["d", "e", "t"], pos="DET", concepts=["the|DET"], frequency=7.0),
        "lex_a": Lexeme(lexeme_id="lex_a", ipa=["u", "n"], pos="DET", concepts=["a|DET"], frequency=7.0),
        "lex_not": Lexeme(lexeme_id="lex_not", ipa=["n", "e"], pos="PART", concepts=["not|PART"], frequency=7.0),
        "lex_and": Lexeme(lexeme_id="lex_and", ipa=["e", "t"], pos="CCONJ", concepts=["and|CCONJ"], frequency=7.0),
        "lex_because": Lexeme(lexeme_id="lex_because", ipa=["k", "a", "r"], pos="SCONJ", concepts=["because|SCONJ"], frequency=6.5),
        "lex_rep_adv": Lexeme(lexeme_id="lex_rep_adv", ipa=["r", "e", "p", "o"], pos="ADV", concepts=["reportedly|ADV"], frequency=5.0),
        "lex_surp_adv": Lexeme(lexeme_id="lex_surp_adv", ipa=["s", "u", "r", "p"], pos="ADV", concepts=["surprisingly|ADV"], frequency=5.0),
        "lex_please": Lexeme(lexeme_id="lex_please", ipa=["p", "l", "i", "z"], pos="INTJ", concepts=["please|INTJ"], frequency=5.0),
    }
    if extra_lex:
        lexicon.update(extra_lex)

    noun_affs = [
        AffixRule(rule_id="c_nom", position="suffix", slot=1, ipa=[], features={"Case": "Nom"}, gloss_label="NOM"),
        AffixRule(rule_id="c_acc", position="suffix", slot=1, ipa=["m"], features={"Case": "Acc"}, gloss_label="ACC"),
        AffixRule(rule_id="c_gen", position="suffix", slot=1, ipa=["s"], features={"Case": "Gen"}, gloss_label="GEN"),
        AffixRule(rule_id="c_erg", position="suffix", slot=1, ipa=["z"], features={"Case": "Erg"}, gloss_label="ERG"),
        AffixRule(rule_id="c_abs", position="suffix", slot=1, ipa=[], features={"Case": "Abs"}, gloss_label="ABS"),
        AffixRule(rule_id="c_loc", position="suffix", slot=1, ipa=["l"], features={"Case": "Loc"}, gloss_label="LOC"),
        AffixRule(rule_id="c_com", position="suffix", slot=1, ipa=["w"], features={"Case": "Com"}, gloss_label="COM"),
        AffixRule(rule_id="c_ins", position="suffix", slot=1, ipa=["i", "n"], features={"Case": "Ins"}, gloss_label="INS"),
        AffixRule(rule_id="c_ben", position="suffix", slot=1, ipa=["b", "e"], features={"Case": "Ben"}, gloss_label="BEN"),
        AffixRule(rule_id="n_pl", position="suffix", slot=2, ipa=["r"], features={"Number": "Plur"}, gloss_label="PL"),
    ]
    if extra_noun_affixes:
        noun_affs.extend(extra_noun_affixes)

    verb_affs = [
        AffixRule(rule_id="v_prs", position="suffix", slot=1, ipa=[], features={"Tense": "Pres"}, gloss_label="PRS"),
        AffixRule(rule_id="v_pst", position="suffix", slot=1, ipa=["t", "a"], features={"Tense": "Past"}, gloss_label="PST"),
    ]
    if extra_verb_affixes:
        verb_affs.extend(extra_verb_affixes)

    paradigms: dict[str, MorphParadigm] = {
        "n_def": MorphParadigm(
            paradigm_id="n_def", pos="NOUN", inflection_class="default",
            affixes=noun_affs, stem_mutations=list(stem_mutations_noun or []),
        ),
        "v_def": MorphParadigm(
            paradigm_id="v_def", pos="VERB", inflection_class="default",
            affixes=verb_affs, stem_mutations=list(stem_mutations_verb or []),
        ),
    }
    if extra_paradigms:
        paradigms.update(extra_paradigms)

    markers = {
        "Definiteness=Def": "lex_the",
        "Definiteness=Ind": "lex_a",
        "Polarity=Neg": "lex_not",
        "Role=Location": "lex_in",
        "Role=Beneficiary": "lex_for",
        "Role=Instrument": "lex_with",
        "Role=Comitative": "lex_with",
        "Role=Possessor": "lex_of",
    }
    if extra_markers:
        markers.update(extra_markers)

    syntax = SyntaxProfile(analytic_markers=markers, **(syntax_overrides or {}))
    return LanguageState(
        metadata=LanguageMetadata(node_id="t2", name="Tier2Lang", checkpoint=0),
        phonology=PhonologyConfig(
            vowels=["a", "e", "i", "o", "u", "ɛ", "ø", "y", "ɑ", "ɔ", "œ", "ʊ", "ʏ", "ɪ", "æ"],
            consonants=["b", "d", "f", "g", "ɡ", "h", "k", "l", "m", "n", "p", "r", "s", "t", "v", "w", "x", "z", "θ", "ð", "ɣ", "pː", "tː", "kː"],
            orthography_mode="romanisation",
        ),
        lexicon=lexicon,
        paradigms=paradigms,
        syntax=syntax,
    )


def test_n2_1_evidentiality_mirativity_cues_prompts_and_round_trip() -> None:
    st = _base_state(
        {"evidentiality_system": "five_way", "mirativity": True},
        extra_verb_affixes=[
            AffixRule(rule_id="ev_vis", position="suffix", slot=3, ipa=[], features={"Evident": "Vis"}, gloss_label="EV.VIS"),
            AffixRule(rule_id="ev_rep", position="suffix", slot=3, ipa=["r", "e", "p"], features={"Evident": "Rep"}, gloss_label="EV.REP"),
            AffixRule(rule_id="ev_inf", position="suffix", slot=3, ipa=["i", "n", "f"], features={"Evident": "Inf"}, gloss_label="EV.INF"),
            AffixRule(rule_id="mir_y", position="suffix", slot=4, ipa=["m", "i", "r"], features={"Mirative": "Yes"}, gloss_label="MIR"),
        ],
    )
    ir = SentenceIR(
        tokens=[
            TokenIR(token_id=0, head_id=-1, dep_rel="root", concept_id="see|VERB", pos="VERB", features={"Tense": "Past"}),
            TokenIR(token_id=1, head_id=0, dep_rel="nsubj", concept_id="she|PRON", pos="PRON", features={"Person": "3", "Number": "Sing"}),
            TokenIR(token_id=2, head_id=0, dep_rel="obj", concept_id="dog|NOUN", pos="NOUN", features={"Number": "Sing", "Definiteness": "Def"}),
            TokenIR(token_id=3, head_id=0, dep_rel="advmod", concept_id="reportedly|ADV", pos="ADV"),
            TokenIR(token_id=4, head_id=0, dep_rel="advmod", concept_id="surprisingly|ADV", pos="ADV"),
        ],
        root_id=0,
    )
    out = ConlangGenerator().generate(ir, st)
    assert "vidtarepmir" in out.text.lower()
    assert "repo" not in out.text.lower()
    assert "surp" not in out.text.lower()

    # Silent-default prompt emitted when Evident is unspecified
    ir_plain = SentenceIR(
        tokens=[TokenIR(token_id=0, head_id=-1, dep_rel="root", concept_id="see|VERB", pos="VERB", features={"Tense": "Pres"})],
        root_id=0,
    )
    prompts = AsymmetryDetector.detect_for_conlang(ir_plain, st)
    ev_p = [p for p in prompts if p.category == "evidentiality"]
    assert ev_p and ev_p[0].severity == "silent_default" and ev_p[0].recommended_option_id == "Evident=Vis"

    # Reverse analysis + English realisation recovers 'reportedly' & 'surprisingly'
    idx = ReverseIndex.build(st)
    ana = ConlangAnalyser().analyse("Si vidtarepmir kanm.", st, reverse_index=idx)
    eng = EnglishRealiser().realise(ana.ir, source_state=st).text.lower()
    assert "reportedly" in eng and "surprisingly" in eng


def test_n2_2_classifiers_and_transnumeral_and_verbal_objclass() -> None:
    st_num = _base_state(
        {"classifier_system": "numeral", "countability_system": "transnumeral"},
        extra_lex={
            "lex_clf_anim": Lexeme(lexeme_id="lex_clf_anim", ipa=["h", "i", "k"], pos="PART", concepts=["clf_anim|PART"]),
            "lex_clf_long": Lexeme(lexeme_id="lex_clf_long", ipa=["p", "o", "n"], pos="PART", concepts=["clf_long|PART"]),
        },
        extra_markers={"Clf=ANIM": "lex_clf_anim", "Clf=LONG": "lex_clf_long"},
    )
    ir_two_dogs = SentenceIR(
        tokens=[
            TokenIR(token_id=0, head_id=-1, dep_rel="root", concept_id="see|VERB", pos="VERB", features={"Tense": "Pres"}),
            TokenIR(token_id=1, head_id=0, dep_rel="nsubj", concept_id="i|PRON", pos="PRON", features={"Person": "1", "Number": "Sing"}),
            TokenIR(token_id=2, head_id=0, dep_rel="obj", concept_id="dog|NOUN", pos="NOUN", features={"Number": "Plur"}),
            TokenIR(token_id=3, head_id=2, dep_rel="nummod", concept_id="two|NUM", pos="NUM"),
        ],
        root_id=0,
    )
    out_d = ConlangGenerator().generate(ir_two_dogs, st_num)
    assert "duo hik kanm" in out_d.text.lower()  # transnumeral suppresses Plur '-r'

    # Verbal ObjClass agreement
    st_vclf = _base_state(
        {"classifier_system": "verbal"},
        extra_verb_affixes=[
            AffixRule(rule_id="oc_long", position="suffix", slot=3, ipa=["l", "o"], features={"ObjClass": "LONG"}, gloss_label="CLF.LONG"),
        ],
    )
    ir_sword = SentenceIR(
        tokens=[
            TokenIR(token_id=0, head_id=-1, dep_rel="root", concept_id="see|VERB", pos="VERB", features={"Tense": "Pres"}),
            TokenIR(token_id=1, head_id=0, dep_rel="nsubj", concept_id="i|PRON", pos="PRON", features={"Person": "1", "Number": "Sing"}),
            TokenIR(token_id=2, head_id=0, dep_rel="obj", concept_id="sword|NOUN", pos="NOUN", features={"Number": "Sing"}),
        ],
        root_id=0,
    )
    assert "vidlo" in ConlangGenerator().generate(ir_sword, st_vclf).text.lower()


def test_n2_3_antipassive_and_applicative() -> None:
    st = _base_state(
        {"alignment": "erg_abs"},
        extra_verb_affixes=[
            AffixRule(rule_id="v_antip", position="suffix", slot=2, ipa=["a", "p"], features={"Voice": "Antip"}, gloss_label="ANTIP"),
            AffixRule(rule_id="v_aben", position="suffix", slot=2, ipa=["b", "n"], features={"Voice": "ApplBen"}, gloss_label="APPL.BEN"),
        ],
    )
    # Antipassive promotes Erg subject to Abs and demotes indefinite object to Ins
    ir_ap = SentenceIR(
        tokens=[
            TokenIR(token_id=0, head_id=-1, dep_rel="root", concept_id="see|VERB", pos="VERB", features={"Tense": "Pres"}),
            TokenIR(token_id=1, head_id=0, dep_rel="nsubj", concept_id="man|NOUN", pos="NOUN", features={"Number": "Sing"}),
            TokenIR(token_id=2, head_id=0, dep_rel="obj", concept_id="dog|NOUN", pos="NOUN", features={"Number": "Sing", "Definiteness": "Ind"}),
        ],
        root_id=0,
    )
    out_ap = ConlangGenerator().generate(ir_ap, st)
    assert "vidap" in out_ap.text.lower()
    assert "palz" not in out_ap.text.lower()  # not Erg
    assert "kanin" in out_ap.text.lower()  # demoted to Ins

    # Benefactive applicative promotes Beneficiary oblique to direct object without 'for' preposition
    ir_ben = SentenceIR(
        tokens=[
            TokenIR(token_id=0, head_id=-1, dep_rel="root", concept_id="make|VERB", pos="VERB", features={"Tense": "Pres"}),
            TokenIR(token_id=1, head_id=0, dep_rel="nsubj", concept_id="i|PRON", pos="PRON", features={"Person": "1", "Number": "Sing"}),
            TokenIR(token_id=2, head_id=0, dep_rel="obl", concept_id="man|NOUN", pos="NOUN", semantic_role="Beneficiary", features={"Number": "Sing"}),
        ],
        root_id=0,
    )
    out_ben = ConlangGenerator().generate(ir_ben, st)
    assert "fakbn" in out_ben.text.lower()
    assert "pro" not in out_ben.text.lower().split()


def test_n2_4_switch_reference_converb_and_svc() -> None:
    st_sr = _base_state(
        {"clause_chaining": "switch_reference"},
        extra_verb_affixes=[
            AffixRule(rule_id="v_ss", position="suffix", slot=2, ipa=["s", "s"], features={"SwitchRef": "SS"}, gloss_label="SS"),
            AffixRule(rule_id="v_ds", position="suffix", slot=2, ipa=["d", "s"], features={"SwitchRef": "DS"}, gloss_label="DS"),
        ],
    )
    ir_ss = SentenceIR(
        tokens=[
            TokenIR(token_id=0, head_id=-1, dep_rel="root", concept_id="run|VERB", pos="VERB", features={"Tense": "Pres"}),
            TokenIR(token_id=1, head_id=0, dep_rel="nsubj", concept_id="he|PRON", pos="PRON", coref_group="g1", features={"Person": "3", "Number": "Sing"}),
            TokenIR(token_id=2, head_id=0, dep_rel="advcl", concept_id="see|VERB", pos="VERB", features={"Tense": "Pres"}),
            TokenIR(token_id=3, head_id=2, dep_rel="nsubj", concept_id="he|PRON", pos="PRON", coref_group="g1", features={"Person": "3", "Number": "Sing"}),
        ],
        root_id=0,
    )
    ir_ds = ir_ss.model_copy(deep=True)
    ir_ds.tokens[3].coref_group = "g2"
    ir_ds.tokens[3].concept_id = "she|PRON"
    assert "vidss" in ConlangGenerator().generate(ir_ss, st_sr).text.lower()
    assert "vidds" in ConlangGenerator().generate(ir_ds, st_sr).text.lower()

    # Converb SOV pre-main placement
    st_conv = _base_state(
        {"clause_order": "SOV", "clause_chaining": "converb"},
        extra_verb_affixes=[
            AffixRule(rule_id="v_cv", position="suffix", slot=2, ipa=["k", "o"], features={"VerbForm": "Conv"}, gloss_label="CONV"),
        ],
    )
    out_cv = ConlangGenerator().generate(ir_ss, st_conv)
    assert out_cv.text.lower().index("vidko") < out_cv.text.lower().index("kur")

    # SVC drops coordinator & co-referential subject
    st_svc = _base_state({"clause_chaining": "svc"})
    ir_svc = SentenceIR(
        tokens=[
            TokenIR(token_id=0, head_id=-1, dep_rel="root", concept_id="run|VERB", pos="VERB", features={"Tense": "Pres"}),
            TokenIR(token_id=1, head_id=0, dep_rel="nsubj", concept_id="he|PRON", pos="PRON", coref_group="g1", features={"Person": "3", "Number": "Sing"}),
            TokenIR(token_id=2, head_id=0, dep_rel="conj", concept_id="see|VERB", pos="VERB", features={"Tense": "Pres"}),
            TokenIR(token_id=3, head_id=2, dep_rel="cc", concept_id="and|CCONJ", pos="CCONJ"),
            TokenIR(token_id=4, head_id=2, dep_rel="nsubj", concept_id="he|PRON", pos="PRON", coref_group="g1", features={"Person": "3", "Number": "Sing"}),
        ],
        root_id=0,
    )
    out_svc = ConlangGenerator().generate(ir_svc, st_svc).text.lower().split()
    assert "et" not in out_svc
    assert out_svc.count("sa") == 1


def test_n2_5_specificity_double_definiteness_and_construct_state() -> None:
    st_dd = _base_state(
        {"double_definiteness": True, "specificity_marking": True, "construct_state": True},
        extra_noun_affixes=[
            AffixRule(rule_id="n_def", position="suffix", slot=3, ipa=["e", "n"], features={"Definiteness": "Def"}, gloss_label="DEF"),
            AffixRule(rule_id="n_cstr", position="suffix", slot=3, ipa=["a", "t"], features={"State": "Const"}, gloss_label="CSTR"),
        ],
        extra_lex={"lex_spec": Lexeme(lexeme_id="lex_spec", ipa=["s", "p", "e"], pos="PART", concepts=["spec|PART"])},
        extra_markers={"Specificity=Spec": "lex_spec"},
    )
    gen = ConlangGenerator()
    # Bare definite -> suffix only (no free 'det')
    ir_bare_def = SentenceIR(
        tokens=[
            TokenIR(token_id=0, head_id=-1, dep_rel="root", concept_id="see|VERB", pos="VERB"),
            TokenIR(token_id=1, head_id=0, dep_rel="nsubj", concept_id="dog|NOUN", pos="NOUN", features={"Definiteness": "Def"}),
        ],
        root_id=0,
    )
    out_bare = gen.generate(ir_bare_def, st_dd).text.lower()
    assert "det" not in out_bare.split() and "kanen" in out_bare

    # Modified definite -> BOTH free 'det' AND bound suffix '-en'
    ir_mod_def = ir_bare_def.model_copy(deep=True)
    ir_mod_def.tokens.append(TokenIR(token_id=2, head_id=1, dep_rel="amod", concept_id="big|ADJ", pos="ADJ"))
    out_mod = gen.generate(ir_mod_def, st_dd).text.lower()
    assert "det" in out_mod.split() and "kanen" in out_mod

    # Construct state suppresses free article on possessed head & marks State=Const
    ir_cstr = SentenceIR(
        tokens=[
            TokenIR(token_id=0, head_id=-1, dep_rel="root", concept_id="see|VERB", pos="VERB"),
            TokenIR(token_id=1, head_id=0, dep_rel="nsubj", concept_id="i|PRON", pos="PRON", features={"Person": "1", "Number": "Sing"}),
            TokenIR(token_id=2, head_id=0, dep_rel="obj", concept_id="house|NOUN", pos="NOUN", features={"Definiteness": "Def"}),
            TokenIR(token_id=3, head_id=2, dep_rel="nmod:poss", concept_id="man|NOUN", pos="NOUN", features={"Number": "Sing"}),
        ],
        root_id=0,
    )
    out_cstr = gen.generate(ir_cstr, st_dd).text.lower()
    assert "kasmat" in out_cstr and "det" not in out_cstr.split()

    # Silent-default specificity prompt on indefinite noun
    ir_ind = SentenceIR(
        tokens=[TokenIR(token_id=0, head_id=-1, dep_rel="root", concept_id="dog|NOUN", pos="NOUN", features={"Definiteness": "Ind"})],
        root_id=0,
    )
    sp_p = [p for p in AsymmetryDetector.detect_for_conlang(ir_ind, st_dd) if p.category == "specificity"]
    assert sp_p and sp_p[0].severity == "silent_default"


def test_n2_6_honorifics_tv_and_javanese() -> None:
    st_tv = _base_state(
        {"honorific_system": "tv_binary"},
        extra_verb_affixes=[
            AffixRule(rule_id="pol_f", position="suffix", slot=3, ipa=["f", "o"], features={"Polite": "Form"}, gloss_label="FORM"),
        ],
    )
    ir = SentenceIR(
        tokens=[
            TokenIR(token_id=0, head_id=-1, dep_rel="root", concept_id="see|VERB", pos="VERB"),
            TokenIR(token_id=1, head_id=0, dep_rel="nsubj", concept_id="you|PRON", pos="PRON", features={"Person": "2", "Number": "Sing"}),
            TokenIR(token_id=2, head_id=0, dep_rel="discourse", concept_id="please|INTJ", pos="INTJ"),
        ],
        root_id=0,
    )
    out = ConlangGenerator().generate(ir, st_tv).text.lower()
    assert "vos" in out and "vidfo" in out  # formal pronoun + formal verb affix!


def test_n2_7_topic_focus_cleft_and_discourse_particles() -> None:
    st = _base_state(
        {"clause_order": "topic_focus_verb", "topic_focus_marking": "topic_and_focus", "discourse_particles": True},
        extra_lex={
            "lex_top": Lexeme(lexeme_id="lex_top", ipa=["w", "a"], pos="PART", concepts=["top|PART"]),
            "lex_foc": Lexeme(lexeme_id="lex_foc", ipa=["g", "a"], pos="PART", concepts=["foc|PART"]),
            "lex_ex": Lexeme(lexeme_id="lex_ex", ipa=["y", "o"], pos="PART", concepts=["disc_excl|PART"]),
        },
        extra_markers={"InfoStruct=Top": "lex_top", "InfoStruct=Foc": "lex_foc", "Discourse=Excl": "lex_ex"},
    )
    ir = SentenceIR(
        tokens=[
            TokenIR(token_id=0, head_id=-1, dep_rel="root", concept_id="see|VERB", pos="VERB"),
            TokenIR(token_id=1, head_id=0, dep_rel="nsubj", concept_id="man|NOUN", pos="NOUN", features={"InfoStruct": "Top"}),
            TokenIR(token_id=2, head_id=0, dep_rel="obj", concept_id="dog|NOUN", pos="NOUN", features={"InfoStruct": "Foc"}),
        ],
        root_id=0,
        punctuation="!",
    )
    out = ConlangGenerator().generate(ir, st).text.lower()
    assert "wa" in out and "ga" in out and out.endswith("yo!")
    assert out.index("wa") < out.index("ga") < out.index("vid")


def test_n2_8_weather_strategies_suppress_dummy_it() -> None:
    ir = SentenceIR(
        tokens=[
            TokenIR(token_id=0, head_id=-1, dep_rel="root", concept_id="rain|VERB", pos="VERB"),
            TokenIR(token_id=1, head_id=0, dep_rel="nsubj", concept_id="it|PRON", pos="PRON", features={"Dummy": "Yes"}),
        ],
        root_id=0,
    )
    gen = ConlangGenerator()
    assert "so" not in gen.generate(ir, _base_state({"weather_strategy": "avalent"})).text.lower().split()
    out_arg = gen.generate(ir, _base_state({"weather_strategy": "argument"})).text.lower()
    assert "pluv" in out_arg and "kad" in out_arg and "so" not in out_arg.split()
    out_ap = gen.generate(ir, _base_state({"weather_strategy": "argument_predicate"})).text.lower()
    assert "kel" in out_ap and "plu" in out_ap
    out_amb = gen.generate(ir, _base_state({"weather_strategy": "ambient"})).text.lower()
    assert "fak" in out_amb and "pluv" in out_amb


def test_n2_9_stassen_possession_existentials_and_neg_existential() -> None:
    gen = ConlangGenerator()
    ir_have = SentenceIR(
        tokens=[
            TokenIR(token_id=0, head_id=-1, dep_rel="root", concept_id="have|VERB", pos="VERB"),
            TokenIR(token_id=1, head_id=0, dep_rel="nsubj", concept_id="man|NOUN", pos="NOUN"),
            TokenIR(token_id=2, head_id=0, dep_rel="obj", concept_id="dog|NOUN", pos="NOUN"),
        ],
        root_id=0,
    )
    out_loc = gen.generate(ir_have, _base_state({"predicative_possession": "locative"})).text.lower()
    assert "pall" in out_loc and "kan" in out_loc and "es" in out_loc
    out_with = gen.generate(ir_have, _base_state({"predicative_possession": "with"})).text.lower()
    assert "pal" in out_with and "kanw" in out_with and "es" in out_with

    # Suppletive negative existential (Turkish yok-style) + Freeze split
    st_ex = _base_state(
        {"existential_strategy": "freeze_split", "suppletive_neg_existential": True},
        extra_lex={
            "lex_var": Lexeme(lexeme_id="lex_var", ipa=["v", "a", "r"], pos="VERB", concepts=["exist|VERB"]),
            "lex_yok": Lexeme(lexeme_id="lex_yok", ipa=["y", "o", "k"], pos="VERB", concepts=["not_exist|VERB"]),
        },
        extra_markers={"Exist=Pos": "lex_var", "Exist=Neg": "lex_yok"},
    )
    ir_ex = SentenceIR(
        tokens=[
            TokenIR(token_id=0, head_id=-1, dep_rel="root", concept_id="be|VERB", pos="VERB", features={"Polarity": "Neg"}),
            TokenIR(token_id=1, head_id=0, dep_rel="expl", concept_id="there|ADV", pos="ADV", features={"Dummy": "Yes"}),
            TokenIR(token_id=2, head_id=0, dep_rel="attr", concept_id="dog|NOUN", pos="NOUN", features={"Definiteness": "Ind"}),
            TokenIR(token_id=3, head_id=0, dep_rel="obl", concept_id="house|NOUN", pos="NOUN", semantic_role="Location"),
        ],
        root_id=0,
    )
    out_ex = gen.generate(ir_ex, st_ex).text.lower()
    assert "yok" in out_ex and "ne" not in out_ex.split()
    assert out_ex.index("kasl") < out_ex.index("yok")  # location first in freeze split!

    # Round-trip analysis of suppletive negative existential -> "there is not"
    idx = ReverseIndex.build(st_ex)
    ana = ConlangAnalyser().analyse("Kasl yok kan.", st_ex, reverse_index=idx)
    eng = EnglishRealiser().realise(ana.ir, source_state=st_ex).text.lower()
    assert "there is not" in eng or "there is no" in eng


def test_n2_10_stem_mutations_forward_and_reversible_analysis() -> None:
    for preset, ipa_check, base_lex in [
        ("celtic_lenition", ["f", "a", "t", "a"], Lexeme(lexeme_id="sw", ipa=["p", "a", "t", "a"], pos="NOUN", concepts=["sword|NOUN"])),
        ("germanic_umlaut", ["f", "ɛ", "t"], Lexeme(lexeme_id="ft", ipa=["f", "a", "t"], pos="NOUN", concepts=["foot|NOUN"])),
        ("finnic_gradation", ["k", "a", "a"], Lexeme(lexeme_id="ka", ipa=["k", "a", "k", "a"], pos="NOUN", concepts=["cake|NOUN"])),
    ]:
        feats = {"Number": "Plur"} if preset == "germanic_umlaut" else {"Case": "Gen"}
        sm = build_preset_stem_mutation(preset, feats)
        par = MorphParadigm(paradigm_id="p_sm", pos="NOUN", inflection_class="default", affixes=[], stem_mutations=[sm])
        st = LanguageState(
            metadata=LanguageMetadata(node_id="sm", name="SMLang", checkpoint=0),
            phonology=PhonologyConfig(
                vowels=["a", "e", "i", "o", "u", "ɛ", "ø", "y"],
                consonants=["p", "t", "k", "f", "θ", "x", "b", "d", "v", "ð", "ɣ"],
                orthography_mode="romanisation",
            ),
            lexicon={base_lex.lexeme_id: base_lex},
            paradigms={"p_sm": par},
            syntax=SyntaxProfile(),
        )
        inf_ipa, gl = par.inflect(base_lex, feats)
        assert inf_ipa == ipa_check
        assert gl

        # Reversible lookup recovers original base stem and mutation features
        surf_orth = st.phonology.ipa_to_orthography(inf_ipa)
        idx = ReverseIndex.build(st)
        cands = idx.lookup_candidates(surf_orth, st)
        assert any(c.concept_id == base_lex.concepts[0] and all(c.features.get(k) == v for k, v in feats.items()) for c in cands)
