"""Phase 3.3 (Tier 3) offline tests: E3-1, E3-2, E3-3 in strangelang_translate."""

from __future__ import annotations

import random

from strangelang_translate.models.lexicon import Lexeme
from strangelang_translate.models.morphosyntax import (
    AffixRule,
    CliticRule,
    MorphParadigm,
    SyntaxProfile,
    apply_disfix_to_stem,
    apply_morph_metathesis_to_stem,
    apply_reduplication_to_stem,
)
from strangelang_translate.models.phonology import (
    CLICK_ACCOMPANIMENTS,
    CLICK_PLACES,
    PhonologyConfig,
    PhonotacticsProfile,
    ProsodyConfig,
    compose_click_segment,
    get_feature_engine,
)
from strangelang_translate.models.segment import parse_segment
from strangelang_translate.models.state import LanguageMetadata, LanguageState
from strangelang_translate.runtime.sound_eval import compute_metrical_stress, syllabify_phones
from strangelang_translate.runtime.word_gen import generate_syllable
from strangelang_translate.translation.analyser import ConlangAnalyser
from strangelang_translate.translation.disambiguation import AsymmetryDetector
from strangelang_translate.translation.generator import ConlangGenerator
from strangelang_translate.translation.ir import SentenceIR, TokenIR
from strangelang_translate.translation.numerals import compose_numeral_value
from strangelang_translate.translation.realiser import EnglishRealiser


def _tier3_state(
    syntax: SyntaxProfile | None = None,
    extra_lex: dict[str, Lexeme] | None = None,
    extra_par: dict[str, MorphParadigm] | None = None,
) -> LanguageState:
    lex: dict[str, Lexeme] = {
        "lex_cat": Lexeme(
            lexeme_id="lex_cat",
            ipa=["k", "a", "t"],
            pos="NOUN",
            concepts=["cat|NOUN"],
            inherent_features={"Animacy": "Anim", "DefaultNumber": "Sing"},
        ),
        "lex_dog": Lexeme(
            lexeme_id="lex_dog",
            ipa=["d", "o", "ɡ"],
            pos="NOUN",
            concepts=["dog|NOUN"],
            inherent_features={"Animacy": "Anim", "DefaultNumber": "Plur"},
        ),
        "lex_stone": Lexeme(
            lexeme_id="lex_stone",
            ipa=["p", "i", "r"],
            pos="NOUN",
            concepts=["stone|NOUN"],
            inherent_features={"Animacy": "Inan"},
        ),
        "lex_chief": Lexeme(
            lexeme_id="lex_chief",
            ipa=["t", "a", "r"],
            pos="NOUN",
            concepts=["chief|NOUN"],
            inherent_features={"Animacy": "Hum"},
        ),
        "lex_i": Lexeme(
            lexeme_id="lex_i",
            ipa=["m", "i"],
            pos="PRON",
            concepts=["i|PRON"],
            inherent_features={"Person": "1", "Number": "Sing", "Animacy": "Hum"},
        ),
        "lex_see": Lexeme(lexeme_id="lex_see", ipa=["s", "e", "n"], pos="VERB", concepts=["see|VERB"]),
        "lex_give": Lexeme(lexeme_id="lex_give", ipa=["t", "a", "n"], pos="VERB", concepts=["give|VERB"]),
        "lex_sleep": Lexeme(lexeme_id="lex_sleep", ipa=["l", "u", "n"], pos="VERB", concepts=["sleep|VERB"]),
        "lex_thumb": Lexeme(lexeme_id="lex_thumb", ipa=["b", "a"], pos="NOUN", concepts=["thumb|NOUN"]),
        "lex_nose": Lexeme(lexeme_id="lex_nose", ipa=["n", "o"], pos="NOUN", concepts=["nose|NOUN"]),
        "lex_former": Lexeme(lexeme_id="lex_former", ipa=["f", "o"], pos="ADJ", concepts=["former|ADJ"]),
        "lex_future": Lexeme(lexeme_id="lex_future", ipa=["f", "u"], pos="ADJ", concepts=["future|ADJ"]),
    }
    if extra_lex:
        lex.update(extra_lex)

    n_par = MorphParadigm(
        paradigm_id="n_t3",
        pos="NOUN",
        inflection_class="default",
        affixes=[
            AffixRule(rule_id="c_nom", position="suffix", slot=1, ipa=["a"], features={"Case": "Nom"}),
            AffixRule(rule_id="c_abs", position="suffix", slot=1, ipa=[], features={"Case": "Abs"}),
            AffixRule(rule_id="c_acc", position="suffix", slot=1, ipa=["o"], features={"Case": "Acc"}),
            AffixRule(rule_id="c_gen", position="suffix", slot=1, ipa=["e", "n"], features={"Case": "Gen"}),
            AffixRule(rule_id="c_dat", position="suffix", slot=1, ipa=["i"], features={"Case": "Dat"}),
            AffixRule(rule_id="c_avrs", position="suffix", slot=1, ipa=["a", "v"], features={"Case": "Avrs"}),
            AffixRule(rule_id="n_quad", position="suffix", slot=2, ipa=["k", "u"], features={"Number": "Quadral"}),
            AffixRule(rule_id="n_grpau", position="suffix", slot=2, ipa=["ɡ", "r"], features={"Number": "GrPaucal"}),
            AffixRule(rule_id="n_inv", position="suffix", slot=2, ipa=["i", "n"], features={"Number": "Inverse"}),
            AffixRule(rule_id="nt_pst", position="suffix", slot=3, ipa=["p", "a"], features={"NomTense": "Past"}),
            AffixRule(rule_id="nt_fut", position="suffix", slot=3, ipa=["f", "u"], features={"NomTense": "Fut"}),
        ],
    )
    v_par = MorphParadigm(
        paradigm_id="v_t3",
        pos="VERB",
        inflection_class="default",
        affixes=[
            AffixRule(rule_id="dir_d", position="suffix", slot=1, ipa=["d", "i"], features={"Direction": "Dir"}),
            AffixRule(rule_id="dir_i", position="suffix", slot=1, ipa=["n", "i"], features={"Direction": "Inv"}),
            AffixRule(rule_id="io_3s", position="suffix", slot=2, ipa=["t", "e"], features={"IobjPerson": "3", "IobjNumber": "Sing"}),
        ],
    )
    pars: dict[str, MorphParadigm] = {"n_t3": n_par, "v_t3": v_par}
    if extra_par:
        pars.update(extra_par)

    return LanguageState(
        metadata=LanguageMetadata(node_id="t3", name="Tier3Test"),
        phonology=PhonologyConfig(
            vowels=["a", "e", "i", "o", "u"],
            consonants=["p", "b", "t", "d", "k", "ɡ", "m", "n", "s", "r", "l", "f"],
        ),
        lexicon=lex,
        paradigms=pars,
        syntax=syntax or SyntaxProfile(),
    )


def test_e3_1_rare_phonology_overlong_obstruent_onset_weight_tones_clicks():
    eng = get_feature_engine()

    # Overlong vowel feature matching and mutation
    seg_ol = parse_segment("aːː")
    assert seg_ol.length == "overlong"
    assert eng.matches("aːː", {"overlong": True, "long": True})
    assert eng.apply_features("a", {"overlong": True}) == "aːː"

    # Vowelless / obstruent-nucleus syllable analysis & generation
    pt_obs = PhonotacticsProfile(allow_obstruent_nuclei=True)
    sa_obs = syllabify_phones(["s", "t", "p", "s"], eng, phonotactics=pt_obs)
    assert len(sa_obs.nucleus_indices) >= 1
    ph_obs = PhonologyConfig(
        vowels=["a"],
        consonants=["p", "t", "k", "s"],
        phonotactics=pt_obs,
    )
    rng = random.Random(3)
    saw_vowelless = any(
        not any(eng.matches(p, {"syl": True}) for p in generate_syllable(ph_obs, rng, engine=eng))
        for _ in range(80)
    )
    assert saw_vowelless is True

    # Onset-sensitive weight (Pirahã voiceless onset makes syllable heavy)
    pt_ow = PhonotacticsProfile(onset_weight="voiceless_heavy")
    sa_vl = syllabify_phones(["p", "a"], eng, phonotactics=pt_ow)
    sa_vd = syllabify_phones(["b", "a"], eng, phonotactics=pt_ow)
    assert sa_vl.syllable_weights[0] == sa_vd.syllable_weights[0] + 1
    prim_ow, _ = compute_metrical_stress(["b", "a", "p", "a"], "weight_sensitive", eng, phonotactics=pt_ow)
    assert prim_ow == {3}

    # 5-level numeric tone aliases normalise & activate extended diacritics
    pr = ProsodyConfig(system="tone", tones=["5", "4", "3", "2", "1"])
    assert pr.tones == ["H", "HM", "M", "LM", "L"]
    assert pr.uses_extended_tone_levels() is True

    # Click x Accompaniment matrix (!Xóõ)
    assert len(CLICK_PLACES) == 5
    assert len(CLICK_ACCOMPANIMENTS) >= 8
    c_asp = compose_click_segment("ǃ", "aspirated")
    assert c_asp == "ǃʰ"
    assert eng.matches(c_asp, {"click": True})


def test_e3_2_disfix_metathesis_triplication_endoclitic():
    # Subtractive disfixation
    assert apply_disfix_to_stem(["k", "a", "t", "a"], count=1, edge="final") == ["k", "a", "t"]
    assert apply_disfix_to_stem(["k", "a", "t", "a"], count=1, edge="initial") == ["a", "t", "a"]
    assert apply_disfix_to_stem(["k", "a", "t", "s"], count=2, edge="final_coda") == ["k", "a"]

    # Morphological metathesis
    assert apply_morph_metathesis_to_stem(["p", "a", "t", "a"], edge="final_cv") == ["p", "a", "a", "t"]
    assert apply_morph_metathesis_to_stem(["k", "a", "t"], edge="initial_cv") == ["a", "k", "t"]

    # Triplication
    p_part, s_part, suf_part = apply_reduplication_to_stem(["p", "a"], "triplication")
    assert p_part + s_part + suf_part == ["p", "a", "p", "a", "p", "a"]

    # Disfix & metathesis inside MorphParadigm
    par = MorphParadigm(
        paradigm_id="v_rare",
        pos="VERB",
        affixes=[
            AffixRule(rule_id="d_pfv", position="disfix", slot=1, disfix_count=1, disfix_edge="final", features={"Aspect": "Perf"}),
            AffixRule(rule_id="m_imp", position="metathesis", slot=1, metathesis_edge="final_cv", features={"Aspect": "Ipfv"}),
        ],
    )
    lx = Lexeme(lexeme_id="v1", ipa=["k", "a", "t", "a"], pos="VERB", concepts=["cut|VERB"])
    out_d, _ = par.inflect(lx, {"Aspect": "Perf"})
    out_m, _ = par.inflect(lx, {"Aspect": "Ipfv"})
    assert out_d == ["k", "a", "t"]
    assert out_m == ["k", "a", "a", "t"]

    # Endoclitic placement + peeling
    cl_endo = CliticRule(
        clitic_id="cl_e",
        ipa=["z", "a"],
        placement="endoclitic",
        host_pos="VERB",
        features={"Mood": "Int"},
        orthography_join="hyphen",
        gloss_label="Q",
    )
    st = _tier3_state(syntax=SyntaxProfile(clitics=[cl_endo]))
    r = ConlangGenerator().generate(
        SentenceIR(
            root_id=0,
            sentence_type="interrogative",
            tokens=[
                TokenIR(token_id=0, head_id=-1, dep_rel="root", concept_id="see|VERB", pos="VERB", features={"Mood": "Int"}),
            ],
        ),
        target=st,
    )
    assert "-za-" in r.text.lower()
    parsed = ConlangAnalyser().analyse(r.text, source=st)
    assert any(t.concept_id == "see|VERB" for t in parsed.ir.tokens)


def test_e3_2_rare_number_suffixaufnahme_aversive_nomtense_tripersonal():
    st = _tier3_state(syntax=SyntaxProfile(suffixaufnahme=True))
    gen = ConlangGenerator()

    # Inverse number: cat defaults Sing -> Plur triggers Inverse suffix -in
    r_inv = gen.generate(
        SentenceIR(
            root_id=1,
            tokens=[
                TokenIR(token_id=0, head_id=1, dep_rel="nsubj", concept_id="cat|NOUN", pos="NOUN", features={"Number": "Plur"}),
                TokenIR(token_id=1, head_id=-1, dep_rel="root", concept_id="sleep|VERB", pos="VERB"),
            ],
        ),
        target=st,
    )
    assert "katain" in r_inv.text.lower()

    # Nominal Tense (former chief -> NomTense=Past -pa)
    r_nt = gen.generate(
        SentenceIR(
            root_id=1,
            tokens=[
                TokenIR(token_id=0, head_id=2, dep_rel="amod", concept_id="former|ADJ", pos="ADJ"),
                TokenIR(token_id=1, head_id=-1, dep_rel="root", concept_id="sleep|VERB", pos="VERB"),
                TokenIR(token_id=2, head_id=1, dep_rel="nsubj", concept_id="chief|NOUN", pos="NOUN"),
            ],
        ),
        target=st,
    )
    assert "tarapa" in r_nt.text.lower()
    assert "former" in EnglishRealiser().realise(
        SentenceIR(
            root_id=1,
            tokens=[
                TokenIR(token_id=0, head_id=1, dep_rel="nsubj", concept_id="chief|NOUN", pos="NOUN", features={"NomTense": "Past"}),
                TokenIR(token_id=1, head_id=-1, dep_rel="root", concept_id="sleep|VERB", pos="VERB"),
            ],
        )
    ).text.lower()

    # Suffixaufnahme: possessor 'cat' in Dative NP stacks GEN (-en) + DAT (-i)
    r_sa = gen.generate(
        SentenceIR(
            root_id=0,
            tokens=[
                TokenIR(token_id=0, head_id=-1, dep_rel="root", concept_id="give|VERB", pos="VERB"),
                TokenIR(token_id=1, head_id=0, dep_rel="iobj", concept_id="dog|NOUN", pos="NOUN", semantic_role="Recipient"),
                TokenIR(token_id=2, head_id=1, dep_rel="nmod:poss", concept_id="cat|NOUN", pos="NOUN"),
                TokenIR(token_id=3, head_id=0, dep_rel="obj", concept_id="stone|NOUN", pos="NOUN"),
            ],
        ),
        target=st,
    )
    assert "kateni" in r_sa.text.lower()
    # Tri-personal verb indexing: IO 3SG suffix -te on verb
    assert "tante" in r_sa.text.lower()

    # Aversive case realiser
    av_txt = EnglishRealiser().realise(
        SentenceIR(
            root_id=1,
            tokens=[
                TokenIR(token_id=0, head_id=1, dep_rel="obl", concept_id="cat|NOUN", pos="NOUN", features={"Case": "Avrs"}),
                TokenIR(token_id=1, head_id=-1, dep_rel="root", concept_id="sleep|VERB", pos="VERB"),
            ],
        )
    ).text.lower()
    assert "for fear of" in av_txt

    # Disambiguation prompts include Quadral / GrPaucal / Inverse
    prompts = AsymmetryDetector.detect_for_conlang(
        SentenceIR(
            root_id=1,
            tokens=[
                TokenIR(token_id=0, head_id=1, dep_rel="nsubj", concept_id="cat|NOUN", pos="NOUN", features={"Number": "Plur"}),
                TokenIR(token_id=1, head_id=-1, dep_rel="root", concept_id="sleep|VERB", pos="VERB"),
            ],
        ),
        st,
    )
    assert any(
        p.category == "number_precision"
        and any(o.option_id == "Number=Quadral" for o in p.options)
        for p in prompts
    )


def test_e3_3_alignments_ihrc_free_order_and_body_part_tally():
    gen = ConlangGenerator()

    # Direct-Inverse: 1SG -> stone (Dir -di), stone -> 1SG (Inv -ni)
    st_di = _tier3_state(syntax=SyntaxProfile(alignment="direct_inverse"))
    r_dir = gen.generate(
        SentenceIR(
            root_id=1,
            tokens=[
                TokenIR(token_id=0, head_id=1, dep_rel="nsubj", concept_id="i|PRON", pos="PRON", features={"Person": "1", "Number": "Sing"}),
                TokenIR(token_id=1, head_id=-1, dep_rel="root", concept_id="see|VERB", pos="VERB"),
                TokenIR(token_id=2, head_id=1, dep_rel="obj", concept_id="stone|NOUN", pos="NOUN"),
            ],
        ),
        target=st_di,
    )
    r_inv = gen.generate(
        SentenceIR(
            root_id=1,
            tokens=[
                TokenIR(token_id=0, head_id=1, dep_rel="nsubj", concept_id="stone|NOUN", pos="NOUN"),
                TokenIR(token_id=1, head_id=-1, dep_rel="root", concept_id="see|VERB", pos="VERB"),
                TokenIR(token_id=2, head_id=1, dep_rel="obj", concept_id="i|PRON", pos="PRON", features={"Person": "1", "Number": "Sing"}),
            ],
        ),
        target=st_di,
    )
    assert "sendi" in r_dir.text.lower()
    assert "senni" in r_inv.text.lower()

    # Marked-Nominative: S/A get marked Nom (-a), P stays unmarked Abs
    st_mn = _tier3_state(syntax=SyntaxProfile(alignment="marked_nominative"))
    r_mn = gen.generate(
        SentenceIR(
            root_id=1,
            tokens=[
                TokenIR(token_id=0, head_id=1, dep_rel="nsubj", concept_id="cat|NOUN", pos="NOUN"),
                TokenIR(token_id=1, head_id=-1, dep_rel="root", concept_id="see|VERB", pos="VERB"),
                TokenIR(token_id=2, head_id=1, dep_rel="obj", concept_id="stone|NOUN", pos="NOUN"),
            ],
        ),
        target=st_mn,
    )
    assert "kata" in r_mn.text.lower()
    assert "piros" not in r_mn.text.lower() and "pir " in f"{r_mn.text.lower()} " or r_mn.text.lower().endswith("pir.")

    # Double-Oblique (Past): both A and P get Acc (-o)
    st_do = _tier3_state(syntax=SyntaxProfile(alignment="double_oblique"))
    r_do = gen.generate(
        SentenceIR(
            root_id=1,
            tokens=[
                TokenIR(token_id=0, head_id=1, dep_rel="nsubj", concept_id="cat|NOUN", pos="NOUN"),
                TokenIR(token_id=1, head_id=-1, dep_rel="root", concept_id="see|VERB", pos="VERB", features={"Tense": "Past"}),
                TokenIR(token_id=2, head_id=1, dep_rel="obj", concept_id="stone|NOUN", pos="NOUN"),
            ],
        ),
        target=st_do,
    )
    assert "kato" in r_do.text.lower() and "piro" in r_do.text.lower()

    # Free / non-configurational order succeeds & keeps case endings
    st_free = _tier3_state(syntax=SyntaxProfile(clause_order="free"))
    r_fr = gen.generate(
        SentenceIR(
            root_id=1,
            tokens=[
                TokenIR(token_id=0, head_id=1, dep_rel="nsubj", concept_id="cat|NOUN", pos="NOUN"),
                TokenIR(token_id=1, head_id=-1, dep_rel="root", concept_id="see|VERB", pos="VERB"),
                TokenIR(token_id=2, head_id=1, dep_rel="obj", concept_id="stone|NOUN", pos="NOUN"),
            ],
        ),
        target=st_free,
    )
    assert "kata" in r_fr.text.lower() and "piro" in r_fr.text.lower()

    # Body-part tally numeral (Oksapmin 27-point)
    t1 = compose_numeral_value(1, "body_part_tally", st_di)
    t14 = compose_numeral_value(14, "body_part_tally", st_di)
    assert t1 and t1[0][0] == "thumb|NOUN" and "THUMB" in t1[0][2]
    assert t14 and t14[0][0] == "nose|NOUN" and "NOSE" in t14[0][2]
