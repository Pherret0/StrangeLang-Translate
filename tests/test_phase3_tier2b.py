"""Phase 3.2B (Tier 2) offline tests: E2-4, E2-5, E2-6 in strangelang_translate."""

from __future__ import annotations

import random

from strangelang_translate.models.lexicon import Lexeme
from strangelang_translate.models.morphosyntax import (
    AffixRule,
    CliticRule,
    MorphParadigm,
    SyntaxProfile,
    apply_suprafix_to_stem,
    apply_templatic_pattern,
    extract_consonantal_root,
)
from strangelang_translate.models.phonology import PhonologyConfig, ProsodyConfig, WordGenConfig
from strangelang_translate.models.segment import parse_segment
from strangelang_translate.models.state import LanguageMetadata, LanguageState
from strangelang_translate.runtime.word_gen import synthesise_word_phones
from strangelang_translate.translation.analyser import ConlangAnalyser
from strangelang_translate.translation.disambiguation import AsymmetryDetector
from strangelang_translate.translation.generator import ConlangGenerator
from strangelang_translate.translation.ir import SentenceIR, TokenIR
from strangelang_translate.translation.mwe import PHRASAL_VERBS, _TWO_WORD_PREPS
from strangelang_translate.translation.numerals import compose_numeral_value, parse_english_cardinal
from strangelang_translate.translation.realiser import EnglishRealiser


def _base_state(
    syntax: SyntaxProfile | None = None,
    extra_lex: dict[str, Lexeme] | None = None,
    extra_par: dict[str, MorphParadigm] | None = None,
    prosody: ProsodyConfig | None = None,
) -> LanguageState:
    lex: dict[str, Lexeme] = {
        "lex_cat": Lexeme(
            lexeme_id="lex_cat",
            ipa=["k", "a", "t"],
            pos="NOUN",
            concepts=["cat|NOUN"],
            inherent_features={"Animacy": "Anim"},
        ),
        "lex_dog": Lexeme(
            lexeme_id="lex_dog",
            ipa=["d", "o", "ɡ"],
            pos="NOUN",
            concepts=["dog|NOUN"],
            inherent_features={"Animacy": "Anim"},
        ),
        "lex_stone": Lexeme(
            lexeme_id="lex_stone",
            ipa=["p", "i", "r"],
            pos="NOUN",
            concepts=["stone|NOUN"],
            inherent_features={"Animacy": "Inan"},
        ),
        "lex_apple": Lexeme(
            lexeme_id="lex_apple",
            ipa=["m", "a", "l"],
            pos="NOUN",
            concepts=["apple|NOUN"],
            inherent_features={"Animacy": "Inan"},
        ),
        "lex_give": Lexeme(
            lexeme_id="lex_give",
            ipa=["t", "a", "n"],
            pos="VERB",
            concepts=["give|VERB"],
        ),
        "lex_see": Lexeme(
            lexeme_id="lex_see",
            ipa=["s", "e", "n"],
            pos="VERB",
            concepts=["see|VERB"],
        ),
        "lex_fall": Lexeme(
            lexeme_id="lex_fall",
            ipa=["p", "a", "l"],
            pos="VERB",
            concepts=["fall|VERB"],
        ),
        "lex_sleep": Lexeme(
            lexeme_id="lex_sleep",
            ipa=["l", "u", "n"],
            pos="VERB",
            concepts=["sleep|VERB"],
        ),
        "lex_run": Lexeme(
            lexeme_id="lex_run",
            ipa=["k", "e", "r"],
            pos="VERB",
            concepts=["run|VERB"],
        ),
        "lex_be": Lexeme(
            lexeme_id="lex_be",
            ipa=["e", "s"],
            pos="VERB",
            concepts=["be|VERB"],
        ),
        "lex_cop_stage": Lexeme(
            lexeme_id="lex_cop_stage",
            ipa=["e", "t"],
            pos="VERB",
            concepts=["be_stage|VERB"],
        ),
        "lex_cop_indiv": Lexeme(
            lexeme_id="lex_cop_indiv",
            ipa=["e", "r"],
            pos="VERB",
            concepts=["be_indiv|VERB"],
        ),
        "lex_big": Lexeme(
            lexeme_id="lex_big",
            ipa=["b", "a", "r"],
            pos="ADJ",
            concepts=["big|ADJ"],
        ),
        "lex_red": Lexeme(
            lexeme_id="lex_red",
            ipa=["r", "u", "s"],
            pos="ADJ",
            concepts=["red|ADJ"],
        ),
        "lex_neg": Lexeme(
            lexeme_id="lex_neg",
            ipa=["n", "e"],
            pos="PART",
            concepts=["not|PART"],
        ),
        "lex_neg_post": Lexeme(
            lexeme_id="lex_neg_post",
            ipa=["p", "a"],
            pos="PART",
            concepts=["not_post|PART"],
        ),
        "lex_neg_aux": Lexeme(
            lexeme_id="lex_neg_aux",
            ipa=["n", "u"],
            pos="AUX",
            concepts=["neg_aux|AUX"],
        ),
        "lex_in": Lexeme(
            lexeme_id="lex_in",
            ipa=["i", "n"],
            pos="ADP",
            concepts=["in|ADP"],
        ),
        "lex_out": Lexeme(
            lexeme_id="lex_out",
            ipa=["e", "l"],
            pos="ADP",
            concepts=["out|ADP"],
        ),
        "lex_house": Lexeme(
            lexeme_id="lex_house",
            ipa=["d", "a", "m"],
            pos="NOUN",
            concepts=["house|NOUN"],
            inherent_features={"Animacy": "Inan"},
        ),
        "lex_nobody": Lexeme(
            lexeme_id="lex_nobody",
            ipa=["n", "o", "m"],
            pos="PRON",
            concepts=["nobody|PRON"],
        ),
        "lex_i": Lexeme(
            lexeme_id="lex_i",
            ipa=["m", "i"],
            pos="PRON",
            concepts=["i|PRON"],
            inherent_features={"Person": "1", "Number": "Sing", "Animacy": "Hum"},
        ),
        "lex_this": Lexeme(
            lexeme_id="lex_this",
            ipa=["t", "i"],
            pos="DET",
            concepts=["this|DET"],
        ),
        "lex_that": Lexeme(
            lexeme_id="lex_that",
            ipa=["t", "a"],
            pos="DET",
            concepts=["that|DET"],
        ),
        "lex_one": Lexeme(lexeme_id="lex_one", ipa=["u", "n"], pos="NUM", concepts=["one|NUM"]),
        "lex_two": Lexeme(lexeme_id="lex_two", ipa=["d", "o"], pos="NUM", concepts=["two|NUM"]),
        "lex_three": Lexeme(lexeme_id="lex_three", ipa=["t", "r", "i"], pos="NUM", concepts=["three|NUM"]),
        "lex_five": Lexeme(lexeme_id="lex_five", ipa=["p", "e", "n"], pos="NUM", concepts=["five|NUM"]),
        "lex_six": Lexeme(lexeme_id="lex_six", ipa=["s", "e", "k"], pos="NUM", concepts=["six|NUM"]),
        "lex_ten": Lexeme(lexeme_id="lex_ten", ipa=["d", "e", "k"], pos="NUM", concepts=["ten|NUM"]),
        "lex_twelve": Lexeme(lexeme_id="lex_twelve", ipa=["d", "u", "o"], pos="NUM", concepts=["twelve|NUM"]),
        "lex_twenty": Lexeme(lexeme_id="lex_twenty", ipa=["v", "i", "k"], pos="NUM", concepts=["twenty|NUM"]),
        "lex_many": Lexeme(lexeme_id="lex_many", ipa=["m", "u", "l"], pos="ADJ", concepts=["many|ADJ"]),
        "lex_will": Lexeme(lexeme_id="lex_will", ipa=["w", "i", "l"], pos="AUX", concepts=["will|AUX"]),
    }
    if extra_lex:
        lex.update(extra_lex)

    case_par = MorphParadigm(
        paradigm_id="n_case",
        pos="NOUN",
        inflection_class="default",
        affixes=[
            AffixRule(rule_id="c_nom", position="suffix", slot=1, ipa=[], features={"Case": "Nom"}),
            AffixRule(rule_id="c_abs", position="suffix", slot=1, ipa=[], features={"Case": "Abs"}),
            AffixRule(rule_id="c_acc", position="suffix", slot=1, ipa=["o"], features={"Case": "Acc"}),
            AffixRule(rule_id="c_erg", position="suffix", slot=1, ipa=["e", "r"], features={"Case": "Erg"}),
            AffixRule(rule_id="c_agt", position="suffix", slot=1, ipa=["a", "ɡ"], features={"Case": "Agt"}),
            AffixRule(rule_id="c_pat", position="suffix", slot=1, ipa=["a", "p"], features={"Case": "Pat"}),
            AffixRule(rule_id="c_intr", position="suffix", slot=1, ipa=["i", "s"], features={"Case": "Intr"}),
            AffixRule(rule_id="c_dat", position="suffix", slot=1, ipa=["i"], features={"Case": "Dat"}),
            AffixRule(rule_id="c_ins", position="suffix", slot=1, ipa=["u"], features={"Case": "Ins"}),
            AffixRule(rule_id="c_ine", position="suffix", slot=1, ipa=["e", "n"], features={"Case": "Ine"}),
            AffixRule(rule_id="c_ela", position="suffix", slot=1, ipa=["e", "l"], features={"Case": "Ela"}),
            AffixRule(rule_id="c_ill", position="suffix", slot=1, ipa=["i", "l"], features={"Case": "Ill"}),
            AffixRule(rule_id="c_sup", position="suffix", slot=1, ipa=["u", "p"], features={"Case": "Sup"}),
            AffixRule(rule_id="c_abe", position="suffix", slot=1, ipa=["a", "b"], features={"Case": "Abe"}),
            AffixRule(rule_id="n_coll", position="suffix", slot=2, ipa=["k", "o"], features={"Number": "Coll"}),
            AffixRule(rule_id="n_singv", position="suffix", slot=2, ipa=["s", "i"], features={"Number": "Singv"}),
            AffixRule(rule_id="n_assoc", position="suffix", slot=2, ipa=["a", "s"], features={"Number": "Assoc"}),
            AffixRule(rule_id="n_distr", position="suffix", slot=2, ipa=["d", "i"], features={"Number": "Distr"}),
        ],
    )
    pars: dict[str, MorphParadigm] = {"n_case": case_par}
    if extra_par:
        pars.update(extra_par)

    return LanguageState(
        metadata=LanguageMetadata(node_id="t2b", name="Tier2BTest"),
        phonology=PhonologyConfig(
            vowels=["a", "e", "i", "o", "u"],
            consonants=["p", "b", "t", "d", "k", "ɡ", "m", "n", "s", "r", "l", "w"],
            prosody=prosody or ProsodyConfig(),
        ),
        lexicon=lex,
        paradigms=pars,
        syntax=syntax or SyntaxProfile(),
    )


def test_e2_4_suprafix_and_templatic_and_ideophone():
    # Suprafix: apply High tone to first vowel
    phones = apply_suprafix_to_stem(["k", "a", "t", "a"], tone="H", target="first_vowel")
    assert parse_segment(phones[1]).tone == "H"

    # Templatic root-and-pattern (k-t-b + C1aC2aC3 -> katab; C1uC2iC3 -> kutib)
    root = extract_consonantal_root(["k", "a", "t", "a", "b"])
    assert root == ["k", "t", "b"]
    tmpl_pst = apply_templatic_pattern(["k", "i", "t", "a", "b"], "C1aC2aC3")
    assert tmpl_pst == ["k", "a", "t", "a", "b"]
    tmpl_pass = apply_templatic_pattern(["k", "a", "t", "a", "b"], "C1uC2iC3")
    assert tmpl_pass == ["k", "u", "t", "i", "b"]

    # Reverse lookup of templatic paradigm form
    v_par = MorphParadigm(
        paradigm_id="v_tmpl",
        pos="VERB",
        inflection_class="default",
        affixes=[
            AffixRule(rule_id="t_pst", position="template", slot=0, template_pattern="C1aC2aC3", features={"Tense": "Past"}),
            AffixRule(rule_id="t_pass", position="template", slot=0, template_pattern="C1uC2iC3", features={"Voice": "Pass"}),
        ],
    )
    st = _base_state(
        extra_lex={
            "lex_write": Lexeme(lexeme_id="lex_write", ipa=["k", "t", "b"], pos="VERB", concepts=["write|VERB"]),
        },
        extra_par={"v_tmpl": v_par},
    )
    analyser = ConlangAnalyser()
    ir_out = analyser.analyse("kutib", source=st)
    assert any(t.concept_id == "write|VERB" and t.features.get("Voice") == "Pass" for t in ir_out.ir.tokens)

    # Ideophone synthesis produces expressive reduplicated 2-syllable shape
    ph = PhonologyConfig(
        vowels=["a", "i", "u"],
        consonants=["p", "t", "k", "m", "n", "s"],
        word_gen=WordGenConfig(morph_type="polysynthetic"),
    )
    ideo_phones, _ = synthesise_word_phones(ph, random.Random(7), pos="IDEO")
    assert len(ideo_phones) >= 4
    # First two phones repeat in reduplicated stem
    assert ideo_phones[:2] == ideo_phones[2:4]


def test_e2_4_clitics_and_noun_incorporation_round_trip():
    clitic_q = CliticRule(
        clitic_id="cl_q",
        ipa=["l", "i"],
        placement="wackernagel_2p",
        host_pos="CLAUSE",
        features={"Mood": "Int"},
        orthography_join="hyphen",
        gloss_label="Q",
    )
    st = _base_state(
        syntax=SyntaxProfile(
            clause_order="SVO",
            noun_incorporation="optional_indefinite",
            clitics=[clitic_q],
        )
    )
    gen = ConlangGenerator()
    ir = SentenceIR(
        root_id=1,
        sentence_type="interrogative",
        tokens=[
            TokenIR(token_id=0, head_id=1, dep_rel="nsubj", concept_id="cat|NOUN", pos="NOUN", features={"Definiteness": "Def"}),
            TokenIR(token_id=1, head_id=-1, dep_rel="root", concept_id="see|VERB", pos="VERB", features={"Tense": "Pres", "Mood": "Int"}),
            TokenIR(token_id=2, head_id=1, dep_rel="obj", concept_id="stone|NOUN", pos="NOUN", features={"Definiteness": "Ind"}),
        ],
    )
    res = gen.generate(ir, target=st)
    assert "-li" in res.text.lower()
    # Indefinite object is incorporated into verb
    assert "pirsen" in res.text.lower() or "pir-sen" in res.text.lower()

    # Analyser peels clitic and incorporated object noun back out
    parsed = ConlangAnalyser().analyse(res.text, source=st)
    assert any(t.concept_id == "stone|NOUN" and t.dep_rel == "obj" for t in parsed.ir.tokens)


def test_e2_5_numerals_mwe_disambiguation_and_realiser():
    st_num = _base_state(syntax=SyntaxProfile(demonstrative_system="three_way_visibility"))
    # Numeral parser & non-decimal compositions
    assert parse_english_cardinal("twenty-five") == 25
    assert parse_english_cardinal("forty-two") == 42
    assert [c for c, _, _ in compose_numeral_value(25, "vigesimal", st_num)] == ["twenty|NUM", "five|NUM"]
    assert [c for c, _, _ in compose_numeral_value(14, "duodecimal", st_num)] == ["twelve|NUM", "two|NUM"]
    assert [c for c, _, _ in compose_numeral_value(8, "senary", st_num)] == ["six|NUM", "two|NUM"]
    assert [c for c, _, _ in compose_numeral_value(7, "quinary", st_num)] == ["five|NUM", "two|NUM"]
    assert [c for c, _, _ in compose_numeral_value(5, "restricted_1_2_many", st_num)] == ["many|ADJ"]

    # Expanded MWE catalogue
    assert ("give", "up") in PHRASAL_VERBS
    assert ("look", "after") in PHRASAL_VERBS
    assert ("out", "of") in _TWO_WORD_PREPS

    # Disambiguation prompts for Tier 2 number & three-way demonstratives
    ir = SentenceIR(
        root_id=2,
        tokens=[
            TokenIR(token_id=0, head_id=1, dep_rel="det", concept_id="that|DET", pos="DET", source_span="that"),
            TokenIR(token_id=1, head_id=2, dep_rel="nsubj", concept_id="cat|NOUN", pos="NOUN", features={"Number": "Plur"}),
            TokenIR(token_id=2, head_id=-1, dep_rel="root", concept_id="sleep|VERB", pos="VERB"),
        ],
    )
    prompts = AsymmetryDetector.detect_for_conlang(ir, st_num)
    assert any(p.category == "deixis" for p in prompts)

    # Realiser emits prepositions for spatial/peripheral cases & Tier 2 number glosses
    ir_sp = SentenceIR(
        root_id=1,
        tokens=[
            TokenIR(token_id=0, head_id=1, dep_rel="obl", concept_id="cat|NOUN", pos="NOUN", features={"Case": "Ine", "Number": "Coll"}),
            TokenIR(token_id=1, head_id=-1, dep_rel="root", concept_id="sleep|VERB", pos="VERB"),
        ],
    )
    txt = EnglishRealiser().realise(ir_sp).text
    assert "in cat" in txt.lower()


def test_e2_6_alignments_ditransitive_dom_dsm_and_spatial_cases():
    gen = ConlangGenerator()
    # Tripartite alignment: S -> Intr, A -> Erg, P -> Acc
    st_tri = _base_state(syntax=SyntaxProfile(alignment="tripartite"))
    res_tr = gen.generate(
        SentenceIR(
            root_id=1,
            tokens=[
                TokenIR(token_id=0, head_id=1, dep_rel="nsubj", concept_id="cat|NOUN", pos="NOUN"),
                TokenIR(token_id=1, head_id=-1, dep_rel="root", concept_id="see|VERB", pos="VERB"),
                TokenIR(token_id=2, head_id=1, dep_rel="obj", concept_id="dog|NOUN", pos="NOUN"),
            ],
        ),
        target=st_tri,
    )
    assert "kater" in res_tr.text.lower()
    assert "dogo" in res_tr.text.lower()
    res_intr = gen.generate(
        SentenceIR(
            root_id=1,
            tokens=[
                TokenIR(token_id=0, head_id=1, dep_rel="nsubj", concept_id="cat|NOUN", pos="NOUN"),
                TokenIR(token_id=1, head_id=-1, dep_rel="root", concept_id="sleep|VERB", pos="VERB"),
            ],
        ),
        target=st_tri,
    )
    assert "katis" in res_intr.text.lower()

    # Split ergative (TAM axis): Perf -> Erg/Abs, Pres -> Nom/Acc
    st_split = _base_state(syntax=SyntaxProfile(alignment="split_ergative", split_ergative_axis="tam"))
    r_perf = gen.generate(
        SentenceIR(
            root_id=1,
            tokens=[
                TokenIR(token_id=0, head_id=1, dep_rel="nsubj", concept_id="cat|NOUN", pos="NOUN"),
                TokenIR(token_id=1, head_id=-1, dep_rel="root", concept_id="see|VERB", pos="VERB", features={"Aspect": "Perf"}),
                TokenIR(token_id=2, head_id=1, dep_rel="obj", concept_id="dog|NOUN", pos="NOUN"),
            ],
        ),
        target=st_split,
    )
    assert "kater" in r_perf.text.lower()

    # Active-stative (split-S): unergative run -> Agt, unaccusative fall -> Pat
    st_act = _base_state(syntax=SyntaxProfile(alignment="active_stative", active_stative_mode="split_s"))
    r_run = gen.generate(
        SentenceIR(
            root_id=1,
            tokens=[
                TokenIR(token_id=0, head_id=1, dep_rel="nsubj", concept_id="cat|NOUN", pos="NOUN"),
                TokenIR(token_id=1, head_id=-1, dep_rel="root", concept_id="run|VERB", pos="VERB"),
            ],
        ),
        target=st_act,
    )
    r_fall = gen.generate(
        SentenceIR(
            root_id=1,
            tokens=[
                TokenIR(token_id=0, head_id=1, dep_rel="nsubj", concept_id="cat|NOUN", pos="NOUN"),
                TokenIR(token_id=1, head_id=-1, dep_rel="root", concept_id="fall|VERB", pos="VERB"),
            ],
        ),
        target=st_act,
    )
    assert "katag" in r_run.text.lower()
    assert "katap" in r_fall.text.lower()

    # Secundative ditransitive: R -> unmarked/Acc, T -> Ins
    st_sec = _base_state(syntax=SyntaxProfile(ditransitive_alignment="secundative"))
    r_dit = gen.generate(
        SentenceIR(
            root_id=1,
            tokens=[
                TokenIR(token_id=0, head_id=1, dep_rel="nsubj", concept_id="cat|NOUN", pos="NOUN"),
                TokenIR(token_id=1, head_id=-1, dep_rel="root", concept_id="give|VERB", pos="VERB"),
                TokenIR(token_id=2, head_id=1, dep_rel="iobj", concept_id="dog|NOUN", pos="NOUN"),
                TokenIR(token_id=3, head_id=1, dep_rel="obj", concept_id="stone|NOUN", pos="NOUN"),
            ],
        ),
        target=st_sec,
    )
    assert "dogo" in r_dit.text.lower()
    assert "piru" in r_dit.text.lower()

    # DOM (animate+): dog gets Acc, stone stays unmarked Nom
    st_dom = _base_state(syntax=SyntaxProfile(dom_threshold="animate"))
    r_anim = gen.generate(
        SentenceIR(
            root_id=1,
            tokens=[
                TokenIR(token_id=0, head_id=1, dep_rel="nsubj", concept_id="cat|NOUN", pos="NOUN"),
                TokenIR(token_id=1, head_id=-1, dep_rel="root", concept_id="see|VERB", pos="VERB"),
                TokenIR(token_id=2, head_id=1, dep_rel="obj", concept_id="dog|NOUN", pos="NOUN"),
            ],
        ),
        target=st_dom,
    )
    r_inan = gen.generate(
        SentenceIR(
            root_id=1,
            tokens=[
                TokenIR(token_id=0, head_id=1, dep_rel="nsubj", concept_id="cat|NOUN", pos="NOUN"),
                TokenIR(token_id=1, head_id=-1, dep_rel="root", concept_id="see|VERB", pos="VERB"),
                TokenIR(token_id=2, head_id=1, dep_rel="obj", concept_id="stone|NOUN", pos="NOUN"),
            ],
        ),
        target=st_dom,
    )
    assert "dogo" in r_anim.text.lower()
    assert "piro" not in r_inan.text.lower()

    # DSM (erg_abs, inanimate): stone (rank 0) keeps Erg, cat (rank 1) demotes to Abs
    st_dsm = _base_state(syntax=SyntaxProfile(alignment="erg_abs", dsm_threshold="inanimate"))
    r_dsm_inan = gen.generate(
        SentenceIR(
            root_id=1,
            tokens=[
                TokenIR(token_id=0, head_id=1, dep_rel="nsubj", concept_id="stone|NOUN", pos="NOUN"),
                TokenIR(token_id=1, head_id=-1, dep_rel="root", concept_id="see|VERB", pos="VERB"),
                TokenIR(token_id=2, head_id=1, dep_rel="obj", concept_id="cat|NOUN", pos="NOUN"),
            ],
        ),
        target=st_dsm,
    )
    r_dsm_anim = gen.generate(
        SentenceIR(
            root_id=1,
            tokens=[
                TokenIR(token_id=0, head_id=1, dep_rel="nsubj", concept_id="cat|NOUN", pos="NOUN"),
                TokenIR(token_id=1, head_id=-1, dep_rel="root", concept_id="see|VERB", pos="VERB"),
                TokenIR(token_id=2, head_id=1, dep_rel="obj", concept_id="stone|NOUN", pos="NOUN"),
            ],
        ),
        target=st_dsm,
    )
    assert "pirer" in r_dsm_inan.text.lower()
    assert "kater" not in r_dsm_anim.text.lower()


def test_e2_6_clause_order_negation_and_copula():
    gen = ConlangGenerator()
    # V2 with fronted oblique keeps verb in second position
    st_v2 = _base_state(syntax=SyntaxProfile(clause_order="V2"))
    r_v2 = gen.generate(
        SentenceIR(
            root_id=1,
            tokens=[
                TokenIR(token_id=0, head_id=1, dep_rel="nsubj", concept_id="cat|NOUN", pos="NOUN"),
                TokenIR(token_id=1, head_id=-1, dep_rel="root", concept_id="see|VERB", pos="VERB"),
                TokenIR(token_id=2, head_id=1, dep_rel="obj", concept_id="dog|NOUN", pos="NOUN"),
                TokenIR(token_id=3, head_id=1, dep_rel="obl", concept_id="house|NOUN", pos="NOUN", semantic_role="Location"),
            ],
        ),
        target=st_v2,
    )
    words_v2 = r_v2.text.strip(".").lower().split()
    assert "sen" in words_v2[:3]

    # Bipartite negation emits pre + post negative markers
    st_bip = _base_state(
        syntax=SyntaxProfile(
            negation_strategy="bipartite",
            analytic_markers={"Polarity=Neg": "lex_neg", "Polarity=Neg:post": "lex_neg_post"},
        )
    )
    r_bip = gen.generate(
        SentenceIR(
            root_id=1,
            tokens=[
                TokenIR(token_id=0, head_id=1, dep_rel="nsubj", concept_id="cat|NOUN", pos="NOUN"),
                TokenIR(token_id=1, head_id=-1, dep_rel="root", concept_id="sleep|VERB", pos="VERB", features={"Polarity": "Neg"}),
            ],
        ),
        target=st_bip,
    )
    w_bip = r_bip.text.strip(".").lower().split()
    assert "ne" in w_bip and "pa" in w_bip

    # Zero present copula omits copula verb & analyser reconstructs virtual be|VERB
    st_zcop = _base_state(syntax=SyntaxProfile(copula_strategy="zero_present"))
    r_zc = gen.generate(
        SentenceIR(
            root_id=1,
            tokens=[
                TokenIR(token_id=0, head_id=1, dep_rel="nsubj", concept_id="cat|NOUN", pos="NOUN"),
                TokenIR(token_id=1, head_id=-1, dep_rel="root", concept_id="be|VERB", pos="VERB", features={"Tense": "Pres"}),
                TokenIR(token_id=2, head_id=1, dep_rel="acomp", concept_id="big|ADJ", pos="ADJ"),
            ],
        ),
        target=st_zcop,
    )
    assert "es" not in r_zc.text.strip(".").lower().split()
    parsed_zc = ConlangAnalyser().analyse(r_zc.text, source=st_zcop)
    assert any(t.concept_id == "be|VERB" for t in parsed_zc.ir.tokens)

    # Split copula selects stage vs individual lexeme
    st_scop = _base_state(
        syntax=SyntaxProfile(
            copula_strategy="split_stage_individual",
            analytic_markers={
                "Copula=Stage": "lex_cop_stage",
                "Copula=Individual": "lex_cop_indiv",
            },
        )
    )
    r_stage = gen.generate(
        SentenceIR(
            root_id=1,
            tokens=[
                TokenIR(token_id=0, head_id=1, dep_rel="nsubj", concept_id="cat|NOUN", pos="NOUN"),
                TokenIR(token_id=1, head_id=-1, dep_rel="root", concept_id="be|VERB", pos="VERB", features={"Tense": "Pres"}),
                TokenIR(token_id=2, head_id=1, dep_rel="obl", concept_id="house|NOUN", pos="NOUN", semantic_role="Location"),
            ],
        ),
        target=st_scop,
    )
    r_indiv = gen.generate(
        SentenceIR(
            root_id=1,
            tokens=[
                TokenIR(token_id=0, head_id=1, dep_rel="nsubj", concept_id="cat|NOUN", pos="NOUN"),
                TokenIR(token_id=1, head_id=-1, dep_rel="root", concept_id="be|VERB", pos="VERB", features={"Tense": "Pres"}),
                TokenIR(token_id=2, head_id=1, dep_rel="acomp", concept_id="big|ADJ", pos="ADJ"),
            ],
        ),
        target=st_scop,
    )
    assert "et" in r_stage.text.lower().split()
    assert "er" in r_indiv.text.lower().split()

    # Non-decimal numeral generation in full sentence
    st_vig = _base_state(syntax=SyntaxProfile(numeral_base="vigesimal"))
    r_vig = gen.generate(
        SentenceIR(
            root_id=1,
            tokens=[
                TokenIR(token_id=0, head_id=1, dep_rel="nsubj", concept_id="cat|NOUN", pos="NOUN"),
                TokenIR(token_id=1, head_id=-1, dep_rel="root", concept_id="see|VERB", pos="VERB"),
                TokenIR(token_id=2, head_id=3, dep_rel="nummod", concept_id="twenty-five|NUM", pos="NUM", source_span="twenty-five"),
                TokenIR(token_id=3, head_id=1, dep_rel="obj", concept_id="stone|NOUN", pos="NOUN"),
            ],
        ),
        target=st_vig,
    )
    assert "vik" in r_vig.text.lower() and "pen" in r_vig.text.lower()
