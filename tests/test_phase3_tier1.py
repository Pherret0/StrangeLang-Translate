"""Phase 3.1 Tier 1 verification tests for StrangeLang-Translate (E1-1 through E1-6)."""

from __future__ import annotations

import random
from pathlib import Path

from fastapi.testclient import TestClient

from strangelang_translate.models.lexicon import Lexeme
from strangelang_translate.models.morphosyntax import (
    AffixRule,
    MorphParadigm,
    SyntaxProfile,
    affix_conditioning_matches,
    apply_reduplication_to_stem,
)
from strangelang_translate.models.phonology import (
    IPASegmenter,
    PhonologyConfig,
    get_feature_engine,
)
from strangelang_translate.models.segment import parse_segment
from strangelang_translate.models.state import LanguageMetadata, LanguageState
from strangelang_translate.orthography.adaptive import resolve_orthography
from strangelang_translate.runtime.desktop_runtime import (
    DesktopSettings,
    load_desktop_settings,
    save_desktop_settings,
)
from strangelang_translate.runtime.oov_eval import assemble_cell_with_boundaries
from strangelang_translate.runtime.sound_eval import syllabify_phones
from strangelang_translate.runtime.word_gen import generate_syllable, partition_vowel_harmony
from strangelang_translate.translation.analyser import ConlangAnalyser, ReverseIndex
from strangelang_translate.translation.generator import ConlangGenerator
from strangelang_translate.translation.ir import SentenceIR, TokenIR
from strangelang_translate.translation.realiser import EnglishRealiser
from strangelang_translate.web.app import create_app
from strangelang_translate.web.config import TranslateWebConfig


def test_e1_1_tier_disclosure_settings_and_web_api(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("STRANGELANG_DATA_DIR", str(tmp_path))
    defaults = DesktopSettings()
    assert defaults.show_advanced_typology is False
    assert defaults.enable_extipa is False
    assert defaults.enable_para_ipa is False
    assert defaults.show_rare_typology is False

    save_desktop_settings(defaults)
    cfg = TranslateWebConfig(local_desktop_mode=True, prewarm_parser=False, allow_pack_upload=False)
    client = TestClient(create_app(cfg))
    r0 = client.get("/api/config")
    assert r0.status_code == 200
    assert r0.json()["show_advanced_typology"] is False
    assert r0.json()["enable_extipa"] is False

    r1 = client.post(
        "/api/local/update-preferences",
        json={
            "show_advanced_typology": True,
            "enable_extipa": True,
            "enable_para_ipa": True,
            "show_rare_typology": False,
        },
    )
    assert r1.status_code == 200
    data = r1.json()
    assert data["show_advanced_typology"] is True
    assert data["enable_extipa"] is True
    assert data["enable_para_ipa"] is True
    assert data["show_rare_typology"] is False
    reloaded = load_desktop_settings()
    assert reloaded.show_advanced_typology is True
    assert reloaded.enable_extipa is True


def test_e1_2_diphthongs_and_b1_11_unmarked_adjacent_vowels() -> None:
    eng = get_feature_engine()
    assert parse_segment("a\u026a").is_diphthong is True
    assert parse_segment("a\u026a\u032f").is_diphthong is True

    # Resolves remaining B1-11 unmarked adjacent-vowel case ['p', 'a', 'ɪ', 'k']
    syl_unmarked = syllabify_phones(["p", "a", "\u026a", "k"], eng, diphthongs=["a\u026a"])
    assert syl_unmarked.boundaries == frozenset()
    assert syl_unmarked.nucleus_indices == frozenset({1, 2})
    assert syl_unmarked.syllable_weights == (3,)  # 2-mora diphthong + 1 coda mora (heavy)

    # Without declared diphthong, two vowels split into hiatus
    syl_hiatus = syllabify_phones(["p", "a", "\u026a", "k"], eng)
    assert syl_hiatus.boundaries == frozenset({2})

    # IPASegmenter merges declared diphthongs
    merged = IPASegmenter.segment("pa\u026ak", diphthongs=["a\u026a"])
    assert len(merged) == 3

    # Adaptive orthography emits natural vowel digraphs for declared diphthongs
    ph = PhonologyConfig(
        vowels=["a", "e", "i", "o", "u", "\u026a", "\u028a", "\u0259", "\u0254"],
        diphthongs=["a\u026a\u032f", "a\u028a\u032f", "e\u026a\u032f", "o\u028a\u032f"],
        consonants=["p", "t", "k", "m", "n"],
    )
    resolved = resolve_orthography(ph)
    assert "a\u026a\u032f" in resolved.phoneme_map
    assert len(resolved.phoneme_map["a\u026a\u032f"]) >= 2

    # word_gen can draw diphthongs directly as single syllable nuclei
    rng = random.Random(19)
    seen_diph = False
    for _ in range(120):
        syl = generate_syllable(ph, rng, engine=eng)
        if any(p in ph.diphthongs for p in syl):
            seen_diph = True
            break
    assert seen_diph is True


def test_e1_3_atr_rtr_vowel_harmony() -> None:
    eng = get_feature_engine()
    vowels = ["i", "u", "e", "o", "\u026a", "\u028a", "\u025b", "\u0254", "a"]
    plus_atr, minus_atr, neutral = partition_vowel_harmony(vowels, "atr", eng)
    assert {"i", "u", "e", "o"} <= set(plus_atr)
    assert {"\u026a", "\u028a", "\u025b", "\u0254"} <= set(minus_atr)
    assert "a" in neutral

    # Neutral /a/ is transparent when searching backwards for an ATR trigger
    assert affix_conditioning_matches("harmony:atr", ["k", "o", "l", "a"], eng) is True
    assert affix_conditioning_matches("harmony:rtr", ["k", "o", "l", "a"], eng) is False
    assert affix_conditioning_matches("harmony:rtr", ["k", "\u0254", "l", "a"], eng) is True
    assert affix_conditioning_matches("harmony:atr", ["k", "\u0254", "l", "a"], eng) is False


def test_e1_4_circumfixes_and_reduplication_roundtrip() -> None:
    eng = get_feature_engine()
    stem = ["p", "a", "t", "a"]
    assert apply_reduplication_to_stem(stem, "full", eng) == ([], ["p", "a", "t", "a"], ["p", "a", "t", "a"])
    assert apply_reduplication_to_stem(stem, "cv_prefix", eng) == (["p", "a"], ["p", "a", "t", "a"], [])
    assert apply_reduplication_to_stem(stem, "cvc_prefix", eng) == (["p", "a", "t"], ["p", "a", "t", "a"], [])
    assert apply_reduplication_to_stem(stem, "cv_suffix", eng) == ([], ["p", "a", "t", "a"], ["t", "a"])
    assert apply_reduplication_to_stem(["k", "a", "l", "o", "m"], "cvc_suffix", eng) == (
        [], ["k", "a", "l", "o", "m"], ["l", "o", "m"]
    )

    ph = PhonologyConfig(vowels=["a", "e", "i", "o", "u"], consonants=["p", "t", "k", "m", "n", "\u0261"])
    v_par = MorphParadigm(
        paradigm_id="v_circ",
        pos="VERB",
        affixes=[
            AffixRule(
                rule_id="ptcp",
                position="circumfix",
                slot=1,
                ipa=["\u0261", "e"],
                circumfix_suffix_ipa=["t"],
                features={"VerbForm": "Part", "Tense": "Past"},
            ),
            AffixRule(
                rule_id="plur_red",
                position="reduplication",
                slot=1,
                redup_mode="cv_prefix",
                features={"Aspect": "Hab"},
            ),
        ],
    )
    lex_make = Lexeme(lexeme_id="make", ipa=["m", "a", "k"], pos="VERB", concepts=["make|VERB"])
    ipa_c, bnds_c, plen_c = assemble_cell_with_boundaries(lex_make, v_par, {"VerbForm": "Part", "Tense": "Past"})
    assert ipa_c == ["\u0261", "e", "m", "a", "k", "t"]
    assert plen_c == 2
    assert 2 in bnds_c and 5 in bnds_c

    st = LanguageState(
        metadata=LanguageMetadata(node_id="c", name="Circ"),
        phonology=ph,
        lexicon={"make": lex_make},
        paradigms={"v_circ": v_par},
    )
    ridx = ReverseIndex.build(st)
    surf_circ = ph.ipa_to_orthography(ipa_c).lower()
    hits_c = ridx.lookup_candidates(surf_circ, st)
    assert any(h.lexeme_id == "make" and h.features.get("VerbForm") == "Part" for h in hits_c)

    ipa_r, _ = v_par.inflect(lex_make, {"Aspect": "Hab"})
    assert ipa_r == ["m", "a", "m", "a", "k"]
    surf_red = ph.ipa_to_orthography(ipa_r).lower()
    hits_r = ridx.lookup_candidates(surf_red, st)
    assert any(h.lexeme_id == "make" and h.features.get("Aspect") == "Hab" for h in hits_r)


def test_e1_5_num_noun_order_degree_and_stassen_comparison() -> None:
    ph = PhonologyConfig(vowels=["a", "e", "i", "o", "u"], consonants=["p", "t", "k", "m", "n", "s", "b", "d", "l"])
    n_par = MorphParadigm(
        paradigm_id="n",
        pos="NOUN",
        affixes=[
            AffixRule(rule_id="abl", position="suffix", slot=1, ipa=["d", "e"], features={"Case": "Abl"}),
            AffixRule(rule_id="loc", position="suffix", slot=1, ipa=["n", "a"], features={"Case": "Loc"}),
        ],
    )
    a_par = MorphParadigm(
        paradigm_id="a",
        pos="ADJ",
        affixes=[
            AffixRule(rule_id="cmp", position="suffix", slot=1, ipa=["e", "r"], features={"Degree": "Cmp"}),
            AffixRule(rule_id="sup", position="suffix", slot=1, ipa=["i", "s"], features={"Degree": "Sup"}),
        ],
    )
    lex = {
        "dog": Lexeme(lexeme_id="dog", ipa=["k", "a", "n"], pos="NOUN", concepts=["dog|NOUN"]),
        "cat": Lexeme(lexeme_id="cat", ipa=["m", "i", "s"], pos="NOUN", concepts=["cat|NOUN"]),
        "two": Lexeme(lexeme_id="two", ipa=["d", "u"], pos="NUM", concepts=["two|NUM"]),
        "big": Lexeme(lexeme_id="big", ipa=["b", "i", "k"], pos="ADJ", concepts=["big|ADJ"]),
        "be": Lexeme(lexeme_id="be", ipa=["e", "s"], pos="VERB", concepts=["be|VERB"]),
        "than": Lexeme(lexeme_id="than", ipa=["t", "a", "n"], pos="ADP", concepts=["than|ADP"]),
        "exceed": Lexeme(lexeme_id="exceed", ipa=["p", "a", "s"], pos="VERB", concepts=["exceed|VERB"]),
    }

    # Test Noun-Numeral order
    st_nn = LanguageState(
        metadata=LanguageMetadata(node_id="nn", name="NounNum"),
        phonology=ph,
        syntax=SyntaxProfile(num_noun_order="noun_num", comparison_strategy="particle"),
        lexicon=lex,
        paradigms={"n": n_par, "a": a_par},
    )
    ir_num = SentenceIR(
        root_id=2,
        tokens=[
            TokenIR(token_id=0, head_id=1, dep_rel="nummod", concept_id="two|NUM", pos="NUM"),
            TokenIR(token_id=1, head_id=2, dep_rel="nsubj", concept_id="dog|NOUN", pos="NOUN", features={"Number": "Plur"}),
            TokenIR(token_id=2, head_id=-1, dep_rel="root", concept_id="be|VERB", pos="VERB"),
            TokenIR(token_id=3, head_id=2, dep_rel="acomp", concept_id="big|ADJ", pos="ADJ", features={"Degree": "Cmp"}),
            TokenIR(token_id=4, head_id=3, dep_rel="obl:cmp", concept_id="cat|NOUN", pos="NOUN", semantic_role="Standard"),
        ],
    )
    gen = ConlangGenerator()
    out_pt = gen.generate(ir_num, target=st_nn).text.lower()
    assert out_pt.index("kan") < out_pt.index("du")
    assert "biker" in out_pt and "tan mis" in out_pt

    # Ablative, locative, exceed Stassen comparison strategies
    for strat, expected_frag in [
        ("ablative", "misde"),
        ("locative", "misna"),
        ("exceed", "pas mis"),
    ]:
        st_s = st_nn.model_copy(update={"syntax": st_nn.syntax.model_copy(update={"comparison_strategy": strat})})
        out_s = gen.generate(ir_num, target=st_s).text.lower()
        assert expected_frag in out_s, f"{strat}: expected {expected_frag!r} in {out_s!r}"

    # English realiser renders JJR + "than"
    en = EnglishRealiser().realise(ir_num).text.lower()
    assert "bigger than" in en


def test_e1_6_recursive_clauses_questions_imperatives_and_prohibitives() -> None:
    ph = PhonologyConfig(vowels=["a", "e", "i", "o", "u"], consonants=["p", "t", "k", "m", "n", "s", "l", "v"])
    v_par = MorphParadigm(
        paradigm_id="v_q",
        pos="VERB",
        affixes=[AffixRule(rule_id="proh_m", position="prefix", slot=1, ipa=["n", "e"], features={"Mood": "Proh"})],
    )
    base_lex = {
        "dog": Lexeme(lexeme_id="dog", ipa=["k", "a", "n"], pos="NOUN", concepts=["dog|NOUN"]),
        "cat": Lexeme(lexeme_id="cat", ipa=["m", "i", "s"], pos="NOUN", concepts=["cat|NOUN"]),
        "man": Lexeme(lexeme_id="man", ipa=["v", "i", "r"], pos="NOUN", concepts=["man|NOUN"]),
        "see": Lexeme(lexeme_id="see", ipa=["v", "i", "d"], pos="VERB", concepts=["see|VERB"]),
        "run": Lexeme(lexeme_id="run", ipa=["k", "u", "r"], pos="VERB", concepts=["run|VERB"]),
        "and_np": Lexeme(lexeme_id="and_np", ipa=["e", "t"], pos="CCONJ", concepts=["and|CCONJ"]),
        "and_cl": Lexeme(lexeme_id="and_cl", ipa=["k", "e"], pos="CCONJ", concepts=["and_cl|CCONJ"]),
        "q_part": Lexeme(lexeme_id="q_part", ipa=["m", "a"], pos="PART", concepts=["q_part|PART"]),
        "not": Lexeme(lexeme_id="not", ipa=["n", "o"], pos="PART", concepts=["not|PART"]),
        "proh": Lexeme(lexeme_id="proh", ipa=["n", "i"], pos="PART", concepts=["proh|PART"]),
        "who": Lexeme(lexeme_id="who", ipa=["k", "i"], pos="PRON", concepts=["who|PRON"], inherent_features={"PronType": "Int"}),
        "him": Lexeme(lexeme_id="him", ipa=["i", "l"], pos="PRON", concepts=["he|PRON"], inherent_features={"Person": "3", "Number": "Sing"}),
    }
    st = LanguageState(
        metadata=LanguageMetadata(node_id="mc", name="MultiClause"),
        phonology=ph,
        syntax=SyntaxProfile(
            clause_order="SVO",
            rel_clause_order="rel_n",
            resumptive_cutoff="direct_object",
            polar_q_strategy="particle_final",
            wh_strategy="in_situ",
            prohibitive_strategy="dedicated_particle",
            analytic_markers={
                "Coord=NP": "and_np",
                "Coord=Clause": "and_cl",
                "Mood=Int": "q_part",
                "Polarity=Neg": "not",
                "Mood=Imp|Polarity=Neg": "proh",
            },
        ),
        lexicon=base_lex,
        paradigms={"v_q": v_par},
    )
    gen = ConlangGenerator()

    # 1. NP vs Clause coordinator split
    ir_np = SentenceIR(
        root_id=3,
        tokens=[
            TokenIR(token_id=0, head_id=3, dep_rel="nsubj", concept_id="dog|NOUN", pos="NOUN"),
            TokenIR(token_id=1, head_id=0, dep_rel="cc", concept_id="and|CCONJ", pos="CCONJ", features={"CoordScope": "np"}),
            TokenIR(token_id=2, head_id=0, dep_rel="conj", concept_id="cat|NOUN", pos="NOUN"),
            TokenIR(token_id=3, head_id=-1, dep_rel="root", concept_id="run|VERB", pos="VERB"),
        ],
    )
    assert "kan et mis" in gen.generate(ir_np, target=st).text.lower()

    ir_cl = SentenceIR(
        root_id=1,
        tokens=[
            TokenIR(token_id=0, head_id=1, dep_rel="nsubj", concept_id="dog|NOUN", pos="NOUN"),
            TokenIR(token_id=1, head_id=-1, dep_rel="root", concept_id="run|VERB", pos="VERB"),
            TokenIR(token_id=2, head_id=1, dep_rel="cc", concept_id="and|CCONJ", pos="CCONJ", features={"CoordScope": "clause"}),
            TokenIR(token_id=3, head_id=4, dep_rel="nsubj", concept_id="cat|NOUN", pos="NOUN"),
            TokenIR(token_id=4, head_id=1, dep_rel="conj", concept_id="run|VERB", pos="VERB"),
        ],
    )
    out_cl = gen.generate(ir_cl, target=st).text
    assert "ke" in out_cl.lower()

    # Analyser recovers recursive conj clause
    ana_cl = ConlangAnalyser().analyse(out_cl, st)
    assert len(ana_cl.ir.clause_heads()) >= 2

    # 2. Relative clause (rel_n) with Keenan-Comrie resumptive pronoun on direct object
    ir_rel = SentenceIR(
        root_id=1,
        tokens=[
            TokenIR(token_id=0, head_id=1, dep_rel="nsubj", concept_id="man|NOUN", pos="NOUN", features={"Gender": "Masc"}),
            TokenIR(token_id=1, head_id=-1, dep_rel="root", concept_id="run|VERB", pos="VERB"),
            TokenIR(token_id=2, head_id=0, dep_rel="acl:relcl", concept_id="see|VERB", pos="VERB"),
            TokenIR(token_id=3, head_id=2, dep_rel="nsubj", concept_id="dog|NOUN", pos="NOUN"),
            TokenIR(token_id=4, head_id=2, dep_rel="obj", concept_id="who|PRON", pos="PRON", features={"PronType": "Rel"}),
        ],
    )
    out_rel = gen.generate(ir_rel, target=st).text.lower()
    assert out_rel.index("kan vid il") < out_rel.index("vir")

    # 3. Polar Q particle_final (emitted once at end, not duplicated)
    ir_pq = SentenceIR(
        root_id=1,
        sentence_type="interrogative",
        question_type="polar",
        punctuation="?",
        tokens=[
            TokenIR(token_id=0, head_id=1, dep_rel="nsubj", concept_id="dog|NOUN", pos="NOUN"),
            TokenIR(token_id=1, head_id=-1, dep_rel="root", concept_id="run|VERB", pos="VERB"),
        ],
    )
    out_pq = gen.generate(ir_pq, target=st).text.lower()
    assert out_pq.endswith("ma?")
    assert out_pq.count("ma") == 1

    # 4. Wh in-situ vs fronting
    ir_wh = SentenceIR(
        root_id=1,
        sentence_type="interrogative",
        question_type="wh",
        punctuation="?",
        tokens=[
            TokenIR(token_id=0, head_id=1, dep_rel="nsubj", concept_id="dog|NOUN", pos="NOUN"),
            TokenIR(token_id=1, head_id=-1, dep_rel="root", concept_id="see|VERB", pos="VERB"),
            TokenIR(token_id=2, head_id=1, dep_rel="obj", concept_id="who|PRON", pos="PRON", features={"PronType": "Int"}),
        ],
    )
    assert gen.generate(ir_wh, target=st).text.lower().endswith("ki?")
    st_front = st.model_copy(update={"syntax": st.syntax.model_copy(update={"wh_strategy": "fronting"})})
    assert gen.generate(ir_wh, target=st_front).text.lower().startswith("ki ")

    # 5. Prohibitive dedicated particle vs dedicated affix
    ir_proh = SentenceIR(
        root_id=0,
        sentence_type="imperative",
        is_prohibitive=True,
        punctuation="!",
        tokens=[TokenIR(token_id=0, head_id=-1, dep_rel="root", concept_id="run|VERB", pos="VERB", features={"Mood": "Imp", "Polarity": "Neg"})],
    )
    assert gen.generate(ir_proh, target=st).text.lower().startswith("ni ")
    st_proh_aff = st.model_copy(update={"syntax": st.syntax.model_copy(update={"prohibitive_strategy": "dedicated_affix"})})
    assert "nekur" in gen.generate(ir_proh, target=st_proh_aff).text.lower()
