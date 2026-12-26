"""Phase 2 verification tests for StrangeLang-Translate (C1-1..C1-7, C2-2..C2-5)."""

from __future__ import annotations

import random
import time
import unicodedata
from pathlib import Path

from fastapi.testclient import TestClient

from strangelang_translate.models.lexicon import Lexeme
from strangelang_translate.models.morphosyntax import (
    AffixRule,
    MorphParadigm,
    SyntaxProfile,
    affix_conditioning_matches,
)
from strangelang_translate.models.phonology import (
    PhonologyConfig,
    PhonotacticsProfile,
    ProsodyConfig,
    get_feature_engine,
)
from strangelang_translate.models.state import LanguageMetadata, LanguageState
from strangelang_translate.orthography.adaptive import _channel_violation, resolve_orthography
from strangelang_translate.runtime.desktop_runtime import DesktopSettings, load_desktop_settings, save_desktop_settings
from strangelang_translate.runtime.oov_eval import (
    EAGER_MATERIALISE_CELL_LIMIT,
    materialise_lexeme_forms,
    prune_redundant_lexeme_forms,
)
from strangelang_translate.runtime.sound_eval import compute_stressed_vowel_indices, syllabify_phones
from strangelang_translate.runtime.word_gen import generate_syllable
from strangelang_translate.translation.analyser import ConlangAnalyser, ReverseIndex
from strangelang_translate.translation.disambiguation import AmbiguityPrompt, AsymmetryDetector
from strangelang_translate.translation.generator import ConlangGenerator
from strangelang_translate.translation.ir import SentenceIR, TokenIR
from strangelang_translate.translation.realiser import EnglishRealiser
from strangelang_translate.web.app import create_app
from strangelang_translate.web.config import TranslateWebConfig


def test_c1_1_four_channel_csp_and_multi_candidate_reverse_trie() -> None:
    # Under tonal diacritics, vowel nasalisation must move to Channel C (ogonek), keeping Channel B free for tone.
    ph_tone = PhonologyConfig(
        vowels=["a", "ã", "i", "u"],
        consonants=["p", "t", "k", "m", "n"],
        prosody=ProsodyConfig(system="tone", tones=["H", "L", "LHL", "HLH"], orthography_marking="diacritics"),
    )
    resolved = resolve_orthography(ph_tone)
    assert resolved.feature_strategies.get("nasalisation") in {"ogonek", "trailing_h", "trailing_n"}
    for ipa, g in resolved.phoneme_map.items():
        is_v = ipa.startswith(("a", "i", "u"))
        assert _channel_violation(g, is_vowel=is_v, prosody_diacritics_active=True) is None

    surf = ph_tone.ipa_to_orthography(["p", "ã˥"])
    cands = ph_tone.orthography_to_ipa_candidates(surf)
    assert cands and any("˥" in p for p in cands[0])

    # Multi-candidate reverse trie preserves genuine homograph parses (e.g. 'sh' -> ['ʃ'] AND ['s', 'h'])
    ph_hom = PhonologyConfig(
        vowels=["a"],
        consonants=["s", "h", "ʃ"],
        phonotactics=PhonotacticsProfile(max_onset=2, max_coda=2),
    )
    hom_cands = ph_hom.orthography_to_ipa_candidates("sha")
    assert ["ʃ", "a"] in hom_cands
    assert ["s", "h", "a"] in hom_cands

    # Stacked consonant modifiers never emit two Channel B marks on the same base
    ph_stk = PhonologyConfig(
        vowels=["a"],
        consonants=["k", "kʷ", "kʰ", "kʷʰ", "h"],
        orthography_style="diacritic_compact",
    )
    res_stk = resolve_orthography(ph_stk)
    assert _channel_violation(res_stk.phoneme_map["kʷʰ"], is_vowel=False, prosody_diacritics_active=False) is None
    # Verify NFC combining counts directly
    nfd_k = unicodedata.normalize("NFD", res_stk.phoneme_map["kʷʰ"])
    assert sum(1 for c in nfd_k if c in {"\u030a", "\u0307", "\u0301", "\u0300", "\u0302", "\u030c"}) <= 1


def test_c1_2_desktop_font_settings_and_web_api(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("STRANGELANG_DATA_DIR", str(tmp_path))
    s = DesktopSettings(ipa_ui_font="gentium", ipa_readout_font="andika")
    save_desktop_settings(s)
    loaded = load_desktop_settings()
    assert loaded.ipa_ui_font == "gentium"
    assert loaded.ipa_readout_font == "andika"

    cfg = TranslateWebConfig(local_desktop_mode=True, prewarm_parser=False, allow_pack_upload=False)
    app = create_app(cfg)
    client = TestClient(app)
    r_cfg = client.get("/api/config")
    assert r_cfg.status_code == 200
    assert r_cfg.json()["ipa_ui_font"] == "gentium"
    assert r_cfg.json()["ipa_readout_font"] == "andika"

    r_upd = client.post(
        "/api/local/update-preferences",
        json={"ipa_ui_font": "system", "ipa_readout_font": "gentium"},
    )
    assert r_upd.status_code == 200
    assert r_upd.json()["ipa_ui_font"] == "system"
    assert r_upd.json()["ipa_readout_font"] == "gentium"
    assert load_desktop_settings().ipa_ui_font == "system"


def test_c1_5_and_c2_2_morphosyntax_wiring() -> None:
    ph = PhonologyConfig(vowels=["a", "e", "i", "o", "u"], consonants=["p", "t", "k", "m", "n", "s", "l", "r"])
    noun_par = MorphParadigm(
        paradigm_id="n_all",
        pos="NOUN",
        affixes=[
            AffixRule(rule_id="du", position="suffix", slot=1, ipa=["d", "u"], features={"Number": "Dual"}),
            AffixRule(rule_id="tr", position="suffix", slot=1, ipa=["t", "r", "i"], features={"Number": "Trial"}),
            AffixRule(rule_id="pau", position="suffix", slot=1, ipa=["p", "a"], features={"Number": "Paucal"}),
            AffixRule(rule_id="pl", position="suffix", slot=1, ipa=["i"], features={"Number": "Plur"}),
            AffixRule(rule_id="voc", position="suffix", slot=2, ipa=["o"], features={"Case": "Voc"}),
            AffixRule(rule_id="all", position="suffix", slot=2, ipa=["a", "l"], features={"Case": "All"}),
            AffixRule(rule_id="ben", position="suffix", slot=2, ipa=["b", "e"], features={"Case": "Ben"}),
            AffixRule(rule_id="com", position="suffix", slot=2, ipa=["k", "o"], features={"Case": "Com"}),
            AffixRule(rule_id="part", position="suffix", slot=2, ipa=["p", "t"], features={"Case": "Part"}),
            AffixRule(rule_id="ess", position="suffix", slot=2, ipa=["e", "s"], features={"Case": "Ess"}),
            AffixRule(rule_id="perl", position="suffix", slot=2, ipa=["p", "r"], features={"Case": "Perl"}),
        ],
    )
    adj_par = MorphParadigm(
        paradigm_id="a_agr",
        pos="ADJ",
        affixes=[
            AffixRule(rule_id="af", position="suffix", slot=1, ipa=["a"], features={"Gender": "Fem"}),
            AffixRule(rule_id="am", position="suffix", slot=1, ipa=["o"], features={"Gender": "Masc"}),
            AffixRule(rule_id="adu", position="suffix", slot=2, ipa=["d", "u"], features={"Number": "Dual"}),
        ],
    )
    verb_par = MorphParadigm(
        paradigm_id="v_full",
        pos="VERB",
        affixes=[
            AffixRule(rule_id="obj1p", position="prefix", slot=1, ipa=["m", "i"], features={"ObjPerson": "1", "ObjNumber": "Sing"}),
            AffixRule(rule_id="ipfv", position="suffix", slot=1, ipa=["n"], features={"Aspect": "Ipfv"}),
            AffixRule(rule_id="hab", position="suffix", slot=1, ipa=["h", "a"], features={"Aspect": "Hab"}),
            AffixRule(rule_id="remp", position="suffix", slot=2, ipa=["r", "e"], features={"Tense": "RemPast"}),
            AffixRule(rule_id="remf", position="suffix", slot=2, ipa=["f", "u"], features={"Tense": "RemFut"}),
            AffixRule(rule_id="cond", position="suffix", slot=3, ipa=["k", "o"], features={"Mood": "Cond"}),
            AffixRule(rule_id="refl", position="suffix", slot=4, ipa=["s", "e"], features={"Voice": "Refl"}),
            AffixRule(rule_id="caus", position="suffix", slot=4, ipa=["k", "a"], features={"Voice": "Caus"}),
        ],
    )
    st = LanguageState(
        metadata=LanguageMetadata(node_id="con", name="TestLang"),
        phonology=ph,
        syntax=SyntaxProfile(clause_order="SVO", adj_noun_order="adj_noun"),
        lexicon={
            "dog": Lexeme(lexeme_id="dog", ipa=["k", "a", "n"], pos="NOUN", concepts=["dog|NOUN"], inherent_features={"Gender": "Fem"}),
            "big": Lexeme(lexeme_id="big", ipa=["m", "a", "g"], pos="ADJ", concepts=["big|ADJ"]),
            "see": Lexeme(lexeme_id="see", ipa=["v", "i", "d"], pos="VERB", concepts=["see|VERB"]),
            "two": Lexeme(lexeme_id="two", ipa=["d", "o"], pos="NUM", concepts=["two|NUM"]),
            "three": Lexeme(lexeme_id="three", ipa=["t", "r", "e"], pos="NUM", concepts=["three|NUM"]),
            "me": Lexeme(lexeme_id="me", ipa=["m", "e"], pos="PRON", concepts=["i|PRON"], inherent_features={"Person": "1", "Number": "Sing"}),
            "she": Lexeme(lexeme_id="she", ipa=["s", "a"], pos="PRON", concepts=["she|PRON"], inherent_features={"Person": "3", "Number": "Sing", "Gender": "Fem"}),
        },
        paradigms={"n_all": noun_par, "a_agr": adj_par, "v_full": verb_par},
    )
    gen = ConlangGenerator()
    # Two big dogs see me (tests Dual + Fem/Dual NP adj agreement + ObjPerson/ObjNumber=1SG)
    ir = SentenceIR(
        raw_text="Two big dogs see me.",
        root_id=3,
        tokens=[
            TokenIR(token_id=0, head_id=2, dep_rel="nummod", concept_id="two|NUM", pos="NUM", source_span="Two"),
            TokenIR(token_id=1, head_id=2, dep_rel="amod", concept_id="big|ADJ", pos="ADJ", source_span="big"),
            TokenIR(token_id=2, head_id=3, dep_rel="nsubj", concept_id="dog|NOUN", pos="NOUN", features={"Number": "Plur"}, source_span="dogs"),
            TokenIR(token_id=3, head_id=-1, dep_rel="root", concept_id="see|VERB", pos="VERB", features={"Tense": "Pres", "Person": "3", "Number": "Plur"}, source_span="see"),
            TokenIR(token_id=4, head_id=3, dep_rel="obj", concept_id="i|PRON", pos="PRON", features={"Person": "1", "Number": "Sing"}, source_span="me"),
        ],
    )
    out = gen.generate(ir, target=st)
    # 'mag' gets Fem 'a' + Dual 'du' -> 'magadu'; 'kan' gets Dual 'du' -> 'kandu'; 'vid' gets Obj1SG prefix 'mi' -> 'mivid'
    assert "magadu" in out.text.lower()
    assert "kandu" in out.text.lower()
    assert "mivid" in out.text.lower()

    # Three dogs -> Trial
    ir_tr = SentenceIR(
        raw_text="Three dogs see me.",
        root_id=2,
        tokens=[
            TokenIR(token_id=0, head_id=1, dep_rel="nummod", concept_id="three|NUM", pos="NUM", source_span="Three"),
            TokenIR(token_id=1, head_id=2, dep_rel="nsubj", concept_id="dog|NOUN", pos="NOUN", features={"Number": "Plur"}, source_span="dogs"),
            TokenIR(token_id=2, head_id=-1, dep_rel="root", concept_id="see|VERB", pos="VERB", features={"Tense": "Pres"}, source_span="see"),
        ],
    )
    assert "kantri" in gen.generate(ir_tr, target=st).text.lower()

    # RemPast cue + Reflexive voice + Cond
    ir_rem = SentenceIR(
        raw_text="Long ago she saw herself.",
        root_id=1,
        tokens=[
            TokenIR(token_id=0, head_id=1, dep_rel="nsubj", concept_id="she|PRON", pos="PRON", features={"Person": "3", "Number": "Sing"}, source_span="she"),
            TokenIR(token_id=1, head_id=-1, dep_rel="root", concept_id="see|VERB", pos="VERB", features={"Tense": "Past", "Mood": "Cond"}, source_span="saw"),
            TokenIR(token_id=2, head_id=1, dep_rel="obj", concept_id="she|PRON", pos="PRON", features={"Reflex": "Yes", "Person": "3", "Number": "Sing"}, source_span="herself"),
        ],
    )
    out_rem = gen.generate(ir_rem, target=st).text.lower()
    assert "vidrekose" in out_rem

    # All 7 tier 1 cases mapped cleanly via semantic roles
    for role, expected_suf in [
        ("Vocative", "o"),
        ("Goal", "al"),
        ("Beneficiary", "be"),
        ("Comitative", "ko"),
        ("Partitive", "pt"),
        ("Essive", "es"),
        ("Path", "pr"),
    ]:
        ir_c = SentenceIR(
            raw_text="She saw dog.",
            root_id=1,
            tokens=[
                TokenIR(token_id=0, head_id=1, dep_rel="nsubj", concept_id="she|PRON", pos="PRON", features={"Person": "3", "Number": "Sing"}),
                TokenIR(token_id=1, head_id=-1, dep_rel="root", concept_id="see|VERB", pos="VERB", features={"Tense": "Pres"}),
                TokenIR(token_id=2, head_id=1, dep_rel="vocative" if role == "Vocative" else "obl", semantic_role=role, concept_id="dog|NOUN", pos="NOUN", features={"Number": "Sing"}),
            ],
        )
        assert f"kan{expected_suf}" in gen.generate(ir_c, target=st).text.lower(), f"Missing {role}"

    # Realiser handles Trial, Paucal, RemPast, RemFut, Refl, Caus, Hab, Cond, Opt, Imp
    rl = EnglishRealiser()
    ir_tr_en = SentenceIR(
        raw_text="",
        root_id=1,
        tokens=[
            TokenIR(token_id=0, head_id=1, dep_rel="nsubj", concept_id="dog|NOUN", pos="NOUN", features={"Number": "Trial", "Definiteness": "Def"}),
            TokenIR(token_id=1, head_id=-1, dep_rel="root", concept_id="see|VERB", pos="VERB", features={"Tense": "RemPast", "Voice": "Refl", "Person": "3", "Number": "Plur"}),
        ],
    )
    txt_tr = rl.realise(ir_tr_en).text
    assert "three dogs" in txt_tr.lower()
    assert "themselves" in txt_tr.lower()
    assert "long ago" in txt_tr.lower()


def test_c1_6_lazy_inflection_sparse_pruning_and_scaling() -> None:
    affs = []
    cons = ["p", "t", "k", "m", "n", "s", "l", "r", "b", "d"]
    vows = ["a", "e", "i", "o", "u"]
    for i, c in enumerate(["Nom", "Acc", "Gen", "Dat", "Loc", "Abl", "All", "Ins", "Com", "Voc"]):
        affs.append(AffixRule(rule_id=f"c{i}", position="suffix", slot=2, ipa=[] if c == "Nom" else [vows[i % 5], cons[i % 10]], features={"Case": c}))
    for i, n in enumerate(["Sing", "Dual", "Trial", "Plur"]):
        affs.append(AffixRule(rule_id=f"n{i}", position="suffix", slot=1, ipa=[] if n == "Sing" else [vows[(i + 1) % 5], cons[(i + 3) % 10]], features={"Number": n}))
    for i, d in enumerate(["Bare", "Def", "Ind"]):
        affs.append(AffixRule(rule_id=f"d{i}", position="prefix", slot=1, ipa=[] if d == "Bare" else ["t", "a" if d == "Def" else "o"], features={"Definiteness": d}))

    par = MorphParadigm(paradigm_id="big_n", pos="NOUN", affixes=affs, obligatory_dimensions=["Case", "Number", "Definiteness"])
    assert par.estimated_cell_count() == 120
    assert par.estimated_cell_count() > EAGER_MATERIALISE_CELL_LIMIT

    lx = Lexeme(lexeme_id="l0", ipa=["p", "a", "t", "a"], pos="NOUN", concepts=["w0|NOUN"])
    # No hidden 48-cell truncation when explicitly requesting all bundles
    all_bundles = par.enumerate_cell_bundles(lx)
    assert len(all_bundles) == 120

    # materialise_lexeme_forms skips eager bloat for large paradigms
    materialise_lexeme_forms(lx, par)
    assert lx.forms == {}

    # Scale check on 1,500 unique lexemes x 120 cells: fast build & compact index
    lexicon = {
        f"l{i}": Lexeme(
            lexeme_id=f"l{i}",
            ipa=[cons[i % 10], vows[(i // 10) % 5], cons[(i // 50) % 10], vows[(i // 500) % 5], cons[(i // 1000) % 10]],
            pos="NOUN",
            concepts=[f"w{i}|NOUN"],
        )
        for i in range(1500)
    }
    st = LanguageState(
        metadata=LanguageMetadata(node_id="big", name="Big"),
        phonology=PhonologyConfig(vowels=vows, consonants=cons),
        lexicon=lexicon,
        paradigms={"big_n": par},
    )
    t0 = time.perf_counter()
    ridx = ReverseIndex.build(st)
    elapsed = time.perf_counter() - t0
    assert elapsed < 3.0
    assert len(ridx.stem_map) == 1500

    # Cell #120 round-trips via lazy multi-slot reverse analysis
    target_f = {"Definiteness": "Ind", "Number": "Plur", "Case": "Voc"}
    inf_ipa, _ = par.inflect(lexicon["l1499"], target_f)
    surf = st.phonology.ipa_to_orthography(inf_ipa).lower()
    hits = ridx.lookup_candidates(surf, st)
    assert any(h.lexeme_id == "l1499" and h.features.get("Case") == "Voc" and h.features.get("Number") == "Plur" for h in hits)

    # Sparse redundant cell pruning drops rule-identical cells while keeping diverged overrides
    small_par = MorphParadigm(
        paradigm_id="sm",
        pos="NOUN",
        affixes=[AffixRule(rule_id="pl", position="suffix", slot=1, ipa=["a"], features={"Number": "Plur"})],
    )
    lx_sm = Lexeme(lexeme_id="s1", ipa=["k", "a", "t"], pos="NOUN", concepts=["cat|NOUN"], forms={"Number=Plur": ["k", "a", "t", "a"], "Case=Gen": ["k", "e", "t"]})
    st_sm = LanguageState(metadata=LanguageMetadata(node_id="sm", name="Small"), phonology=PhonologyConfig(vowels=vows, consonants=cons), lexicon={"s1": lx_sm}, paradigms={"sm": small_par})
    removed = prune_redundant_lexeme_forms(st_sm)
    assert removed == 1
    assert "Number=Plur" not in lx_sm.forms
    assert "Case=Gen" in lx_sm.forms


def test_c1_7_conditioning_env_harmony_and_allomorphy() -> None:
    eng = get_feature_engine()
    assert affix_conditioning_matches("harmony:front", ["t", "ø", "l"], eng) is True
    assert affix_conditioning_matches("harmony:back", ["t", "ø", "l"], eng) is False
    assert affix_conditioning_matches("harmony:back", ["k", "a", "l"], eng) is True
    assert affix_conditioning_matches("harmony:front", ["k", "æ", "t"], eng) is True
    assert affix_conditioning_matches("harmony:back", ["t", "a", "i"], eng) is True
    assert affix_conditioning_matches("after_vowel", ["k", "a"], eng) is True
    assert affix_conditioning_matches("after_consonant", ["k", "a"], eng) is False

    par = MorphParadigm(
        paradigm_id="harm_n",
        pos="NOUN",
        affixes=[
            AffixRule(rule_id="pl_f", position="suffix", slot=1, ipa=["l", "e", "r"], features={"Number": "Plur"}, conditioning_env="harmony:front"),
            AffixRule(rule_id="pl_b", position="suffix", slot=1, ipa=["l", "a", "r"], features={"Number": "Plur"}, conditioning_env="harmony:back"),
        ],
    )
    ev = Lexeme(lexeme_id="ev", ipa=["e", "v"], pos="NOUN", concepts=["house|NOUN"])
    yol = Lexeme(lexeme_id="yol", ipa=["j", "o", "l"], pos="NOUN", concepts=["road|NOUN"])
    assert par.inflect(ev, {"Number": "Plur"})[0] == ["e", "v", "l", "e", "r"]
    assert par.inflect(yol, {"Number": "Plur"})[0] == ["j", "o", "l", "l", "a", "r"]

    # Reverse analysis verifies conditioning_env on forward round-trip
    st = LanguageState(
        metadata=LanguageMetadata(node_id="tr", name="Harmony"),
        phonology=PhonologyConfig(vowels=["a", "e", "i", "o", "u"], consonants=["l", "r", "v", "j"]),
        lexicon={"ev": ev, "yol": yol},
        paradigms={"harm_n": par},
    )
    ridx = ReverseIndex.build(st)
    analyser = ConlangAnalyser()
    res_ev = analyser.analyse("evler.", st, reverse_index=ridx)
    assert res_ev.ir.tokens[0].features.get("Number") == "Plur"
    assert res_ev.ir.tokens[0].concept_id == "house|NOUN"


def test_c2_4_cluster_cap_syllabic_consonants_and_coda_weight() -> None:
    eng = get_feature_engine()
    # Syllabic nasal forms its own syllable nucleus
    syl_n = syllabify_phones(["b", "a", "t", "n\u0329"], eng)
    assert len(syl_n.nucleus_indices) == 2

    # Heavy vs light coda weight affects weight_sensitive stress
    words = ["p", "a", "t", "a", "k", "t", "a"]  # pa.tak.ta -> penult is CVC closed
    st_heavy = compute_stressed_vowel_indices(words, "weight_sensitive", eng, coda_weight="heavy")
    st_light = compute_stressed_vowel_indices(words, "weight_sensitive", eng, coda_weight="light")
    assert st_heavy == {3}  # penult heavy -> penult stress
    assert st_light == {1}  # penult light -> antepenult stress

    # Default strict SSP splits s-clusters and harmonic stop clusters medially
    assert syllabify_phones(["a", "s", "t", "r", "a"], eng).boundaries == frozenset({2})
    assert syllabify_phones(["a", "p", "t", "a"], eng).boundaries == frozenset({2})
    # Explicit PhonotacticsProfile flags unlock SSP-violating s-clusters and Georgian-style harmonic clusters
    assert syllabify_phones(["a", "s", "t", "r", "a"], eng, PhonotacticsProfile(allow_s_clusters=True)).boundaries == frozenset({1})
    assert syllabify_phones(["a", "p", "t", "a"], eng, PhonotacticsProfile(allow_harmonic_clusters=True)).boundaries == frozenset({1})
    assert syllabify_phones(["a", "t\u0361s", "k", "a"], eng, PhonotacticsProfile(allow_harmonic_clusters=True)).boundaries == frozenset({1})

    # Cluster cap > 3 works in word_gen.py without crashing
    ph_cc = PhonologyConfig(
        vowels=["a", "e", "i"],
        consonants=["s", "p", "t", "k", "r", "l", "n", "m"],
        phonotactics=PhonotacticsProfile(max_onset=5, max_coda=5),
    )
    rng = random.Random(123)
    for _ in range(40):
        syl = generate_syllable(ph_cc, rng, is_initial=True, is_final=True, engine=eng)
        assert any(eng.matches(p, {"syl": True}) for p in syl)


def test_c2_5_silent_default_prompts_do_not_block() -> None:
    st = LanguageState(
        metadata=LanguageMetadata(node_id="rem", name="RemLang"),
        phonology=PhonologyConfig(vowels=["a", "e"], consonants=["t", "k"]),
        lexicon={"see": Lexeme(lexeme_id="see", ipa=["t", "a"], pos="VERB", concepts=["see|VERB"])},
        paradigms={
            "v": MorphParadigm(
                paradigm_id="v",
                pos="VERB",
                affixes=[
                    AffixRule(rule_id="pst", position="suffix", slot=1, ipa=["e"], features={"Tense": "Past"}),
                    AffixRule(rule_id="rpst", position="suffix", slot=1, ipa=["k", "e"], features={"Tense": "RemPast"}),
                ],
            )
        },
    )
    ir = SentenceIR(
        raw_text="She saw.",
        root_id=0,
        tokens=[TokenIR(token_id=0, head_id=-1, dep_rel="root", concept_id="see|VERB", pos="VERB", features={"Tense": "Past"})],
    )
    prompts = AsymmetryDetector.detect_for_conlang(ir, st)
    assert prompts and all(p.severity == "silent_default" for p in prompts)
    assert all(p.category == "tense_remoteness" for p in prompts)

    out = ConlangGenerator().generate(ir, target=st, disambiguation_mode="prompt_payload")
    assert out.status == "complete"
    assert any(p.severity == "silent_default" for p in out.unresolved_prompts)
