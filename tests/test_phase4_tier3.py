"""Phase 4 Tier 3 tests: N3-1 (ExtIPA & VoQS), N3-2 (Para-IPA), N3-3 (Rare Typological Features)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from strangelang_translate.models.extipa_voqs import (
    contains_transcription_wrapper,
    parse_extipa_transcription,
    validate_inventory_symbol_not_voqs,
)
from strangelang_translate.models.lexicon import Lexeme
from strangelang_translate.models.morphosyntax import AffixRule, MorphParadigm, SyntaxProfile, resolve_posture_verb
from strangelang_translate.models.phonology import IPASegmenter, PhonologyConfig, ProsodyConfig, get_feature_engine
from strangelang_translate.models.segment import parse_segment
from strangelang_translate.models.state import LanguageMetadata, LanguageState
from strangelang_translate.translation.analyser import ConlangAnalyser
from strangelang_translate.translation.disambiguation import AsymmetryDetector
from strangelang_translate.translation.generator import ConlangGenerator
from strangelang_translate.translation.ir import SentenceIR, TokenIR
from strangelang_translate.translation.realiser import EnglishRealiser


def _make_state(
    *,
    syntax: SyntaxProfile | None = None,
    prosody: ProsodyConfig | None = None,
    lexicon: dict[str, Lexeme] | None = None,
    paradigms: dict[str, MorphParadigm] | None = None,
) -> LanguageState:
    base_lex = {
        "lex_he": Lexeme(lexeme_id="lex_he", ipa=["t", "a"], pos="PRON", concepts=["he|PRON"], inherent_features={"Person": "3", "Number": "Sing"}),
        "lex_she": Lexeme(lexeme_id="lex_she", ipa=["t", "i"], pos="PRON", concepts=["she|PRON"], inherent_features={"Person": "3", "Number": "Sing"}),
        "lex_it": Lexeme(lexeme_id="lex_it", ipa=["t", "u"], pos="PRON", concepts=["it|PRON"], inherent_features={"Person": "3", "Number": "Sing"}),
        "lex_i": Lexeme(lexeme_id="lex_i", ipa=["m", "a"], pos="PRON", concepts=["i|PRON"], inherent_features={"Person": "1", "Number": "Sing"}),
        "lex_we": Lexeme(lexeme_id="lex_we", ipa=["m", "i"], pos="PRON", concepts=["we|PRON"], inherent_features={"Person": "1", "Number": "Plur"}),
        "lex_self": Lexeme(lexeme_id="lex_self", ipa=["s", "e"], pos="PRON", concepts=["self|PRON"], inherent_features={"Reflex": "Yes"}),
        "lex_say": Lexeme(lexeme_id="lex_say", ipa=["k", "a", "l"], pos="VERB", concepts=["say|VERB"]),
        "lex_see": Lexeme(lexeme_id="lex_see", ipa=["v", "i", "d"], pos="VERB", concepts=["see|VERB"]),
        "lex_eat": Lexeme(lexeme_id="lex_eat", ipa=["n", "a", "m"], pos="VERB", concepts=["eat|VERB"]),
        "lex_be": Lexeme(lexeme_id="lex_be", ipa=["e", "s"], pos="VERB", concepts=["be|VERB"]),
        "lex_man": Lexeme(lexeme_id="lex_man", ipa=["p", "a", "t"], pos="NOUN", concepts=["man|NOUN"]),
        "lex_dog": Lexeme(lexeme_id="lex_dog", ipa=["k", "o", "n"], pos="NOUN", concepts=["dog|NOUN"]),
        "lex_tree": Lexeme(lexeme_id="lex_tree", ipa=["t", "o", "l"], pos="NOUN", concepts=["tree|NOUN"]),
        "lex_book": Lexeme(lexeme_id="lex_book", ipa=["b", "u", "k"], pos="NOUN", concepts=["book|NOUN"]),
        "lex_cup": Lexeme(lexeme_id="lex_cup", ipa=["k", "u", "p"], pos="NOUN", concepts=["cup|NOUN"]),
        "lex_leaf": Lexeme(lexeme_id="lex_leaf", ipa=["l", "i", "f"], pos="NOUN", concepts=["leaf|NOUN"]),
        "lex_house": Lexeme(lexeme_id="lex_house", ipa=["d", "o", "m"], pos="NOUN", concepts=["house|NOUN"]),
        "lex_in": Lexeme(lexeme_id="lex_in", ipa=["i", "n"], pos="ADP", concepts=["in|ADP"]),
        "lex_on": Lexeme(lexeme_id="lex_on", ipa=["o", "n"], pos="ADP", concepts=["on|ADP"]),
        "lex_that": Lexeme(lexeme_id="lex_that", ipa=["t", "o"], pos="DET", concepts=["that|DET"]),
        "lex_that_comp": Lexeme(lexeme_id="lex_that_comp", ipa=["k", "e"], pos="SCONJ", concepts=["that|SCONJ"]),
        "lex_sit": Lexeme(lexeme_id="lex_sit", ipa=["s", "i", "t"], pos="VERB", concepts=["sit|VERB"]),
        "lex_stand": Lexeme(lexeme_id="lex_stand", ipa=["s", "t", "a"], pos="VERB", concepts=["stand|VERB"]),
        "lex_lie": Lexeme(lexeme_id="lex_lie", ipa=["l", "a", "j"], pos="VERB", concepts=["lie|VERB"]),
        "lex_hang": Lexeme(lexeme_id="lex_hang", ipa=["h", "a", "ŋ"], pos="VERB", concepts=["hang|VERB"]),
    }
    if lexicon:
        base_lex.update(lexicon)
    return LanguageState(
        metadata=LanguageMetadata(node_id="t3", name="Tier3Lang"),
        phonology=PhonologyConfig(prosody=prosody or ProsodyConfig()),
        lexicon=base_lex,
        paradigms=paradigms or {},
        syntax=syntax or SyntaxProfile(),
    )


# ── N3-1: ExtIPA & VoQS ───────────────────────────────────────────────────────

EXTIPA_CONSONANTS = [
    "𝼃", "𝼁", "𝼇", "ʩ", "𝼀", "ꞯ", "𝼂", "ʪ", "ʫ",
    "ꞎ", "𝼅", "𝼆", "𝼄", "𝼈", "ʬ", "ʭ", "¡",
]


def test_n3_1_extipa_consonants_and_rank_isolation() -> None:
    data_path = Path(__file__).resolve().parents[1] / "src" / "strangelang_translate" / "data" / "ipa_features.json"
    raw = json.loads(data_path.read_text(encoding="utf-8"))
    segs = raw["segments"]
    eng = get_feature_engine()

    for sym in EXTIPA_CONSONANTS:
        assert sym in segs, f"Missing ExtIPA consonant {sym!r}"
        assert segs[sym]["rank"] == 8
        assert all(isinstance(v, bool) for k, v in segs[sym].items() if k != "rank")
        feats = eng.get_features(sym)
        assert feats["cons"] is True

    # Standard IPA nearest-segment lookup must never be hijacked by rank-8 ExtIPA entries
    assert eng.apply_features("p", {"voi": True}) == "b"
    assert eng.apply_features("s", {"voi": True}) == "z"


def test_n3_1_extipa_diacritics_and_2025_legacy_normalisation() -> None:
    # Legacy U+034B -> canonical 2025 U+033E (fricative nasal escape)
    seg_ne = parse_segment("s\u034b")
    assert "nasal_escape" in seg_ne.modifiers
    assert seg_ne.canonical_str() == "s\u033e"

    # Legacy U+034C -> canonical 2025 U+10790 (velopharyngeal friction)
    seg_vp = parse_segment("s\u034c")
    assert "velopharyngeal_friction" in seg_vp.modifiers
    assert seg_vp.canonical_str() == "s\U00010790"

    # Dentolabial & bidental preserve marks without doubling
    assert parse_segment("p\u0346").canonical_str() == "p\u0346"
    bidental = parse_segment("h\u032a\u0346")
    assert "dental" in bidental.modifiers and "dentolabial" in bidental.modifiers
    assert bidental.canonical_str().count("\u032a") == 1
    assert bidental.canonical_str().count("\u0346") == 1

    # Sliding tie bar, ingressive airflow, partial voicing
    assert IPASegmenter.segment("t\u0362s") == ["t\u0362s"]
    assert IPASegmenter.segment("p\u2193") == ["p\u2193"]
    assert "ingressive" in parse_segment("p\u2193").modifiers
    assert "partial_voicing_init" in parse_segment("b\u1ac1").modifiers


def test_n3_1_voqs_and_uncertainty_wrappers_never_enter_inventory() -> None:
    sample = "{V pa ta V} (.) (ʃ) ((blah)) ◯ Ⓒ Ⓥ {L\u031d ka L\u031d}"
    parsed = parse_extipa_transcription(sample)
    kinds = [sp.kind for sp in parsed.spans]
    assert "voqs" in kinds
    assert "pause" in kinds
    assert "uncertain" in kinds
    assert "unintelligible" in kinds
    assert "indeterminate" in kinds
    # Clean segments only contain genuine IPA segments, never wrappers/placeholders
    assert parsed.clean_segments == ["p", "a", "t", "a", "k", "a"]
    for tok in parsed.clean_segments:
        assert not contains_transcription_wrapper(tok)

    with pytest.raises(ValueError):
        validate_inventory_symbol_not_voqs("{V p V}")
    with pytest.raises(ValidationError):
        PhonologyConfig(consonants=["p", "{F t F}"])
    with pytest.raises(ValidationError):
        PhonologyConfig(consonants=["p", "(ʃ)"])
    with pytest.raises(ValidationError):
        PhonologyConfig(vowels=["a", "Ⓥ"])


# ── N3-2: Para-IPA Regional & Historical Symbols ──────────────────────────────

def test_n3_2_para_ipa_groups_and_americanist_no_tone_split() -> None:
    eng = get_feature_engine()
    for ch in ("ȶ", "ȡ", "ȵ", "ȴ", "ƛ", "č", "š", "ž", "ł", "𝼋", "𝼌", "𝼍", "𝼎", "𝼏", "ƥ", "ƭ", "ƈ", "ƙ", "ʠ", "ɼ", "ƞ"):
        assert eng.get_features(ch)["cons"] is True, f"Expected consonant {ch!r}"
    for v in ("ɿ", "ʅ", "ʮ", "ʯ", "ɷ", "ɩ"):
        assert eng.get_features(v)["syl"] is True, f"Expected vowel {v!r}"

    # Americanist č/š/ž MUST NOT split into c/s/z + rising tone!
    for ch in ("č", "š", "ž"):
        seg = parse_segment(ch)
        assert seg.tone is None
        assert seg.parts == (ch,)
    assert eng.get_features("č")["affricate"] is True
    assert eng.get_features("š")["fricative"] is True
    assert eng.get_features("ž")["voi"] is True

    # Romanisation fallback produces clean readable strings
    ph = PhonologyConfig()
    assert ph.ipa_to_orthography(["č", "a", "š", "ł", "ƛ"]) == "chashlhtl"


# ── N3-3: Rare & Experimental Typological Features ────────────────────────────

def test_n3_3_associated_motion_forward_and_reverse() -> None:
    st = _make_state(
        syntax=SyntaxProfile(associated_motion="andative_venitive", analytic_markers={"AssocMot=And": "lex_am_and"}),
        lexicon={"lex_am_and": Lexeme(lexeme_id="lex_am_and", ipa=["ɡ", "o"], pos="PART", concepts=["am_and|PART"])},
    )
    ir = SentenceIR(
        raw_text="He eats.",
        root_id=2,
        tokens=[
            TokenIR(token_id=1, head_id=2, dep_rel="nsubj", concept_id="he|PRON", pos="PRON", features={"Person": "3", "Number": "Sing"}),
            TokenIR(token_id=2, head_id=-1, dep_rel="root", concept_id="eat|VERB", pos="VERB", features={"Person": "3", "Number": "Sing", "Tense": "Pres", "AssocMot": "And"}),
        ],
    )
    out = ConlangGenerator().generate(ir, st)
    assert "go" in out.text.lower() or "ɡo" in out.ipa

    # Reverse realisation emits "go and"
    en = EnglishRealiser()._realise_clause(ir, ir.by_id(2), is_main=True)
    assert "go" in en and "and" in en

    # "He went and ate" promotion to main event verb with AssocMot=And
    ir_promo = SentenceIR(
        raw_text="He went and ate.",
        root_id=2,
        tokens=[
            TokenIR(token_id=1, head_id=2, dep_rel="nsubj", concept_id="he|PRON", pos="PRON", features={"Person": "3", "Number": "Sing"}),
            TokenIR(token_id=2, head_id=-1, dep_rel="root", concept_id="go|VERB", pos="VERB", features={"Person": "3", "Number": "Sing", "Tense": "Past"}),
            TokenIR(token_id=3, head_id=2, dep_rel="cc", concept_id="and|CCONJ", pos="CCONJ"),
            TokenIR(token_id=4, head_id=2, dep_rel="conj", concept_id="eat|VERB", pos="VERB", features={"Tense": "Past"}),
        ],
    )
    out_promo = ConlangGenerator().generate(ir_promo, st)
    assert "nam" in out_promo.text.lower()
    assert "go" in out_promo.text.lower() or "ɡo" in out_promo.ipa


def test_n3_3_obviation_and_radical_topic_drop() -> None:
    st_obv = _make_state(
        syntax=SyntaxProfile(obviation=True),
        paradigms={
            "NOUN:default": MorphParadigm(
                paradigm_id="NOUN:default",
                pos="NOUN",
                affixes=[AffixRule(rule_id="n_obv", position="suffix", slot=1, ipa=["n", "a"], features={"Obviative": "Obv"})],
            )
        },
    )
    ir = SentenceIR(
        raw_text="Man sees dog.",
        root_id=2,
        tokens=[
            TokenIR(token_id=1, head_id=2, dep_rel="nsubj", concept_id="man|NOUN", pos="NOUN", features={"Number": "Sing"}),
            TokenIR(token_id=2, head_id=-1, dep_rel="root", concept_id="see|VERB", pos="VERB", features={"Tense": "Pres"}),
            TokenIR(token_id=3, head_id=2, dep_rel="obj", concept_id="dog|NOUN", pos="NOUN", features={"Number": "Sing"}),
        ],
    )
    out_obv = ConlangGenerator().generate(ir, st_obv)
    # Object dog gets obviative suffix -na; subject man stays proximate unmarked
    assert "konna" in out_obv.text.lower()
    assert "patna" not in out_obv.text.lower()

    st_drop = _make_state(syntax=SyntaxProfile(radical_topic_drop=True))
    ir_drop = SentenceIR(
        raw_text="Man sees it.",
        root_id=2,
        tokens=[
            TokenIR(token_id=1, head_id=2, dep_rel="nsubj", concept_id="man|NOUN", pos="NOUN", features={"Number": "Sing"}),
            TokenIR(token_id=2, head_id=-1, dep_rel="root", concept_id="see|VERB", pos="VERB", features={"Tense": "Pres"}),
            TokenIR(token_id=3, head_id=2, dep_rel="obj", concept_id="it|PRON", pos="PRON", features={"Person": "3", "Number": "Sing"}),
        ],
    )
    out_drop = ConlangGenerator().generate(ir_drop, st_drop)
    assert "tu" not in out_drop.text.lower().split()


def test_n3_3_logophoric_and_long_distance_reflexive() -> None:
    st = _make_state(
        syntax=SyntaxProfile(
            logophoric_pronouns=True,
            long_distance_reflexive=True,
            analytic_markers={"Logophoric=Yes": "lex_log", "Reflex=LongDist": "lex_ldr"},
        ),
        lexicon={
            "lex_log": Lexeme(lexeme_id="lex_log", ipa=["l", "o", "ɡ"], pos="PRON", concepts=["he|PRON"], inherent_features={"Person": "3", "Logophoric": "Yes"}),
            "lex_ldr": Lexeme(lexeme_id="lex_ldr", ipa=["z", "i", "k"], pos="PRON", concepts=["self|PRON"], inherent_features={"Reflex": "LongDist"}),
        },
    )
    ir = SentenceIR(
        raw_text="He says that he sees him.",
        root_id=2,
        tokens=[
            TokenIR(token_id=1, head_id=2, dep_rel="nsubj", concept_id="he|PRON", pos="PRON", features={"Person": "3", "Number": "Sing"}, coref_group="g1"),
            TokenIR(token_id=2, head_id=-1, dep_rel="root", concept_id="say|VERB", pos="VERB", features={"Tense": "Pres"}),
            TokenIR(token_id=3, head_id=5, dep_rel="mark", concept_id="that|SCONJ", pos="SCONJ"),
            TokenIR(token_id=4, head_id=5, dep_rel="nsubj", concept_id="he|PRON", pos="PRON", features={"Person": "3", "Number": "Sing"}, coref_group="g1"),
            TokenIR(token_id=5, head_id=2, dep_rel="ccomp", concept_id="see|VERB", pos="VERB", features={"Tense": "Pres"}),
            TokenIR(token_id=6, head_id=5, dep_rel="obj", concept_id="he|PRON", pos="PRON", features={"Person": "3", "Number": "Sing"}, coref_group="g1"),
        ],
    )
    prompts = AsymmetryDetector.detect_for_conlang(ir, st)
    assert any(p.category == "logophoricity" for p in prompts)
    out = ConlangGenerator().generate(ir, st)
    assert "loɡ" in out.ipa or "log" in out.text.lower()
    assert "zik" in out.ipa or "zik" in out.text.lower()


def test_n3_3_minimal_augmented_and_spatial_deixis() -> None:
    st = _make_state(
        syntax=SyntaxProfile(
            minimal_augmented_pronouns=True,
            spatial_deixis_system="elevation",
            spatial_for="absolute",
            analytic_markers={"Deixis=Uphill": "lex_dx_up"},
        ),
        lexicon={
            "lex_12_min": Lexeme(lexeme_id="lex_12_min", ipa=["m", "i", "n"], pos="PRON", concepts=["we|PRON"], inherent_features={"Person": "12", "MinAug": "Min", "Clusivity": "Incl", "Number": "Dual"}),
            "lex_12_aug": Lexeme(lexeme_id="lex_12_aug", ipa=["a", "u", "ɡ"], pos="PRON", concepts=["we|PRON"], inherent_features={"Person": "12", "MinAug": "Aug", "Clusivity": "Incl", "Number": "Plur"}),
            "lex_dx_up": Lexeme(lexeme_id="lex_dx_up", ipa=["u", "p", "a"], pos="DET", concepts=["that_uphill|DET"]),
        },
    )
    ir = SentenceIR(
        raw_text="We see that house.",
        root_id=2,
        tokens=[
            TokenIR(token_id=1, head_id=2, dep_rel="nsubj", concept_id="we|PRON", pos="PRON", features={"Person": "1", "Number": "Plur"}),
            TokenIR(token_id=2, head_id=-1, dep_rel="root", concept_id="see|VERB", pos="VERB", features={"Tense": "Pres"}),
            TokenIR(token_id=3, head_id=4, dep_rel="det", concept_id="that|DET", pos="DET"),
            TokenIR(token_id=4, head_id=2, dep_rel="obj", concept_id="house|NOUN", pos="NOUN", features={"Number": "Sing"}),
        ],
    )
    prompts = AsymmetryDetector.detect_for_conlang(ir, st)
    assert any(p.category == "minimal_augmented" for p in prompts)
    assert any(p.category == "spatial_deixis" for p in prompts)
    out = ConlangGenerator().generate(
        ir, st, manual_tags={"tok_1:asymmetry:MinAug": "MinAug=Min|Clusivity=Incl", "tok_3:silent:SpatialDeixis": "Deixis=Uphill"}
    )
    assert "min" in out.text.lower()
    assert "upa" in out.text.lower()

    # Spatial deixis English realisation emits "that uphill house"
    ir_dx = SentenceIR(
        raw_text="That uphill house.",
        root_id=1,
        tokens=[
            TokenIR(token_id=1, head_id=-1, dep_rel="root", concept_id="house|NOUN", pos="NOUN", features={"Number": "Sing", "Deixis": "Uphill"}),
        ],
    )
    np_en = EnglishRealiser()._realise_np(ir_dx, ir_dx.by_id(1), is_subject=True)
    assert np_en[:2] == ["that", "uphill"]


def test_n3_3_posture_blc_types_ii_and_iii() -> None:
    assert resolve_posture_verb("tree", "type_2_three_posture") == "stand"
    assert resolve_posture_verb("book", "type_2_three_posture") == "lie"
    assert resolve_posture_verb("cup", "type_2_three_posture") == "sit"
    assert resolve_posture_verb("leaf", "type_3_positional") == "hang"

    st = _make_state(syntax=SyntaxProfile(posture_blc="type_3_positional"))
    for lemma, expected_ipa in (("tree", "sta"), ("book", "laj"), ("cup", "sit"), ("leaf", "haŋ")):
        ir = SentenceIR(
            raw_text=f"The {lemma} is in the house.",
            root_id=2,
            tokens=[
                TokenIR(token_id=1, head_id=2, dep_rel="nsubj", concept_id=f"{lemma}|NOUN", pos="NOUN", features={"Number": "Sing"}),
                TokenIR(token_id=2, head_id=-1, dep_rel="root", concept_id="be|VERB", pos="VERB", features={"Tense": "Pres"}),
                TokenIR(token_id=3, head_id=2, dep_rel="obl", concept_id="house|NOUN", pos="NOUN", semantic_role="Location", features={"Prep": "in", "Number": "Sing"}),
            ],
        )
        out = ConlangGenerator().generate(ir, st)
        assert expected_ipa in out.ipa, f"Expected {expected_ipa} for {lemma}, got {out.ipa}"


def test_n3_3_genderlect_kin_avoidance_and_ipa_phrase_boundaries() -> None:
    st = _make_state(
        prosody=ProsodyConfig(
            intonation_profile="declar_fall_q_rise",
            tobi_declarative="H* L-L%",
            tobi_polar_question="L* H-H%",
            ipa_phrase_boundaries=True,
        ),
        syntax=SyntaxProfile(
            speaker_genderlect="lexical_and_particle",
            kin_avoidance_register=True,
            analytic_markers={"SpeakerGender=Female": "lex_sg_f"},
        ),
        lexicon={
            "lex_i_f": Lexeme(lexeme_id="lex_i_f", ipa=["f", "a"], pos="PRON", concepts=["i|PRON"], inherent_features={"Person": "1", "Number": "Sing", "SpeakerGender": "Female"}),
            "lex_sg_f": Lexeme(lexeme_id="lex_sg_f", ipa=["w", "a"], pos="PART", concepts=["sg_female|PART"]),
            "lex_eat_avoid": Lexeme(lexeme_id="lex_eat_avoid", ipa=["b", "o", "r"], pos="VERB", concepts=["eat|VERB"], inherent_features={"Register": "Avoidance"}),
        },
    )
    ir = SentenceIR(
        raw_text="I eat?",
        punctuation="?",
        question_type="polar",
        root_id=2,
        tokens=[
            TokenIR(token_id=1, head_id=2, dep_rel="nsubj", concept_id="i|PRON", pos="PRON", features={"Person": "1", "Number": "Sing"}),
            TokenIR(token_id=2, head_id=-1, dep_rel="root", concept_id="eat|VERB", pos="VERB", features={"Tense": "Pres", "SpeakerGender": "Female", "Register": "Avoidance"}),
        ],
    )
    out = ConlangGenerator().generate(ir, st)
    assert "fa" in out.text.lower()
    assert "bor" in out.text.lower()
    assert out.text.lower().rstrip("?").endswith("wa")
    assert "↗ ‖/" in out.ipa
    # Reverse analyser recognises SpeakerGender / Register marker cleanly
    parsed_back = ConlangAnalyser().analyse(out.text, st)
    assert parsed_back is not None
