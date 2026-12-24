"""Tests for deterministic WordGen, sound symbolism, compounding, affix erosion, and synthesise OOV mode."""

from __future__ import annotations

import random

from strangelang_translate.models.lexicon import Lexeme
from strangelang_translate.models.morphosyntax import SyntaxProfile
from strangelang_translate.models.phonology import (
    PhonologyConfig,
    PhonotacticsProfile,
    ProsodyConfig,
    WordGenConfig,
    get_feature_engine,
)
from strangelang_translate.models.state import LanguageMetadata, LanguageState
from strangelang_translate.runtime.oov_eval import ProbabilisticOOVRoute
from strangelang_translate.runtime.word_gen import (
    compute_zipf_weights,
    erode_for_affix,
    generate_syllable,
    partition_vowel_harmony,
    suggest_compound_decomposition,
    synthesise_proto_root,
    synthesise_word_phones,
)
from strangelang_translate.translation.generator import ConlangGenerator
from strangelang_translate.translation.ir import SentenceIR, TokenIR


def test_synthesise_proto_root_is_deterministic_per_seed_and_root() -> None:
    ph = PhonologyConfig(
        vowels=["a", "e", "i", "o", "u"],
        consonants=["p", "t", "k", "m", "n", "s", "l", "r"],
        word_gen=WordGenConfig(seed=1234, root_id="proto_a"),
    )
    a1, acc1, _ = synthesise_proto_root("comet|NOUN", "NOUN", ph)
    a2, acc2, _ = synthesise_proto_root("comet|NOUN", "NOUN", ph)
    b1, _, _ = synthesise_proto_root("comet|NOUN", "NOUN", ph, seed=9999)
    c1, _, _ = synthesise_proto_root("comet|NOUN", "NOUN", ph, root_id="proto_b")
    assert a1 == a2 and acc1 == acc2
    assert a1 != b1 or a1 != c1


def test_zipf_weights_and_vowel_harmony_and_phonotactics() -> None:
    eng = get_feature_engine()
    ws = dict(compute_zipf_weights(["a", "a\u02d0", "t", "k\u02bc"], overrides={"k\u02bc": 1.0}, engine=eng))
    assert ws["a"] > ws["a\u02d0"]
    assert ws["t"] > ws["k\u02bc"]

    front, back, neutral = partition_vowel_harmony(["a", "o", "u", "e", "ø", "y", "i"], "front_back", eng)
    assert set(front) >= {"ø", "y"}
    assert set(back) == {"a", "o", "u"}
    assert "i" in neutral

    ph = PhonologyConfig(
        vowels=["a", "o", "u", "e", "ø", "y", "i"],
        consonants=["p", "t", "k", "m", "n", "ŋ", "s", "l"],
        phonotactics=PhonotacticsProfile(max_onset=1, max_coda=0, disallowed_onsets=["ŋ"]),
        word_gen=WordGenConfig(seed=77, vowel_harmony="front_back", require_onset=True),
    )
    rng = random.Random(77)
    for _ in range(25):
        syl = generate_syllable(ph, rng, is_initial=True, is_final=True, engine=eng)
        assert len(syl) == 2
        assert syl[0] != "ŋ"
        assert eng.matches(syl[1], {"syl": True})

    # Front/back harmony never mixes back {a,o,u} with non-neutral front {ø,y} inside one word
    for idx in range(25):
        w, _ = synthesise_word_phones(ph, random.Random(100 + idx), target_syllables=3, engine=eng)
        vs = [p for p in w if eng.matches(p, {"syl": True})]
        assert not (any(v in {"a", "o", "u"} for v in vs) and any(v in {"ø", "y"} for v in vs))


def test_tone_kinship_and_onomatopoeia_stay_strictly_in_inventory() -> None:
    eng = get_feature_engine()
    ph = PhonologyConfig(
        vowels=["a", "i", "u"],
        consonants=["p", "t", "k", "m", "n", "s", "l"],
        prosody=ProsodyConfig(system="tone", tones=["H", "L"]),
        word_gen=WordGenConfig(seed=55, sound_symbolism=True, kinship_universals=True),
    )
    mother, _ = synthesise_word_phones(ph, random.Random(1), target_syllables=2, concept_id="mother|NOUN", engine=eng)
    father, _ = synthesise_word_phones(ph, random.Random(2), target_syllables=2, concept_id="father|NOUN", engine=eng)
    hiss, _ = synthesise_word_phones(ph, random.Random(3), target_syllables=1, concept_id="hiss|VERB", engine=eng)
    inv_bases = set(ph.vowels) | set(ph.consonants)
    for word in (mother, father, hiss):
        assert len(word) >= 2
        for seg in word:
            base, flags, _ = eng.split_phone(seg)
            assert base in inv_bases
            if eng.matches(seg, {"syl": True}):
                assert flags.get("high_tone") or flags.get("low_tone")
    # Nursery kinship pulls nasals/labials for mother and stops for father
    assert eng.split_phone(mother[0])[0] in {"m", "n"}
    assert eng.matches(father[0], {"stop": True})


def test_compound_synthesis_respects_headedness_and_erode_for_affix() -> None:
    eng = get_feature_engine()
    ph = PhonologyConfig(
        vowels=["a", "e", "i", "o", "u"],
        consonants=["p", "t", "k", "m", "n", "s", "l", "r"],
        prosody=ProsodyConfig(system="pitch_accent", accent_classes=["1", "2"], default_accent="1"),
        word_gen=WordGenConfig(seed=11, morph_type="agglutinative", compound_synthesis="auto"),
    )
    lex = {
        "lex_sun_noun": Lexeme(lexeme_id="lex_sun_noun", ipa=["s", "o", "l"], pos="NOUN", concepts=["sun|NOUN"]),
        "lex_light_noun": Lexeme(lexeme_id="lex_light_noun", ipa=["l", "u", "k"], pos="NOUN", concepts=["light|NOUN"]),
    }
    syn_r = SyntaxProfile(compound_headedness="right", compound_linker="a", compound_linker_condition="between_consonants")
    syn_l = SyntaxProfile(compound_headedness="left")
    comp_r = suggest_compound_decomposition("sunlight|NOUN", "NOUN", lex, syn_r, ph, eng)
    comp_l = suggest_compound_decomposition("sunlight|NOUN", "NOUN", lex, syn_l, ph, eng)
    assert comp_r is not None and comp_l is not None
    assert comp_r["ipa"] == ["s", "o", "l", "a", "l", "u", "k"]
    assert comp_l["ipa"] == ["l", "u", "k", "s", "o", "l"]
    assert comp_r["accent"] == "2"

    eroded = erode_for_affix(["k", "aː", "t", "o"], ph, position="suffix", existing_affixes=set(), rng=random.Random(1), engine=eng)
    assert 1 <= len(eroded) <= 2
    assert "\u02d0" not in "".join(eroded)
    eroded_2 = erode_for_affix(["k", "aː", "t", "o"], ph, position="suffix", existing_affixes={tuple(eroded)}, rng=random.Random(1), engine=eng)
    assert eroded_2 != eroded


def test_synthesise_oov_mode_creates_cognates_and_respects_loan_priority() -> None:
    ph = PhonologyConfig(
        vowels=["a", "e", "i", "o", "u"],
        consonants=["p", "t", "k", "f", "b", "m", "n", "s", "l", "r"],
        word_gen=WordGenConfig(seed=31415, root_id="proto"),
    )
    proto = LanguageState(
        metadata=LanguageMetadata(node_id="proto", name="Proto-Test"),
        phonology=ph,
    )
    west = proto.clone()
    west.metadata.node_id = "west"
    east = proto.clone()
    east.metadata.node_id = "east"

    ir = SentenceIR(
        root_id=1,
        tokens=[TokenIR(token_id=1, concept_id="zephyr|NOUN", pos="NOUN", head_id=-1, dep_rel="ROOT")],
    )
    gen = ConlangGenerator()
    oov_w: list = []
    oov_e: list = []
    out_w = gen.generate(
        ir, west, oov_mode="synthesise", donor_state=proto, declarative_oov_chain=["sound a -> o"]
    )
    out_e = gen.generate(
        ir, east, oov_mode="synthesise", donor_state=proto, declarative_oov_chain=["sound a -> e"]
    )
    assert out_w.oov_records and out_e.oov_records
    # Both sister branches started from the exact same synthesised proto-root!
    assert out_w.oov_records[0].donor_ipa == out_e.oov_records[0].donor_ipa
    assert out_w.oov_records[0].persist_node_id == "proto"
    assert out_w.oov_records[0].pronunciation_source == "synthesised_proto"

    # Historical borrowing route takes priority over synthesise fallback when rolled
    donor_loan = LanguageState(
        metadata=LanguageMetadata(node_id="donor", name="Donor"),
        phonology=ph,
        lexicon={"d_zeph": Lexeme(lexeme_id="d_zeph", ipa=["b", "o", "m", "a"], pos="NOUN", concepts=["zephyr|NOUN"])},
    )
    from strangelang_translate.runtime.domains import DomainResolver

    resolver = DomainResolver(
        pinned_overrides={"zephyr|NOUN": ["nature"]},
        pin_resolved=False,
        allow_network=False,
    )
    route = ProbabilisticOOVRoute(
        borrow_node_id="west",
        borrow_checkpoint=0,
        donor_ref_id="donor",
        donor_source_label="donor",
        seed=1,
        effective_domain_weights={"nature": 1.0},
        protect_function_words=False,
    )
    out_loan = gen.generate(
        ir,
        west,
        oov_mode="synthesise",
        donor_state=proto,
        domain_resolver=resolver,
        probabilistic_routes=[route],
        route_donors={"donor": donor_loan},
    )
    assert out_loan.oov_records[0].was_borrowed is True
    assert out_loan.oov_records[0].donor_ipa == ["b", "o", "m", "a"]


def test_expanded_ipa_segments_and_trial_paucal_disambiguation() -> None:
    from strangelang_translate.orthography.adaptive import resolve_orthography
    from strangelang_translate.translation.disambiguation import AsymmetryDetector

    eng = get_feature_engine()
    new_segs = ["ʡ", "ʜ", "ʢ", "ɺ", "ɫ", "ᶑ", "‼", "k͡p", "g͡b", "ŋ͡m", "ɧ"]
    for sym in new_segs:
        assert sym in eng._table, f"Missing IPA segment {sym!r} in FeatureEngine"

    ph = PhonologyConfig(
        vowels=["a", "e", "i", "o", "u"],
        consonants=["p", "t", "k", "m", "n", "s", "l", *new_segs],
    )
    resolved = resolve_orthography(ph, engine=eng)
    for sym in new_segs:
        assert sym in resolved.phoneme_map and resolved.phoneme_map[sym]
    # Strict collision avoidance: every mapped consonant in the inventory is distinct
    graphemes = [resolved.phoneme_map[c] for c in ph.consonants]
    assert len(graphemes) == len(set(graphemes))

    # Trial and Paucal 2nd-person pronoun asymmetry prompts
    target = LanguageState(
        metadata=LanguageMetadata(node_id="trpau", name="TrialPaucalTest"),
        phonology=PhonologyConfig(vowels=["a", "i", "u"], consonants=["p", "t", "k", "m", "n"]),
        lexicon={
            "p_2sg": Lexeme(lexeme_id="p_2sg", ipa=["t", "a"], pos="PRON", concepts=["you|PRON"], inherent_features={"Person": "2", "Number": "Sing"}),
            "p_2du": Lexeme(lexeme_id="p_2du", ipa=["t", "i"], pos="PRON", concepts=["you|PRON"], inherent_features={"Person": "2", "Number": "Dual"}),
            "p_2tr": Lexeme(lexeme_id="p_2tr", ipa=["t", "u"], pos="PRON", concepts=["you|PRON"], inherent_features={"Person": "2", "Number": "Trial"}),
            "p_2pau": Lexeme(lexeme_id="p_2pau", ipa=["p", "a"], pos="PRON", concepts=["you|PRON"], inherent_features={"Person": "2", "Number": "Paucal"}),
            "p_2pl": Lexeme(lexeme_id="p_2pl", ipa=["k", "a"], pos="PRON", concepts=["you|PRON"], inherent_features={"Person": "2", "Number": "Plur"}),
        },
    )
    ir = SentenceIR(
        raw_text="You spoke.",
        root_id=1,
        tokens=[
            TokenIR(
                token_id=1,
                concept_id="you|PRON",
                source_span="You",
                pos="PRON",
                head_id=2,
                dep_rel="nsubj",
                features={"Person": "2"},
                underspecified_features=["Number"],
            ),
        ],
    )
    prompts = AsymmetryDetector.detect_for_conlang(ir, target)
    assert len(prompts) == 1
    opt_ids = [o.option_id for o in prompts[0].options]
    assert opt_ids == ["Number=Sing", "Number=Dual", "Number=Trial", "Number=Paucal", "Number=Plur"]
    assert any("you three" in o.label for o in prompts[0].options)
    assert any("you few" in o.label for o in prompts[0].options)
