"""Unit tests for full-IPA Zipf baseline weighting and multiplier/override modes."""

from __future__ import annotations

import random

from strangelang_translate.models.phonology import PhonologyConfig, WordGenConfig, get_feature_engine
from strangelang_translate.runtime.word_gen import (
    compute_base_zipf_weight,
    compute_zipf_weights,
    generate_syllable,
)


def test_zipf_base_weights_cover_full_ipa_inventory() -> None:
    eng = get_feature_engine()

    # IPA script ɡ (U+0261) matches voiced stops b, d (fixes ASCII 'g'-only lookup)
    assert compute_base_zipf_weight("ɡ", eng) == compute_base_zipf_weight("b", eng) == 2.4
    assert compute_base_zipf_weight("d", eng) == 2.4
    assert compute_base_zipf_weight("g", eng) == 2.4

    # Core vowels and consonants are highest
    assert compute_base_zipf_weight("a", eng) == 4.2
    assert compute_base_zipf_weight("t", eng) == 3.8

    # Overlong < long < short vowel
    w_short = compute_base_zipf_weight("a", eng)
    w_long = compute_base_zipf_weight("aː", eng)
    w_overlong = compute_base_zipf_weight("aːː", eng)
    assert w_overlong < w_long < w_short

    # Rank-scaled rare/ExtIPA/coarticulated segments are strictly rarer than core stops
    assert compute_base_zipf_weight("𝼃", eng) < 1.0
    assert compute_base_zipf_weight("ʬ", eng) < 1.0
    assert compute_base_zipf_weight("ʩ", eng) < 0.6
    assert compute_base_zipf_weight("k͡p", eng) < 1.5
    assert compute_base_zipf_weight("ǃ", eng) < 0.6
    assert compute_base_zipf_weight("ɿ", eng) < 1.0
    assert compute_base_zipf_weight("aɪ̯", eng) == 0.9


def test_zipf_multiplier_vs_override_modes() -> None:
    eng = get_feature_engine()
    phones = ["a", "e", "p", "q", "ǃ"]

    base = dict(compute_zipf_weights(phones, {}, eng, mode="multiplier"))
    ones = dict(compute_zipf_weights(phones, {p: 1.0 for p in phones}, eng, mode="multiplier"))
    assert base == ones

    doubled = dict(compute_zipf_weights(phones, {"q": 2.0}, eng, mode="multiplier"))
    assert abs(doubled["q"] - (base["q"] * 2.0)) < 1e-6
    assert doubled["a"] == base["a"]

    # Override mode: unset keeps Zipf base; set replaces flat; all 1.0 gives uniform
    partial_ov = dict(compute_zipf_weights(phones, {"q": 5.0}, eng, mode="override"))
    assert partial_ov["q"] == 5.0
    assert partial_ov["a"] == base["a"]

    uniform = dict(compute_zipf_weights(phones, {p: 1.0 for p in phones}, eng, mode="override"))
    assert set(uniform.values()) == {1.0}


def test_diphthong_weight_honours_multiplier_and_override() -> None:
    # In multiplier mode with aɪ̯ multiplied high, aɪ̯ dominates vowel selection
    ph_mult = PhonologyConfig(
        vowels=["a", "i"],
        diphthongs=["aɪ̯"],
        consonants=["p"],
        word_gen=WordGenConfig(
            phoneme_weights={"aɪ̯": 100.0},
            phoneme_weight_mode="multiplier",
        ),
    )
    rng = random.Random(7)
    nucs_mult = [generate_syllable(ph_mult, rng, is_initial=True, is_final=True) for _ in range(40)]
    diph_count_mult = sum(1 for s in nucs_mult if "aɪ̯" in s)
    assert diph_count_mult >= 30

    # In override mode with aɪ̯ set flat to 0.01 and a/i set to 50.0, aɪ̯ essentially disappears
    ph_ov = PhonologyConfig(
        vowels=["a", "i"],
        diphthongs=["aɪ̯"],
        consonants=["p"],
        word_gen=WordGenConfig(
            phoneme_weights={"a": 50.0, "i": 50.0, "aɪ̯": 0.01},
            phoneme_weight_mode="override",
        ),
    )
    rng2 = random.Random(7)
    nucs_ov = [generate_syllable(ph_ov, rng2, is_initial=True, is_final=True) for _ in range(40)]
    diph_count_ov = sum(1 for s in nucs_ov if "aɪ̯" in s)
    assert diph_count_ov == 0
