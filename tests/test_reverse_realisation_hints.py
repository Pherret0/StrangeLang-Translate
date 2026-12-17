"""Standalone translator tests for English reverse-realisation hints on coined/compounded lexemes."""

from __future__ import annotations

from pathlib import Path

from strangelang_translator.models.lexicon import Lexeme
from strangelang_translator.models.morphosyntax import AffixRule, MorphParadigm
from strangelang_translator.models.state import LanguageMetadata, LanguageState
from strangelang_translator.runtime.lexicon_cache import PronunciationResolver
from strangelang_translator.translation.pipeline import TranslationService


def _build_hint_state() -> LanguageState:
    return LanguageState(
        metadata=LanguageMetadata(node_id="kesh", name="Kesh"),
        lexicon={
            "lex_see": Lexeme(
                lexeme_id="lex_see",
                ipa=["v", "i", "d", "a"],
                pos="VERB",
                concepts=["see|VERB"],
            ),
            "lex_sleep": Lexeme(
                lexeme_id="lex_sleep",
                ipa=["d", "o", "r", "a"],
                pos="VERB",
                concepts=["sleep|VERB"],
            ),
            "lex_two": Lexeme(
                lexeme_id="lex_two",
                ipa=["d", "u", "a"],
                pos="NUM",
                concepts=["two|NUM"],
            ),
            "lex_dog": Lexeme(
                lexeme_id="lex_dog",
                ipa=["k", "a", "r", "u"],
                pos="NOUN",
                concepts=["dog|NOUN"],
            ),
            "lex_kinhold": Lexeme(
                lexeme_id="lex_kinhold",
                ipa=["k", "i", "n", "o", "l", "d"],
                pos="NOUN",
                concepts=["kinhold|NOUN"],
                en_surface="Kinhold",
            ),
            "lex_tressym": Lexeme(
                lexeme_id="lex_tressym",
                ipa=["t", "r", "e", "s", "i", "m"],
                pos="NOUN",
                concepts=["tressym|NOUN"],
                en_plural="tressym",
            ),
            "lex_mora": Lexeme(
                lexeme_id="lex_mora",
                ipa=["m", "o", "r", "a"],
                pos="NOUN",
                concepts=["mora|NOUN"],
                en_plural="morae",
            ),
            "lex_soulbind": Lexeme(
                lexeme_id="lex_soulbind",
                ipa=["s", "a", "l", "b", "i", "n", "d"],
                pos="VERB",
                concepts=["soulbind|VERB"],
                en_past="soulbound",
                en_participle="soulbound",
            ),
        },
        paradigms={
            "n_def": MorphParadigm(
                paradigm_id="n_def",
                pos="NOUN",
                inflection_class="default",
                affixes=[
                    AffixRule(rule_id="n_nom_sg", position="suffix", slot=1, ipa=[], features={"Case": "Nom", "Number": "Sing"}),
                    AffixRule(rule_id="n_nom_pl", position="suffix", slot=1, ipa=["i"], features={"Case": "Nom", "Number": "Plur"}),
                    AffixRule(rule_id="n_acc_sg", position="suffix", slot=1, ipa=["m"], features={"Case": "Acc", "Number": "Sing"}),
                    AffixRule(rule_id="n_acc_pl", position="suffix", slot=1, ipa=["i", "m"], features={"Case": "Acc", "Number": "Plur"}),
                ],
            ),
            "v_def": MorphParadigm(
                paradigm_id="v_def",
                pos="VERB",
                inflection_class="default",
                affixes=[
                    AffixRule(rule_id="v_pres", position="suffix", slot=1, ipa=["t"], features={"Tense": "Pres"}),
                    AffixRule(rule_id="v_past", position="suffix", slot=1, ipa=["l"], features={"Tense": "Past"}),
                ],
            ),
        },
    )


def test_reverse_realisation_hints_roundtrip_capitalisation_invariable_plural_and_irregular_verb(
    tmp_path: Path,
):
    svc = TranslationService(
        languages={"kesh": _build_hint_state()},
        pronunciation_resolver=PronunciationResolver(
            cache_dir=tmp_path / "cache",
            allow_network=False,
        ),
    )

    # 1. Common NOUN with en_surface="Kinhold": takes determiner & stays capitalised mid-sentence
    fwd_kin = svc.translate("The dog saw the Kinhold.", "english", "kesh", disambiguation_mode="auto")
    assert "kinoldm" in fwd_kin.text.lower()
    rev_kin = svc.translate(fwd_kin.text, "kesh", "english", disambiguation_mode="auto")
    assert "Kinhold" in rev_kin.text
    assert rev_kin.text.startswith("The dog saw the Kinhold")

    # 2. Invariable plural en_plural="tressym": plural cue on English -> plural conlang -> "tressym" back
    fwd_tr = svc.translate("Two tressym saw the dog.", "english", "kesh", disambiguation_mode="auto")
    assert "tresimi" in fwd_tr.text.lower()
    rev_tr = svc.translate(fwd_tr.text, "kesh", "english", disambiguation_mode="auto")
    assert "tressym" in rev_tr.text.lower()
    assert "tressyms" not in rev_tr.text.lower()

    # 3. Irregular Latinate plural en_plural="morae"
    fwd_mo = svc.translate("The dog saw the morae.", "english", "kesh", disambiguation_mode="auto")
    assert "moraim" in fwd_mo.text.lower()
    rev_mo = svc.translate(fwd_mo.text, "kesh", "english", disambiguation_mode="auto")
    assert "morae" in rev_mo.text.lower()
    assert "moras" not in rev_mo.text.lower()

    # 4. Coined irregular verb en_past / en_participle
    fwd_vb = svc.translate("The dog soulbound the Kinhold.", "english", "kesh", disambiguation_mode="auto")
    assert "salbindl" in fwd_vb.text.lower()
    rev_vb = svc.translate(fwd_vb.text, "kesh", "english", disambiguation_mode="auto")
    assert "soulbound" in rev_vb.text.lower()
    assert "Kinhold" in rev_vb.text
