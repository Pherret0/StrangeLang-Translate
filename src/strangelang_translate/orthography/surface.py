"""Read-only surface lexeme renderer supporting preserved historical spellings."""

from __future__ import annotations

import lemminflect

from strangelang_translate.models.lexicon import Lexeme, parse_feature_key, serialise_feature_key
from strangelang_translate.models.morphosyntax import resolve_irregular_form
from strangelang_translate.models.state import LanguageState


def _english_inflect_spelling(lemma: str, pos: str, feats: dict[str, str]) -> str | None:
    if pos == "NOUN" and feats.get("Number") == "Plur":
        infl = lemminflect.getInflection(lemma, tag="NNS", inflect_oov=True)
        return infl[0] if infl else None
    if pos in {"VERB", "AUX"}:
        if feats.get("VerbForm") == "Part":
            infl = lemminflect.getInflection(lemma, tag="VBN", inflect_oov=True)
            return infl[0] if infl else None
        if feats.get("Tense") == "Past":
            infl = lemminflect.getInflection(lemma, tag="VBD", inflect_oov=True)
            return infl[0] if infl else None
        if feats.get("Tense") == "Pres" and feats.get("Person") == "3" and feats.get("Number", "Sing") == "Sing":
            infl = lemminflect.getInflection(lemma, tag="VBZ", inflect_oov=True)
            return infl[0] if infl else None
    if pos == "ADJ":
        if feats.get("Degree") == "Cmp":
            infl = lemminflect.getInflection(lemma, tag="JJR", inflect_oov=True)
            return infl[0] if infl else None
        if feats.get("Degree") == "Sup":
            infl = lemminflect.getInflection(lemma, tag="JJS", inflect_oov=True)
            return infl[0] if infl else None
    return None


def render_lexeme_surface(
    state: LanguageState,
    lex: Lexeme,
    features: dict[str, str],
    inflected_ipa: list[str],
    accent: str | None = None,
) -> str:
    """Render a lexeme using preserved historical spelling when in latin_script mode."""
    eff_accent = accent if accent is not None else lex.prosody_accent
    if state.phonology.orthography_mode == "latin_script" and lex.historical_spelling:
        merged = {**lex.inherent_features, **features}
        canon = serialise_feature_key(merged)
        if canon in lex.historical_irregular_spellings:
            return lex.historical_irregular_spellings[canon]

        best_sp: str | None = None
        best_score = -1
        best_covered: set[str] = set()
        for k, sp_val in lex.historical_irregular_spellings.items():
            kf = parse_feature_key(k)
            if kf and all(merged.get(fk) == fv for fk, fv in kf.items()):
                overlap = sum(1 for fk in kf if fk in features)
                score = overlap * 10 + len(kf)
                if score > best_score:
                    best_score = score
                    best_sp = sp_val
                    best_covered = set(kf.keys())
        if best_sp is not None and (
            best_covered == set(merged.keys())
            or inflected_ipa
            == lex.irregular_forms.get(serialise_feature_key({k: merged[k] for k in best_covered}), [])
        ):
            return best_sp

        irreg_res = resolve_irregular_form(lex, features)
        if irreg_res is not None and irreg_res[0] == inflected_ipa and best_sp is not None:
            return best_sp

        if inflected_ipa == lex.ipa:
            return lex.historical_spelling

        paradigm = state.get_paradigm(lex.pos, lex.inflection_class)
        if paradigm is not None:
            prefixes, suffixes, _ = paradigm._select_affixes(merged, only_uncovered=False)
            if (
                (state.metadata.source_language or "").lower() == "english"
                and lex.historical_base_ipa == lex.ipa
                and not prefixes
                and len(lex.historical_spelling.split()) == 1
            ):
                en_sp = _english_inflect_spelling(lex.historical_spelling, lex.pos, merged)
                if en_sp:
                    return en_sp

            stem_sp = lex.historical_spelling
            if paradigm.stem_strip_ipa and len(lex.ipa) > len(paradigm.stem_strip_ipa):
                end_ipa = paradigm.stem_strip_ipa
                if lex.ipa[-len(end_ipa) :] == end_ipa:
                    end_orth = state.phonology.ipa_to_orthography(end_ipa)
                    if end_orth and stem_sp.lower().endswith(end_orth.lower()) and len(stem_sp) > len(end_orth):
                        stem_sp = stem_sp[: -len(end_orth)]
            pref_sp = state.phonology.ipa_to_orthography(prefixes) if prefixes else ""
            suf_sp = state.phonology.ipa_to_orthography(suffixes) if suffixes else ""
            return f"{pref_sp}{stem_sp}{suf_sp}"
        return lex.historical_spelling

    return state.phonology.ipa_to_orthography(inflected_ipa, accent=eff_accent)
