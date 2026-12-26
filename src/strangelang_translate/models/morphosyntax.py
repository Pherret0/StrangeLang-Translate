"""Morphological paradigm and clause/phrase syntax profile models."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, Field, field_validator

from strangelang_translate.models.lexicon import Lexeme, UniversalPOS, parse_feature_key, serialise_feature_key
from strangelang_translate.models.segment import parse_segment

if TYPE_CHECKING:
    from strangelang_translate.models.phonology import FeatureEngine, ProsodyConfig


def normalise_accent_effect(val: str | None) -> str | None:
    """Normalise affix accent effect aliases (e.g. ``force_2`` -> ``2``)."""
    if val is None:
        return None
    raw = str(val).strip()
    if not raw or raw.lower() in {"none", "off"}:
        return None
    low = raw.lower()
    if low == "inherit":
        return "inherit"
    if low in {"deaccent", "unaccented", "strip_downstep"}:
        return "deaccent"
    if low in {"pre_accent", "preaccent"}:
        return "pre_accent"
    if low.startswith("force_"):
        return raw[len("force_") :].strip()
    return raw


class AffixRule(BaseModel):
    """A single bound affix slot rule within a morphological paradigm."""

    rule_id: str
    position: Literal["prefix", "suffix", "infix"] = "suffix"
    slot: int = 1
    infix_anchor: Literal[
        "after_onset", "before_coda", "after_first_vowel", "before_stressed_vowel"
    ] | None = None
    ipa: list[str] = Field(default_factory=list)
    features: dict[str, str] = Field(default_factory=dict)
    conditioning_env: str | None = None
    source_lexeme_id: str | None = None
    gloss_label: str | None = None
    accent_effect: str | None = None

    @field_validator("ipa", mode="before")
    @classmethod
    def _normalise_affix_ipa(cls, value: Any) -> Any:
        if isinstance(value, list):
            return [
                parse_segment(p).canonical_str(include_prosody=True)
                if isinstance(p, str) and p
                else p
                for p in value
            ]
        return value

    def matches(self, target_features: dict[str, str]) -> bool:
        """Return True if all features required by this affix are present in target_features."""
        for k, v in self.features.items():
            if target_features.get(k) != v:
                return False
        return True

    def format_gloss(self) -> str:
        if self.gloss_label:
            return self.gloss_label
        if not self.features:
            return "STEM"
        return ".".join(self.features[k].upper() for k in sorted(self.features.keys()))


def resolve_irregular_form(
    lexeme: Lexeme, target_features: dict[str, str]
) -> tuple[list[str], list[str], set[str]] | None:
    """Resolve an exact or best-subset matching irregular form on a lexeme."""
    if not lexeme.irregular_forms:
        return None
    merged_features = {**lexeme.inherent_features, **target_features}
    canonical = serialise_feature_key(merged_features)
    if canonical in lexeme.irregular_forms:
        gloss = [v.upper() for _, v in sorted(merged_features.items())]
        return list(lexeme.irregular_forms[canonical]), gloss, set(merged_features.keys())

    best_irreg_key: str | None = None
    best_irreg_score = -1
    best_feats: dict[str, str] = {}
    for k in lexeme.irregular_forms:
        k_feats = parse_feature_key(k)
        if k_feats and all(merged_features.get(fk) == fv for fk, fv in k_feats.items()):
            # Prefer matches covering explicit target_features (e.g. Case=Gen) over inherent-only
            target_overlap = sum(1 for fk in k_feats if fk in target_features)
            score = target_overlap * 10 + len(k_feats)
            if score > best_irreg_score:
                best_irreg_score = score
                best_irreg_key = k
                best_feats = k_feats

    if best_irreg_key is None:
        return None
    gloss = [v.upper() for _, v in sorted(best_feats.items())]
    return list(lexeme.irregular_forms[best_irreg_key]), gloss, set(best_feats.keys())


def apply_infix_to_stem(
    stem: list[str],
    infix_ipa: list[str],
    anchor: str | None = None,
    engine: FeatureEngine | None = None,
    stress_rule: str = "initial",
) -> tuple[list[str], list[int]]:
    """Insert an infix into *stem* at a phonological landmark, returning ``(phones, boundaries)``."""
    if not infix_ipa:
        return list(stem), []
    if not stem:
        return list(infix_ipa), []
    if engine is None:
        from strangelang_translate.models.phonology import get_feature_engine

        engine = get_feature_engine()

    vowel_idxs = [i for i, p in enumerate(stem) if engine.matches(p, {"syl": True})]
    eff_anchor = anchor or "after_onset"

    if not vowel_idxs:
        insert_pos = 1 if len(stem) >= 1 and eff_anchor in {"after_onset", "after_first_vowel"} else len(stem)
    elif eff_anchor == "before_coda":
        insert_pos = vowel_idxs[-1] + 1
    elif eff_anchor == "after_first_vowel":
        insert_pos = vowel_idxs[0] + 1
    elif eff_anchor == "before_stressed_vowel":
        from strangelang_translate.runtime.sound_eval import compute_stressed_vowel_indices

        stressed = sorted(compute_stressed_vowel_indices(stem, stress_rule, engine))
        insert_pos = stressed[0] if stressed else vowel_idxs[0]
    else:  # "after_onset" (default: right after initial C*, right before first vowel)
        insert_pos = vowel_idxs[0]

    new_stem = stem[:insert_pos] + list(infix_ipa) + stem[insert_pos:]
    raw_bnds = [insert_pos, insert_pos + len(infix_ipa)]
    clean_bnds = sorted({b for b in raw_bnds if 0 < b < len(new_stem)})
    return new_stem, clean_bnds


def _effective_case_features(
    target_features: dict[str, str], affixes: list[AffixRule]
) -> dict[str, str]:
    effective = dict(target_features)
    if "Case" in effective:
        available_cases = {r.features.get("Case") for r in affixes if "Case" in r.features}
        if available_cases and effective["Case"] not in available_cases:
            if "Nom" in available_cases:
                effective["Case"] = "Nom"
            elif "Abs" in available_cases:
                effective["Case"] = "Abs"
    return effective


def _match_materialised_form_key(
    lexeme: Lexeme,
    target_features: dict[str, str],
    paradigm: MorphParadigm,
) -> tuple[str, dict[str, str]] | None:
    """Locate the best-matching key in ``lexeme.forms`` for *target_features*."""
    if not lexeme.forms:
        return None
    merged = {**lexeme.inherent_features, **target_features}
    effective = _effective_case_features(merged, paradigm.affixes)

    form_dims: set[str] = set()
    for r in paradigm.affixes:
        form_dims.update(r.features.keys())
    for k_str in lexeme.forms:
        form_dims.update(parse_feature_key(k_str).keys())

    scoped = {k: v for k, v in effective.items() if k in form_dims}
    exact_key = serialise_feature_key(scoped)

    if exact_key in lexeme.forms:
        return exact_key, scoped

    matched_key: str | None = None
    matched_feats: dict[str, str] = {}
    best_score = -1
    for fkey in lexeme.forms:
        f_feats = parse_feature_key(fkey)
        if all(effective.get(fk) == fv for fk, fv in f_feats.items()):
            overlap = sum(1 for fk in f_feats if fk in effective)
            score = overlap * 10 + len(f_feats)
            if score > best_score:
                best_score = score
                matched_key = fkey
                matched_feats = f_feats

    if matched_key is None:
        return None
    return matched_key, matched_feats


def resolve_materialised_form(
    lexeme: Lexeme,
    target_features: dict[str, str],
    paradigm: MorphParadigm,
) -> tuple[list[str], int, list[str], set[str]] | None:
    """Resolve an evolved cell from ``lexeme.forms``, returning ``(ipa, prefix_len, gloss, covered)``."""
    hit = _match_materialised_form_key(lexeme, target_features, paradigm)
    if hit is None:
        return None
    matched_key, matched_feats = hit
    merged = {**lexeme.inherent_features, **target_features}
    effective = _effective_case_features(merged, paradigm.affixes)
    _, _, gloss = paradigm._select_affixes(matched_feats or effective, only_uncovered=False)
    p_len = lexeme.form_prefix_lens.get(matched_key, 0)
    return list(lexeme.forms[matched_key]), p_len, gloss, set(matched_feats.keys())


def resolve_cell_accent(
    lexeme: Lexeme,
    target_features: dict[str, str],
    paradigm: MorphParadigm | None,
    prosody: ProsodyConfig | None,
) -> str | None:
    """Resolve the active word-melody pitch accent for a lexeme cell."""
    if prosody is None or prosody.system != "pitch_accent":
        return None
    if not prosody.affix_accent_interaction:
        return lexeme.prosody_accent

    merged = {**lexeme.inherent_features, **target_features}
    # 1. Exact/best materialised cell accent override if present
    if lexeme.form_accents:
        if paradigm is not None and lexeme.forms:
            hit = _match_materialised_form_key(lexeme, target_features, paradigm)
            if hit is not None and hit[0] in lexeme.form_accents:
                return lexeme.form_accents[hit[0]]
        exact_k = serialise_feature_key(merged)
        if exact_k in lexeme.form_accents:
            return lexeme.form_accents[exact_k]

    # 2. Outermost selected affix with an explicit accent class wins
    if paradigm is not None:
        effective = _effective_case_features(merged, paradigm.affixes)
        pref_rules, infix_rules, suf_rules = paradigm._select_affix_rules(
            effective, only_uncovered=False
        )
        # Check outer suffixes first, then outer prefixes, then infixes
        for r in reversed(suf_rules):
            eff = normalise_accent_effect(r.accent_effect)
            if eff and eff not in {"inherit", "deaccent", "pre_accent"}:
                return eff
        for r in pref_rules:
            eff = normalise_accent_effect(r.accent_effect)
            if eff and eff not in {"inherit", "deaccent", "pre_accent"}:
                return eff
        for r in reversed(infix_rules):
            eff = normalise_accent_effect(r.accent_effect)
            if eff and eff not in {"inherit", "deaccent", "pre_accent"}:
                return eff

    return lexeme.prosody_accent


class MorphParadigm(BaseModel):
    """Inflectional paradigm for a (POS, inflection_class) pair."""

    paradigm_id: str
    pos: UniversalPOS
    inflection_class: str = "default"
    stem_strip_ipa: list[str] = Field(default_factory=list)
    affixes: list[AffixRule] = Field(default_factory=list)
    obligatory_dimensions: list[str] = Field(default_factory=list)
    productive: bool = True
    productive_locked: bool = False
    is_emergent: bool = False
    class_description: str = ""
    stem_conditioning: list[str] = Field(default_factory=list)
    stem_alternations: dict[str, str] = Field(default_factory=dict)
    signature_key: str = ""

    def extract_stem(self, lexeme: Lexeme) -> list[str]:
        """Strip citation ending (if present) from a lexeme stem before affixation."""
        if not self.stem_strip_ipa:
            return list(lexeme.ipa)
        n = len(self.stem_strip_ipa)
        if len(lexeme.ipa) > n and lexeme.ipa[-n:] == self.stem_strip_ipa:
            return list(lexeme.ipa[:-n])
        return list(lexeme.ipa)

    def compact_slots(self) -> dict[tuple[str, int], int]:
        """Normalise sparse or negative slot numbers to contiguous ``1..k`` per position."""
        mapping: dict[tuple[str, int], int] = {}
        for pos_kind in ("prefix", "suffix", "infix"):
            unique_slots = sorted({r.slot for r in self.affixes if r.position == pos_kind})
            for new_idx, old_slot in enumerate(unique_slots, start=1):
                mapping[(pos_kind, old_slot)] = new_idx
        for rule in self.affixes:
            rule.slot = mapping.get((rule.position, rule.slot), 1)
        return mapping

    def inflect_parts(
        self, lexeme: Lexeme, target_features: dict[str, str]
    ) -> tuple[list[str], list[str], list[str], list[str]]:
        """Inflect a lexeme, returning (prefixes, stem_or_base, suffixes, gloss_parts)."""
        merged_features = {**lexeme.inherent_features, **target_features}

        resolved = resolve_irregular_form(lexeme, target_features)
        if resolved is not None:
            base_ipa, gloss, covered = resolved
            if covered == set(merged_features.keys()):
                return [], base_ipa, [], [v.upper() for _, v in sorted(target_features.items())]
            extra_feats = {k: v for k, v in merged_features.items() if k not in covered}
            pref_rules_x, infix_rules_x, suf_rules_x = self._select_affix_rules(
                extra_feats, only_uncovered=True
            )
            stem_out = list(base_ipa)
            for irule in infix_rules_x:
                stem_out, _ = apply_infix_to_stem(stem_out, irule.ipa, irule.infix_anchor)
            prefixes = [p for r in pref_rules_x for p in r.ipa]
            suffixes = [p for r in suf_rules_x for p in r.ipa]
            extra_gloss = [r.format_gloss() for r in (pref_rules_x + infix_rules_x + suf_rules_x)]
            return prefixes, stem_out, suffixes, gloss + extra_gloss

        if lexeme.forms:
            mat = resolve_materialised_form(lexeme, target_features, self)
            if mat is not None:
                form_ipa, p_len, mat_gloss, covered_keys = mat
                extra_feats = {k: v for k, v in merged_features.items() if k not in covered_keys}
                # Attach uncovered higher-slot affixes only if paradigm defines an explicit rule for them
                pref_rules_x, infix_rules_x, suf_rules_x = self._select_affix_rules(
                    extra_feats, only_uncovered=True
                )
                prefs = form_ipa[:p_len] if 0 < p_len <= len(form_ipa) else []
                body = form_ipa[p_len:] if 0 < p_len <= len(form_ipa) else list(form_ipa)
                for irule in infix_rules_x:
                    body, _ = apply_infix_to_stem(body, irule.ipa, irule.infix_anchor)
                prefixes_x = [p for r in pref_rules_x for p in r.ipa]
                suffixes_x = [p for r in suf_rules_x for p in r.ipa]
                extra_gloss = [r.format_gloss() for r in (pref_rules_x + infix_rules_x + suf_rules_x)]
                if prefixes_x or infix_rules_x or suffixes_x:
                    # Outermost new prefixes precede existing prefixes; outer suffixes follow body
                    return prefixes_x + prefs, body, suffixes_x, mat_gloss + extra_gloss
                return prefs, body, [], mat_gloss

        stem = self.extract_stem(lexeme)
        pref_rules, infix_rules, suf_rules = self._select_affix_rules(
            merged_features, only_uncovered=False
        )
        for irule in infix_rules:
            stem, _ = apply_infix_to_stem(stem, irule.ipa, irule.infix_anchor)
        prefixes = [p for r in pref_rules for p in r.ipa]
        suffixes = [p for r in suf_rules for p in r.ipa]
        gloss = [r.format_gloss() for r in (pref_rules + infix_rules + suf_rules)]
        return prefixes, stem, suffixes, gloss

    def inflect(self, lexeme: Lexeme, target_features: dict[str, str]) -> tuple[list[str], list[str]]:
        """Inflect a lexeme according to target_features, returning (ipa_phones, gloss_parts)."""
        prefixes, stem, suffixes, gloss = self.inflect_parts(lexeme, target_features)
        return prefixes + stem + suffixes, gloss

    def _select_affix_rules(
        self, target_features: dict[str, str], only_uncovered: bool = False
    ) -> tuple[list[AffixRule], list[AffixRule], list[AffixRule]]:
        effective_features = _effective_case_features(target_features, self.affixes)

        slot_candidates: dict[tuple[str, int], list[AffixRule]] = {}
        for rule in self.affixes:
            if not rule.features:
                continue
            if only_uncovered and not any(k in effective_features for k in rule.features):
                continue
            if rule.matches(effective_features):
                slot_candidates.setdefault((rule.position, rule.slot), []).append(rule)

        selected: list[AffixRule] = []
        for (_, _), rules in sorted(slot_candidates.items(), key=lambda item: item[0]):
            # Prefer highest specificity (most matched features), then source-backed rules
            rules.sort(key=lambda r: (len(r.features), 1 if r.ipa else 0), reverse=True)
            selected.append(rules[0])

        # Prefixes order outwardly from stem: highest slot outermost, slot 1 closest to stem (3-2-1-STEM)
        prefixes = sorted((r for r in selected if r.position == "prefix"), key=lambda r: r.slot, reverse=True)
        infixes = sorted((r for r in selected if r.position == "infix"), key=lambda r: r.slot)
        suffixes = sorted((r for r in selected if r.position == "suffix"), key=lambda r: r.slot)
        return prefixes, infixes, suffixes

    def _select_affixes(
        self, target_features: dict[str, str], only_uncovered: bool = False
    ) -> tuple[list[str], list[str], list[str]]:
        pref_rules, infix_rules, suf_rules = self._select_affix_rules(
            target_features, only_uncovered=only_uncovered
        )
        prefixes = [p for r in pref_rules for p in r.ipa]
        suffixes = [p for r in suf_rules for p in r.ipa]
        gloss = [r.format_gloss() for r in (pref_rules + infix_rules + suf_rules)]
        return prefixes, suffixes, gloss

    def required_dimensions(self) -> dict[str, set[str]]:
        """Return feature dimensions and observed values required by this paradigm."""
        dims: dict[str, set[str]] = {}
        for rule in self.affixes:
            for k, v in rule.features.items():
                dims.setdefault(k, set()).add(v)
        for dim in self.obligatory_dimensions:
            dims.setdefault(dim, set())
        return {k: v for k, v in dims.items() if len(v) > 1 or k in self.obligatory_dimensions}

    def enumerate_cell_bundles(self, lexeme: Lexeme) -> list[dict[str, str]]:
        """Return all deduplicated reachable feature bundles across paradigm slots."""
        slots: dict[tuple[str, int], list[AffixRule]] = {}
        for rule in self.affixes:
            slots.setdefault((rule.position, rule.slot), []).append(rule)

        bundles: list[dict[str, str]] = [dict(lexeme.inherent_features)]
        for (_, _), rules in sorted(slots.items(), key=lambda x: x[0]):
            new_bundles: list[dict[str, str]] = []
            for b in bundles[:48]:
                new_bundles.append(b)
                for r in rules:
                    conflict = any(k in b and b[k] != v for k, v in r.features.items())
                    if not conflict:
                        merged = {**b, **r.features}
                        new_bundles.append(merged)
            if new_bundles:
                dedup: dict[str, dict[str, str]] = {}
                for nb in new_bundles:
                    dedup[serialise_feature_key(nb)] = nb
                bundles = list(dedup.values())

        if self.obligatory_dimensions:
            complete = [
                b for b in bundles if all(dim in b for dim in self.obligatory_dimensions)
            ]
            if complete:
                bundles = complete
        return bundles or [dict(lexeme.inherent_features)]

    def enumerate_forms(self, lexeme: Lexeme) -> list[tuple[dict[str, str], list[str]]]:
        """Enumerate all reachable inflected forms for reverse indexing and syncretism checks."""
        results: list[tuple[dict[str, str], list[str]]] = []
        seen_keys: set[str] = set()

        # 1. Explicit irregular overrides
        for k_str, form_ipa in lexeme.irregular_forms.items():
            feats = parse_feature_key(k_str)
            seen_keys.add(serialise_feature_key(feats))
            results.append((feats, list(form_ipa)))

        # 2. Evolved materialised cells stored directly on the lexeme
        for k_str, form_ipa in lexeme.forms.items():
            feats = parse_feature_key(k_str)
            canon = serialise_feature_key(feats)
            if canon not in seen_keys:
                seen_keys.add(canon)
                results.append((feats, list(form_ipa)))

        # 3. Remaining paradigm-generated bundles
        bundles = self.enumerate_cell_bundles(lexeme)
        for b in bundles:
            s_key = serialise_feature_key(b)
            if s_key in seen_keys:
                continue
            ipa, _ = self.inflect(lexeme, b)
            seen_keys.add(s_key)
            results.append((b, ipa))
        if not results:
            results.append((dict(lexeme.inherent_features), list(lexeme.ipa)))
        return results


class SyntaxProfile(BaseModel):
    """Clause and phrase-level morphosyntactic configuration."""

    alignment: Literal["nom_acc", "erg_abs"] = "nom_acc"
    clause_order: Literal["SVO", "SOV", "VSO", "VOS", "OVS", "OSV"] = "SVO"
    pro_drop: bool = False
    adposition_order: Literal["preposition", "postposition"] = "preposition"
    adj_noun_order: Literal["adj_noun", "noun_adj"] = "adj_noun"
    genitive_order: Literal["possessor_possessed", "possessed_possessor"] = "possessed_possessor"
    det_noun_order: Literal["det_noun", "noun_det"] = "det_noun"
    aux_verb_order: Literal["aux_verb", "verb_aux"] = "aux_verb"
    negation_strategy: Literal["pre_verbal_particle", "post_verbal_particle", "bound_affix"] = (
        "pre_verbal_particle"
    )
    possessive_cooccurs_with_article: bool = False
    title_takes_article: bool = False
    unregistered_proper_noun_case: Literal["indeclinable", "assimilated", "all"] = "indeclinable"
    proper_noun_takes_article: Literal["none", "non_vocative"] = "none"
    indefinite_article_in_plural: bool = False
    ordinal_format: str | None = None
    compound_headedness: Literal["right", "left"] = "right"
    compound_linker: str = ""
    compound_linker_condition: Literal["auto", "between_consonants", "before_consonant", "always"] = "auto"
    compound_default_class: str = ""
    compound_exocentric_features: dict[str, str] = Field(default_factory=dict)
    obligatory_categories: list[str] = Field(default_factory=list)
    analytic_markers: dict[str, str] = Field(default_factory=dict)
