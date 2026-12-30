"""Minimal read-only runtime helpers for OOV cell evolution and loan adaptation."""

from __future__ import annotations

import hashlib
from collections import Counter
from typing import Literal

from pydantic import BaseModel, Field

from strangelang_translate.models.lexicon import (
    Lexeme,
    LexicalRegister,
    UniversalPOS,
    serialise_feature_key,
)
from strangelang_translate.models.morphosyntax import (
    AffixRule,
    MorphParadigm,
    affix_conditioning_matches,
    apply_disfix_to_stem,
    apply_infix_to_stem,
    apply_morph_metathesis_to_stem,
    apply_reduplication_to_stem,
    apply_suprafix_to_stem,
    apply_templatic_pattern,
    normalise_accent_effect,
    resolve_irregular_form,
)

# Paradigms exceeding this estimated cell count stay rule-based (sparse overrides only)
EAGER_MATERIALISE_CELL_LIMIT = 64
from strangelang_translate.models.stem_mutations import apply_stem_mutation
from strangelang_translate.models.phonology import (
    TONE_TO_FEATURE,
    FeatureEngine,
    ProsodyConfig,
    WordNormalisationConfig,
    get_feature_engine,
)
from strangelang_translate.models.state import LanguageState
from strangelang_translate.runtime.sound_eval import (
    SoundRuleAST,
    apply_sound_rule_to_phones,
    apply_sound_rule_to_phones_with_boundaries,
    apply_tone_sandhi,
    parse_sound_rules,
)

_CITATION_KEY_PRIORITY: tuple[str, ...] = (
    "",
    "Case=Nom|Number=Sing",
    "Case=Abs|Number=Sing",
    "Number=Sing|Person=1|Tense=Pres",
    "Number=Sing",
    "Case=Nom",
    "Case=Abs",
    "Tense=Pres",
)


def deterministic_unit_float(seed: int, donor_label: str, concept_id: str) -> float:
    """Deterministic [0, 1) hash sampler for runtime OOV domain-routing parity."""
    digest = hashlib.sha256(f"{seed}:{donor_label}:{concept_id}".encode("utf-8")).hexdigest()[:8]
    return int(digest, 16) / 0xFFFFFFFF


class ProbabilisticOOVRoute(BaseModel):
    """Baked borrowing event parameters enabling deterministic probabilistic OOV routing at runtime."""

    borrow_node_id: str
    borrow_checkpoint: int
    donor_ref_id: str
    donor_source_label: str
    seed: int
    effective_domain_weights: dict[str, float] = Field(default_factory=dict)
    adaptation_mode: Literal["strict", "learned", "none"] = "strict"
    adaptation_rules: list[str] = Field(default_factory=list)
    post_borrow_oov_chain: list[str] = Field(default_factory=list)
    protect_function_words: bool = True
    loan_register: LexicalRegister = "neutral"
    loan_accent: str | None = None


def apply_word_normalisation_prosody(
    phones: list[str],
    state: LanguageState,
    config: WordNormalisationConfig,
    *,
    boundaries: list[int] | None = None,
    accent_override: str | None = None,
    engine: FeatureEngine | None = None,
) -> tuple[list[str], str | None]:
    """Apply standing prosodic normalisation (default tone, downstep, stress, pitch accent)."""
    eng = engine or get_feature_engine()
    out = list(phones)

    if config.default_tone and config.default_tone in TONE_TO_FEATURE:
        t_feat = TONE_TO_FEATURE[config.default_tone]
        out = [
            eng.apply_features(p, {t_feat: True})
            if eng.matches(p, {"syl": True}) and eng.extract_tone(p) is None
            else p
            for p in out
        ]

    if config.downstep_position is not None and config.downstep_position != "inherit":
        cleaned = [
            eng.apply_features(p, {"downstep": False})
            if eng.split_phone(p)[1].get("downstep")
            else p
            for p in out
        ]
        pos_mode = config.downstep_position
        if pos_mode != "none":
            v_idxs = [i for i, p in enumerate(cleaned) if eng.matches(p, {"syl": True})]
            target_v: int | None = None
            if v_idxs:
                if pos_mode == "initial":
                    target_v = v_idxs[0]
                elif pos_mode == "ultimate":
                    target_v = v_idxs[-1]
                elif pos_mode == "penultimate":
                    target_v = v_idxs[-2] if len(v_idxs) >= 2 else None
                elif pos_mode == "antepenultimate":
                    target_v = v_idxs[-3] if len(v_idxs) >= 3 else v_idxs[0]
                elif pos_mode == "seam":
                    if boundaries:
                        seam_edge = max(boundaries)
                        after_seam = [vi for vi in v_idxs if vi >= seam_edge]
                        target_v = (
                            after_seam[0]
                            if after_seam
                            else (v_idxs[-2] if len(v_idxs) >= 2 else v_idxs[0])
                        )
                    else:
                        target_v = v_idxs[-2] if len(v_idxs) >= 2 else v_idxs[0]
            if target_v is not None:
                cleaned[target_v] = eng.apply_features(cleaned[target_v], {"downstep": True})
        out = cleaned

    if config.stress_override is not None and config.stress_override != "inherit":
        cleaned_s: list[str] = []
        for p in out:
            if p.startswith("\u02c8"):
                base, flags, _ = eng.split_phone(p)
                flags["stress"] = False
                cleaned_s.append(eng.compose_phone(base, flags, ""))
            else:
                cleaned_s.append(p)
        s_mode = config.stress_override
        if s_mode != "none":
            v_idxs = [i for i, p in enumerate(cleaned_s) if eng.matches(p, {"syl": True})]
            target_s: int | None = None
            if v_idxs:
                if s_mode == "initial":
                    target_s = v_idxs[0]
                elif s_mode == "ultimate":
                    target_s = v_idxs[-1]
                elif s_mode == "penultimate":
                    target_s = v_idxs[-2] if len(v_idxs) >= 2 else v_idxs[0]
                elif s_mode == "antepenultimate":
                    target_s = v_idxs[-3] if len(v_idxs) >= 3 else v_idxs[0]
            if target_s is not None:
                base, flags, _ = eng.split_phone(cleaned_s[target_s])
                flags["stress"] = True
                cleaned_s[target_s] = eng.compose_phone(base, flags, "\u02c8")
        out = cleaned_s

    if accent_override:
        resolved_accent: str | None = accent_override
    elif config.prosody_accent:
        resolved_accent = config.prosody_accent
    elif state.phonology.prosody.system == "pitch_accent":
        resolved_accent = state.phonology.prosody.default_accent
    else:
        resolved_accent = None

    return out, resolved_accent


def apply_word_normalisation(
    phones: list[str],
    state: LanguageState,
    config: WordNormalisationConfig,
    *,
    boundaries: list[int] | None = None,
    accent_override: str | None = None,
    is_loan: bool = False,
    engine: FeatureEngine | None = None,
) -> tuple[list[str], str | None]:
    """Apply standing phonological (seam-aware) and prosodic normalisation to *phones*."""
    eng = engine or get_feature_engine()
    cur = [eng.strip_prosody(p) for p in phones] if (is_loan and config.strip_donor_prosody) else list(phones)
    cur_bnds = list(boundaries or [])
    for raw in config.sound_rules:
        for ast_rule in parse_sound_rules(raw):
            cur, cur_bnds, _ = apply_sound_rule_to_phones_with_boundaries(
                cur,
                ast_rule,
                state.phonology.stress_rule,
                eng,
                morpheme_boundaries=cur_bnds,
                phonotactics=state.phonology.phonotactics,
            )
    return apply_word_normalisation_prosody(
        cur,
        state,
        config,
        boundaries=cur_bnds,
        accent_override=accent_override,
        engine=eng,
    )


def adapt_loan_word(
    donor_ipa: list[str],
    state: LanguageState,
    adaptation_mode: str,
    adaptation_rules: list[str] | None = None,
    *,
    apply_standing: bool = True,
    accent_override: str | None = None,
) -> tuple[list[str], str | None]:
    """Adapt a borrowed IPA word through donor prosody stripping, standing/event rules, inventory fit, and prosody."""
    engine = get_feature_engine()
    loan_norm = state.phonology.loan_normalisation
    keep_target_prosody = (
        state.phonology.prosody.system in {"tone", "pitch_drop"}
        or state.phonology.stress_rule == "lexical"
    )
    phones = list(donor_ipa)

    # 1. Strip donor prosody when configured or when recipient lacks tone/downstep/lexical stress
    if (apply_standing and loan_norm.strip_donor_prosody) or not keep_target_prosody:
        phones = [engine.strip_prosody(p) for p in phones]

    # 2. Apply standing loanword phonological rules
    if apply_standing and loan_norm.sound_rules:
        for raw in loan_norm.sound_rules:
            for ast_rule in parse_sound_rules(raw):
                phones = apply_sound_rule_to_phones(
                    phones,
                    ast_rule,
                    state.phonology.stress_rule,
                    engine,
                    phonotactics=state.phonology.phonotactics,
                )

    # 3. Apply per-event adaptation rules
    if adaptation_rules:
        for raw in adaptation_rules:
            for ast_rule in parse_sound_rules(raw):
                phones = apply_sound_rule_to_phones(
                    phones,
                    ast_rule,
                    state.phonology.stress_rule,
                    engine,
                    phonotactics=state.phonology.phonotactics,
                )

    # 4. Strict inventory + phonotactics repair
    if adaptation_mode == "strict":
        inv = state.phonology.vowels + state.phonology.consonants
        if inv:
            phones = [
                engine.closest_in_inventory(p, inv, preserve_prosody=keep_target_prosody)
                for p in phones
            ]
        if state.phonology.phonotactics.has_constraints():
            phones = state.phonology.phonotactics.repair_phones(
                phones, state.phonology.vowels, engine
            )

    # 5. Apply standing prosodic normalisation
    if apply_standing:
        return apply_word_normalisation_prosody(
            phones,
            state,
            loan_norm,
            accent_override=accent_override,
            engine=engine,
        )
    if accent_override:
        return phones, accent_override
    if state.phonology.prosody.system == "pitch_accent":
        return phones, state.phonology.prosody.default_accent
    return phones, None


def adapt_loan_phones(
    donor_ipa: list[str],
    state: LanguageState,
    adaptation_mode: str,
    adaptation_rules: list[str] | None = None,
    *,
    apply_standing: bool = True,
    accent_override: str | None = None,
) -> list[str]:
    """Adapt a borrowed IPA word into a recipient phonology according to baked rules."""
    phones, _ = adapt_loan_word(
        donor_ipa,
        state,
        adaptation_mode,
        adaptation_rules,
        apply_standing=apply_standing,
        accent_override=accent_override,
    )
    return phones


def _should_skip_pos_materialisation(state: LanguageState, pos: UniversalPOS) -> bool:
    if pos != "NUM":
        return False
    pars = [p for p in state.paradigms.values() if p.pos == "NUM"]
    if not pars:
        return True
    return all(
        all(a.features.get("NumType") == "Ord" for a in p.affixes)
        for p in pars
        if p.affixes
    )


def citation_feature_key(lex: Lexeme, paradigm: MorphParadigm | None = None) -> str:
    """Return the canonical citation cell feature-key for *lex*."""
    if lex.forms:
        for cand in _CITATION_KEY_PRIORITY:
            if cand in lex.forms:
                return cand
        return min(
            sorted(lex.forms.keys()),
            key=lambda k: (k.count("=") if k else 0, len(k)),
        )
    if paradigm is not None and paradigm.obligatory_dimensions:
        bundles = paradigm.enumerate_cell_bundles(lex)
        keys = [serialise_feature_key(b) for b in bundles]
        for cand in _CITATION_KEY_PRIORITY:
            if cand in keys:
                return cand
        if keys:
            return min(sorted(keys), key=lambda k: (k.count("=") if k else 0, len(k)))
    return serialise_feature_key(lex.inherent_features)


def select_grouped_affix_rules_full(
    paradigm: MorphParadigm,
    target_features: dict[str, str],
    only_uncovered: bool = False,
    stem_ipa: list[str] | None = None,
) -> tuple[list[AffixRule], list[AffixRule], list[AffixRule]]:
    """Select winning prefix, infix, and suffix AffixRule objects ordered outwardly from the stem."""
    eff = dict(target_features)
    if "Case" in eff:
        avail_cases = {r.features.get("Case") for r in paradigm.affixes if "Case" in r.features}
        if avail_cases and eff["Case"] not in avail_cases:
            if "Nom" in avail_cases:
                eff["Case"] = "Nom"
            elif "Abs" in avail_cases:
                eff["Case"] = "Abs"

    slot_candidates: dict[tuple[str, int], list[AffixRule]] = {}
    for rule in paradigm.affixes:
        if not rule.features:
            continue
        if only_uncovered and not any(k in eff for k in rule.features):
            continue
        if not rule.matches(eff):
            continue
        if stem_ipa and rule.conditioning_env and not affix_conditioning_matches(rule.conditioning_env, stem_ipa):
            continue
        slot_candidates.setdefault((rule.position, rule.slot), []).append(rule)

    selected: list[AffixRule] = []
    for (_, _), rules in sorted(slot_candidates.items(), key=lambda item: item[0]):
        rules.sort(
            key=lambda r: (len(r.features), 1 if r.conditioning_env else 0, 1 if r.ipa else 0),
            reverse=True,
        )
        selected.append(rules[0])

    # Prefixes order outwardly from stem: highest slot outermost, slot 1 closest to stem (3-2-1-STEM)
    prefixes = sorted((r for r in selected if r.position == "prefix"), key=lambda r: r.slot, reverse=True)
    infixes = sorted((r for r in selected if r.position == "infix"), key=lambda r: r.slot)
    suffixes = sorted((r for r in selected if r.position == "suffix"), key=lambda r: r.slot)
    return prefixes, infixes, suffixes


def select_grouped_affix_rules(
    paradigm: MorphParadigm,
    target_features: dict[str, str],
    only_uncovered: bool = False,
) -> tuple[list[AffixRule], list[AffixRule]]:
    """Select winning prefix and suffix AffixRule objects ordered outwardly from the stem."""
    prefixes, _, suffixes = select_grouped_affix_rules_full(
        paradigm, target_features, only_uncovered=only_uncovered
    )
    return prefixes, suffixes


def _strip_downstep_from_phones(phones: list[str], engine: FeatureEngine) -> list[str]:
    return [engine.apply_features(p, {"downstep": False}) if engine.split_phone(p)[1].get("downstep") else p for p in phones]


def _apply_affix_downstep_effects(
    phones: list[str],
    stem_end_idx: int,
    suf_rules: list[AffixRule],
    engine: FeatureEngine,
) -> list[str]:
    """Apply Japanese-style ``deaccent`` or ``pre_accent`` suffix effects to an assembled cell."""
    effect: str | None = None
    for r in reversed(suf_rules):
        eff = normalise_accent_effect(r.accent_effect)
        if eff in {"deaccent", "pre_accent"}:
            effect = eff
            break
    if effect == "deaccent":
        return _strip_downstep_from_phones(phones, engine)
    if effect == "pre_accent":
        cleaned = _strip_downstep_from_phones(phones, engine)
        stem_vowels = [
            i
            for i in range(min(stem_end_idx, len(cleaned)))
            if engine.matches(cleaned[i], {"syl": True})
        ]
        if stem_vowels:
            cleaned[stem_vowels[-1]] = engine.apply_features(cleaned[stem_vowels[-1]], {"downstep": True})
        return cleaned
    return phones


def assemble_cell_with_boundaries(
    lex: Lexeme,
    paradigm: MorphParadigm,
    bundle: dict[str, str],
    stress_rule: str = "initial",
    prosody: ProsodyConfig | None = None,
    *,
    word_gen: object = None,
) -> tuple[list[str], list[int], int]:
    """Assemble ``(full_ipa, morpheme_boundaries, prefix_len)`` for one paradigm cell."""
    merged = {**lex.inherent_features, **bundle}
    resolved = resolve_irregular_form(lex, bundle)
    eng = get_feature_engine()
    if resolved is not None:
        base_ipa, _, covered = resolved
        if covered == set(merged.keys()):
            return list(base_ipa), [], 0
        extra_feats = {k: v for k, v in merged.items() if k not in covered}
        pref_rules, infix_rules, suf_rules, circ_rules, redup_rules, sup_rules, tmp_rules = paradigm._select_full_affix_rules(
            extra_feats, only_uncovered=True, stem_ipa=base_ipa, word_gen=word_gen
        )
        dis_rules, met_rules = paradigm._select_disfix_and_metathesis(
            extra_feats, only_uncovered=True, stem_ipa=base_ipa, word_gen=word_gen
        )
        sm_rules = paradigm._select_stem_mutations(
            extra_feats, only_uncovered=True, stem_ipa=base_ipa, word_gen=word_gen
        )
        stem = list(base_ipa)
    else:
        stem = paradigm.extract_stem(lex)
        pref_rules, infix_rules, suf_rules, circ_rules, redup_rules, sup_rules, tmp_rules = paradigm._select_full_affix_rules(
            merged, only_uncovered=False, stem_ipa=stem, word_gen=word_gen
        )
        dis_rules, met_rules = paradigm._select_disfix_and_metathesis(
            merged, only_uncovered=False, stem_ipa=stem, word_gen=word_gen
        )
        sm_rules = paradigm._select_stem_mutations(
            merged, only_uncovered=False, stem_ipa=stem, word_gen=word_gen
        )

    for sm_r in sm_rules:
        stem, _ = apply_stem_mutation(stem, sm_r)
    for trule in tmp_rules:
        if trule.template_pattern:
            stem = apply_templatic_pattern(stem, trule.template_pattern, engine=eng)
    for drule in dis_rules:
        stem = apply_disfix_to_stem(stem, count=drule.disfix_count, edge=drule.disfix_edge, engine=eng)
    for mrule in met_rules:
        stem = apply_morph_metathesis_to_stem(stem, edge=mrule.metathesis_edge, engine=eng)

    stem_bnds: list[int] = []
    if infix_rules:
        for irule in infix_rules:
            stem, i_bnds = apply_infix_to_stem(
                stem, irule.ipa, irule.infix_anchor, engine=eng, stress_rule=stress_rule
            )
            stem_bnds.extend(i_bnds)

    red_prefs: list[list[str]] = []
    red_sufs: list[list[str]] = []
    for rrule in redup_rules:
        rp, stem, rs = apply_reduplication_to_stem(
            stem, rrule.redup_mode, engine=eng, linker_ipa=rrule.redup_linker_ipa
        )
        if rp:
            red_prefs.insert(0, rp)
        if rs:
            red_sufs.append(rs)

    for srule in sup_rules:
        stem = apply_suprafix_to_stem(
            stem,
            tone=srule.suprafix_tone,
            stress=srule.suprafix_stress,
            target=srule.suprafix_target,
            engine=eng,
        )

    out: list[str] = []
    boundaries: list[int] = []
    for pr in pref_rules:
        if pr.ipa:
            if out:
                boundaries.append(len(out))
            out.extend(pr.ipa)
    for cr in reversed(circ_rules):
        if cr.ipa:
            if out:
                boundaries.append(len(out))
            out.extend(cr.ipa)
    for rp in red_prefs:
        if rp:
            if out:
                boundaries.append(len(out))
            out.extend(rp)
    prefix_len = len(out)
    if prefix_len > 0 and stem:
        boundaries.append(prefix_len)
    for sb in stem_bnds:
        boundaries.append(prefix_len + sb)
    out.extend(stem)
    stem_end_idx = len(out)
    for rs in red_sufs:
        if rs:
            if out and len(out) not in boundaries:
                boundaries.append(len(out))
            out.extend(rs)
    for cr in circ_rules:
        if cr.circumfix_suffix_ipa:
            if out and len(out) not in boundaries:
                boundaries.append(len(out))
            out.extend(cr.circumfix_suffix_ipa)
    for sf in suf_rules:
        if sf.ipa:
            if out and len(out) not in boundaries:
                boundaries.append(len(out))
            out.extend(sf.ipa)

    if (
        prosody is not None
        and prosody.system == "pitch_drop"
        and prosody.affix_accent_interaction
        and suf_rules
    ):
        out = _apply_affix_downstep_effects(out, stem_end_idx, suf_rules, get_feature_engine())
    if prosody is not None and prosody.tone_sandhi_rules:
        out = apply_tone_sandhi(out, prosody.tone_sandhi_rules, eng, domain="word")

    clean_bnds = sorted({b for b in boundaries if 0 < b < len(out)})
    return out, clean_bnds, prefix_len


def _compute_bundle_pitch_accent(
    lex: Lexeme,
    paradigm: MorphParadigm,
    bundle: dict[str, str],
    prosody: ProsodyConfig,
) -> str | None:
    if prosody.system != "pitch_accent":
        return None
    if not prosody.affix_accent_interaction:
        return lex.prosody_accent
    merged = {**lex.inherent_features, **bundle}
    stem_ipa = paradigm.extract_stem(lex)
    pref_rules, infix_rules, suf_rules = select_grouped_affix_rules_full(
        paradigm, merged, only_uncovered=False, stem_ipa=stem_ipa
    )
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
    return lex.prosody_accent


def materialise_lexeme_forms(
    lex: Lexeme,
    paradigm: MorphParadigm,
    overwrite: bool = False,
    prosody: ProsodyConfig | None = None,
    *,
    force_eager: bool = False,
    word_gen: object = None,
) -> None:
    """Populate ``lex.forms``, ``form_boundaries``, ``form_prefix_lens``, and ``form_accents``.

    For large paradigms (> ``EAGER_MATERIALISE_CELL_LIMIT`` estimated cells), leaves ``lex.forms``
    sparse and relies on lazy rule-based inflection unless *force_eager* is True (C1-6).
    """
    if not paradigm.affixes and not paradigm.stem_mutations:
        return
    if not force_eager and paradigm.estimated_cell_count() > EAGER_MATERIALISE_CELL_LIMIT:
        if overwrite:
            lex.forms.clear()
            lex.form_boundaries.clear()
            lex.form_prefix_lens.clear()
            lex.form_accents.clear()
        return
    if overwrite:
        lex.forms.clear()
        lex.form_boundaries.clear()
        lex.form_prefix_lens.clear()
        lex.form_accents.clear()

    bundles = paradigm.enumerate_cell_bundles(lex)
    for b in bundles:
        fkey = serialise_feature_key(b)
        if not overwrite and fkey in lex.forms:
            continue
        full_ipa, bnds, p_len = assemble_cell_with_boundaries(
            lex, paradigm, b, prosody=prosody, word_gen=word_gen
        )
        lex.forms[fkey] = full_ipa
        lex.form_boundaries[fkey] = bnds
        lex.form_prefix_lens[fkey] = p_len
        if prosody is not None and prosody.system == "pitch_accent":
            acc = _compute_bundle_pitch_accent(lex, paradigm, b, prosody)
            if acc is not None:
                lex.form_accents[fkey] = acc


def prune_redundant_lexeme_forms(state: LanguageState) -> int:
    """Drop materialised ``lex.forms`` cells identical to rule-based synthesis (sparse override storage)."""
    from strangelang_translate.models.lexicon import parse_feature_key

    removed = 0
    prosody = state.phonology.prosody
    stress_rule = state.phonology.stress_rule
    for lex in state.lexicon.values():
        if not lex.forms:
            continue
        par = state.get_paradigm(lex.pos, lex.inflection_class)
        if par is None or not par.affixes:
            continue
        for fkey in list(lex.forms.keys()):
            bundle = parse_feature_key(fkey)
            rule_ipa, _, _ = assemble_cell_with_boundaries(
                lex, par, bundle, stress_rule=stress_rule, prosody=prosody
            )
            if lex.forms[fkey] != rule_ipa:
                continue
            rule_acc = _compute_bundle_pitch_accent(lex, par, bundle, prosody) if prosody.system == "pitch_accent" else None
            if lex.form_accents.get(fkey) != rule_acc:
                continue
            lex.forms.pop(fkey, None)
            lex.form_boundaries.pop(fkey, None)
            lex.form_prefix_lens.pop(fkey, None)
            # Keep non-default per-cell accent overrides intact on form_accents
            if fkey in lex.form_accents and lex.form_accents[fkey] == lex.prosody_accent:
                lex.form_accents.pop(fkey, None)
            removed += 1
    return removed


def stem_matches_conditioning(stem: list[str], cond: str, engine: FeatureEngine) -> bool:
    if not stem:
        return False
    final_p = stem[-1]
    if cond.startswith("final_phone:"):
        return final_p == cond.split(":", 1)[1]
    if cond.startswith("final:[") and cond.endswith("]"):
        inner = cond[7:-1].strip()
        feats: dict[str, bool] = {}
        for part in inner.split(","):
            p = part.strip()
            if p and p[0] in {"+", "-"}:
                feats[engine.normalise_feature_name(p[1:].strip())] = p[0] == "+"
        return all(engine.matches(final_p, {k: v}) for k, v in feats.items())
    return False


def select_productive_class_for_new_word(
    state: LanguageState,
    pos: UniversalPOS,
    ipa: list[str],
    engine: FeatureEngine | None = None,
) -> tuple[str, list[str]]:
    """Select the best-matching open (productive) inflection class for an unseen runtime word."""
    eng = engine or get_feature_engine()
    eff_pos: UniversalPOS = pos
    all_pars = [p for p in state.paradigms.values() if p.pos == eff_pos]
    if not all_pars and pos == "PROPN":
        eff_pos = "NOUN"
        all_pars = [p for p in state.paradigms.values() if p.pos == eff_pos]
    if not all_pars:
        return "default", []

    open_pars = [p for p in all_pars if p.productive]
    if not open_pars:
        open_pars = [p for p in all_pars if p.inflection_class == "default"] or [all_pars[0]]

    member_counts = Counter(
        lx.inflection_class
        for lx in state.lexicon.values()
        if lx.pos == eff_pos and lx.register != "archaic"
    )
    best_cls = open_pars[0].inflection_class
    best_score = (-1.0, -1)
    for par in open_pars:
        cond_score = 0.0
        for c in par.stem_conditioning:
            if stem_matches_conditioning(ipa, c, eng):
                cond_score = max(cond_score, 2.0 if c.startswith("final_phone:") else 1.5)
        if par.inflection_class == "default":
            cond_score = max(cond_score, 0.2)
        key_score = (cond_score, member_counts.get(par.inflection_class, 0))
        if key_score > best_score:
            best_score = key_score
            best_cls = par.inflection_class

    all_cls_names = [p.inflection_class for p in all_pars]
    return best_cls, (all_cls_names if len(all_cls_names) > 1 else [])


def match_assimilated_proper_noun_paradigm(
    state: LanguageState,
    ipa: list[str],
    engine: FeatureEngine | None = None,
) -> MorphParadigm | None:
    """Return a matching case-marking paradigm for an unregistered proper name, else None."""
    if not ipa:
        return None
    eng = engine or get_feature_engine()
    propn_pars = [p for p in state.paradigms.values() if p.pos == "PROPN" and any("Case" in a.features for a in p.affixes)]
    eff_pos: UniversalPOS = "PROPN" if propn_pars else "NOUN"
    cand_pars = propn_pars or [
        p for p in state.paradigms.values() if p.pos == "NOUN" and any("Case" in a.features for a in p.affixes)
    ]
    if not cand_pars:
        return None

    member_counts = Counter(
        lx.inflection_class
        for lx in state.lexicon.values()
        if lx.pos in {"NOUN", "PROPN"} and lx.register != "archaic"
    )
    finals_by_class: dict[str, set[str]] = {}
    for lx in state.lexicon.values():
        if lx.pos in {"NOUN", "PROPN"} and lx.register != "archaic" and lx.ipa:
            finals_by_class.setdefault(lx.inflection_class, set()).add(lx.ipa[-1])

    final_p = ipa[-1]
    is_vowel = eng.matches(final_p, {"syl": True})
    base_v = eng.strip_prosody(final_p).rstrip("\u02d0\u02d1")

    best_par: MorphParadigm | None = None
    best_score: tuple[float, int] = (0.0, -1)
    for par in cand_pars:
        match_score = 0.0
        strip = par.stem_strip_ipa
        if strip and len(ipa) >= len(strip) and ipa[-len(strip) :] == strip:
            match_score = max(match_score, 2.5)
        for c in par.stem_conditioning:
            if stem_matches_conditioning(ipa, c, eng):
                match_score = max(match_score, 2.0 if c.startswith("final_phone:") else 1.5)
        if match_score == 0.0:
            par_finals = finals_by_class.get(par.inflection_class, set())
            if is_vowel:
                if final_p in par_finals or any(
                    eng.matches(p, {"syl": True}) and eng.strip_prosody(p).rstrip("\u02d0\u02d1") == base_v for p in par_finals
                ):
                    match_score = 1.0
            else:
                if any(not eng.matches(p, {"syl": True}) for p in par_finals):
                    match_score = 1.0
        if match_score > 0.0:
            key = (match_score, member_counts.get(par.inflection_class, 0))
            if key > best_score:
                best_score = key
                best_par = par
    return best_par


def evolve_oov_cells_forward(
    lemma_ipa: list[str],
    pos: UniversalPOS,
    donor_state: LanguageState | None,
    target_state: LanguageState,
    declarative_oov_chain: list[str] | None,
    irregular_surfs_ipa: dict[str, list[str]] | None = None,
    engine: FeatureEngine | None = None,
) -> tuple[list[str], dict[str, list[str]], dict[str, list[int]], dict[str, int], str]:
    """Materialise proto cells for a native OOV and evolve all cells through *declarative_oov_chain*."""
    eng = engine or get_feature_engine()
    tmp_lex = Lexeme(
        lexeme_id="_oov_tmp",
        ipa=list(lemma_ipa),
        pos=pos,
        irregular_forms=dict(irregular_surfs_ipa or {}),
    )
    donor_par = None
    if donor_state is not None:
        donor_cls, _ = select_productive_class_for_new_word(donor_state, pos, lemma_ipa, eng)
        donor_par = donor_state.get_paradigm(pos, donor_cls) or donor_state.get_paradigm(pos, "default")
    if donor_par is not None and donor_par.affixes and pos != "NUM":
        materialise_lexeme_forms(tmp_lex, donor_par, overwrite=True)

    stress_rule = target_state.phonology.stress_rule
    target_pt = target_state.phonology.phonotactics
    target_inv = target_state.phonology.vowels + target_state.phonology.consonants
    keep_prosody = target_state.phonology.prosody.system in {"tone", "pitch_drop"}

    sound_rules: list[SoundRuleAST] = []
    for raw_rule in declarative_oov_chain or []:
        sound_rules.extend(parse_sound_rules(raw_rule))

    if tmp_lex.forms:
        for fkey in list(tmp_lex.forms.keys()):
            phones = list(tmp_lex.forms[fkey])
            bnds = list(tmp_lex.form_boundaries.get(fkey, []))
            plen = int(tmp_lex.form_prefix_lens.get(fkey, 0))
            for sr in sound_rules:
                phones, bnds, plen = apply_sound_rule_to_phones_with_boundaries(
                    phones,
                    sr,
                    stress_rule=stress_rule,
                    engine=eng,
                    morpheme_boundaries=bnds,
                    prefix_len=plen,
                    phonotactics=target_pt,
                )
            if target_inv:
                phones = [
                    eng.closest_in_inventory(p, target_inv, preserve_prosody=keep_prosody)
                    for p in phones
                ]
            tmp_lex.forms[fkey] = phones
            tmp_lex.form_boundaries[fkey] = bnds
            tmp_lex.form_prefix_lens[fkey] = plen
        cit_key = citation_feature_key(tmp_lex, donor_par)
        evolved_cit = list(tmp_lex.forms.get(cit_key, lemma_ipa))
        if donor_par is not None and donor_par.stem_strip_ipa and "" not in tmp_lex.forms:
            base_ev = list(lemma_ipa)
            for sr in sound_rules:
                base_ev, _, _ = apply_sound_rule_to_phones_with_boundaries(
                    base_ev, sr, stress_rule=stress_rule, engine=eng, phonotactics=target_pt
                )
            if target_inv:
                base_ev = [
                    eng.closest_in_inventory(p, target_inv, preserve_prosody=keep_prosody)
                    for p in base_ev
                ]
            evolved_cit = base_ev
        inf_cls, _ = select_productive_class_for_new_word(target_state, pos, evolved_cit, eng)
        return (
            evolved_cit,
            tmp_lex.forms,
            tmp_lex.form_boundaries,
            tmp_lex.form_prefix_lens,
            inf_cls,
        )

    phones = list(lemma_ipa)
    for sr in sound_rules:
        phones, _, _ = apply_sound_rule_to_phones_with_boundaries(
            phones, sr, stress_rule=stress_rule, engine=eng, phonotactics=target_pt
        )
    if target_inv:
        phones = [
            eng.closest_in_inventory(p, target_inv, preserve_prosody=keep_prosody)
            for p in phones
        ]
    inf_cls, _ = select_productive_class_for_new_word(target_state, pos, phones, eng)
    return phones, {}, {}, {}, inf_cls
