"""Reverse morphological analyser, beam-scored disambiguator, and homophone/syncretism prompt emitter."""

from __future__ import annotations

import math
import re
import unicodedata
from typing import Literal

from pydantic import BaseModel, Field

from strangelang_translate.models.lexicon import UniversalPOS, parse_feature_key
from strangelang_translate.models.morphosyntax import resolve_cell_accent
from strangelang_translate.models.state import LanguageState
from strangelang_translate.orthography.surface import render_lexeme_surface
from strangelang_translate.translation.disambiguation import AmbiguityOption, AmbiguityPrompt
from strangelang_translate.translation.ir import SentenceIR, TokenIR


class CandidateReading(BaseModel):
    """One morphological decomposition of a surface conlang token."""

    lexeme_id: str
    concept_id: str
    pos: UniversalPOS
    features: dict[str, str] = Field(default_factory=dict)
    frequency: float = 4.0
    is_analytic_marker: str | None = None


class StemReading(BaseModel):
    """Compact extracted-stem index entry supporting lazy multi-slot reverse analysis (C1-6)."""

    lexeme_id: str
    concept_id: str
    pos: UniversalPOS
    inflection_class: str = "default"
    inherent_features: dict[str, str] = Field(default_factory=dict)
    frequency: float = 4.0


_EAGER_INDEX_CELL_LIMIT = 48
_EAGER_INDEX_TOTAL_CELL_BUDGET = 20_000


class ReverseIndex(BaseModel):
    """Hybrid surface + stem ReverseIndex compiled into .slang bundles (scalable past 10k x 100+ cells)."""

    surface_map: dict[str, list[CandidateReading]] = Field(default_factory=dict)
    stem_map: dict[str, list[StemReading]] = Field(default_factory=dict)
    root_map: dict[str, list[StemReading]] = Field(default_factory=dict)
    suffix_table: list[tuple[str, UniversalPOS, dict[str, str]]] = Field(default_factory=list)
    prefix_table: list[tuple[str, UniversalPOS, dict[str, str]]] = Field(default_factory=list)
    infix_table: list[tuple[str, UniversalPOS, dict[str, str]]] = Field(default_factory=list)

    @classmethod
    def build(cls, state: LanguageState) -> ReverseIndex:
        surface_map: dict[str, list[CandidateReading]] = {}
        seen_surface_keys: dict[str, set[tuple[str, str, tuple[tuple[str, str], ...]]]] = {}
        stem_map: dict[str, list[StemReading]] = {}
        root_map: dict[str, list[StemReading]] = {}
        marker_by_lex_id = {v: k for k, v in state.syntax.analytic_markers.items()}
        unicase = state.phonology.capitalisation == "none"
        n_lex = max(1, len(state.lexicon))
        from strangelang_translate.models.morphosyntax import extract_consonantal_root

        def _norm_key(text: str) -> str:
            norm = unicodedata.normalize("NFC", text)
            return norm if unicase else norm.lower()

        def _add_surface(surf_key: str, reading: CandidateReading) -> None:
            if not surf_key:
                return
            dedup_sig = (
                reading.lexeme_id,
                reading.concept_id,
                tuple(sorted(reading.features.items())),
            )
            seen = seen_surface_keys.setdefault(surf_key, set())
            if dedup_sig in seen:
                return
            seen.add(dedup_sig)
            surface_map.setdefault(surf_key, []).append(reading)

        # Cache per-paradigm eagerness decision so large paradigms stay lazy & compact
        par_eager: dict[str, bool] = {}
        for pid, par in state.paradigms.items():
            est = par.estimated_cell_count()
            par_eager[pid] = est <= _EAGER_INDEX_CELL_LIMIT and (est * n_lex) <= _EAGER_INDEX_TOTAL_CELL_BUDGET

        # Respect explicit semantic overrides & coinages: if concept X maps to lexeme Y,
        # prioritise X on Y (and filter narrowed previous senses if desired)
        override_concepts_by_lex: dict[str, list[str]] = {}
        remapped_concepts: set[str] = set()
        for ov in state.overrides.values():
            if ov.kind in {"concept_remap", "coinage"} and ov.target_lexeme_id:
                remapped_concepts.add(ov.source_concept)
                override_concepts_by_lex.setdefault(ov.target_lexeme_id, []).append(
                    ov.source_concept
                )

        for lex in state.lexicon.values():
            concepts_for_lex = list(lex.concepts)
            for extra_c in override_concepts_by_lex.get(lex.lexeme_id, []):
                if extra_c not in concepts_for_lex:
                    concepts_for_lex.insert(0, extra_c)

            valid_concepts = [
                cid
                for cid in concepts_for_lex
                if not (
                    cid in remapped_concepts
                    and cid not in override_concepts_by_lex.get(lex.lexeme_id, [])
                )
            ]

            paradigm = state.get_paradigm(lex.pos, lex.inflection_class)
            # Always index extracted stem for lazy multi-slot reverse analysis
            if paradigm is not None and (paradigm.affixes or paradigm.stem_mutations):
                stem_ipa = paradigm.extract_stem(lex)
                stem_key = _norm_key(state.phonology.ipa_to_orthography(stem_ipa))
                if stem_key:
                    stem_bucket = stem_map.setdefault(stem_key, [])
                    for cid in valid_concepts:
                        stem_bucket.append(
                            StemReading(
                                lexeme_id=lex.lexeme_id,
                                concept_id=cid,
                                pos=lex.pos,
                                inflection_class=lex.inflection_class,
                                inherent_features=dict(lex.inherent_features),
                                frequency=lex.frequency,
                            )
                        )
                if any(a.position == "template" for a in paradigm.affixes):
                    c_root = extract_consonantal_root(stem_ipa)
                    if c_root:
                        root_key = _norm_key("".join(c_root))
                        r_bucket = root_map.setdefault(root_key, [])
                        for cid in valid_concepts:
                            r_bucket.append(
                                StemReading(
                                    lexeme_id=lex.lexeme_id,
                                    concept_id=cid,
                                    pos=lex.pos,
                                    inflection_class=lex.inflection_class,
                                    inherent_features=dict(lex.inherent_features),
                                    frequency=lex.frequency,
                                )
                            )

            # Always index bare citation form + irregulars + sparse materialised overrides
            base_surf = _norm_key(
                render_lexeme_surface(state, lex, dict(lex.inherent_features), lex.ipa)
            )
            marker_val = marker_by_lex_id.get(lex.lexeme_id)
            if base_surf:
                for cid in valid_concepts:
                    _add_surface(
                        base_surf,
                        CandidateReading(
                            lexeme_id=lex.lexeme_id,
                            concept_id=cid,
                            pos=lex.pos,
                            features=dict(lex.inherent_features),
                            frequency=lex.frequency,
                            is_analytic_marker=marker_val,
                        ),
                    )

            forms: list[tuple[dict[str, str], list[str]]]
            if paradigm is not None and par_eager.get(paradigm.paradigm_id, False):
                forms = paradigm.enumerate_forms(lex, word_gen=state.phonology.word_gen)
            else:
                forms = []
                for k_str, form_ipa in lex.irregular_forms.items():
                    forms.append((parse_feature_key(k_str), list(form_ipa)))
                for k_str, form_ipa in lex.forms.items():
                    forms.append((parse_feature_key(k_str), list(form_ipa)))

            for feats, form_ipa in forms:
                f_accent = resolve_cell_accent(lex, feats, paradigm, state.phonology.prosody)
                surf = _norm_key(render_lexeme_surface(state, lex, feats, form_ipa, accent=f_accent))
                if not surf:
                    continue
                for cid in valid_concepts:
                    _add_surface(
                        surf,
                        CandidateReading(
                            lexeme_id=lex.lexeme_id,
                            concept_id=cid,
                            pos=lex.pos,
                            features=feats,
                            frequency=lex.frequency,
                            is_analytic_marker=marker_val,
                        ),
                    )

        suffix_table: list[tuple[str, UniversalPOS, dict[str, str]]] = []
        prefix_table: list[tuple[str, UniversalPOS, dict[str, str]]] = []
        infix_table: list[tuple[str, UniversalPOS, dict[str, str]]] = []
        for p in state.paradigms.values():
            for aff in p.affixes:
                if not aff.ipa:
                    continue
                aff_orth = _norm_key(state.phonology.ipa_to_orthography(aff.ipa))
                if not aff_orth:
                    continue
                if aff.position == "suffix":
                    suffix_table.append((aff_orth, p.pos, dict(aff.features)))
                elif aff.position == "prefix":
                    prefix_table.append((aff_orth, p.pos, dict(aff.features)))
                elif aff.position == "infix":
                    infix_table.append((aff_orth, p.pos, dict(aff.features)))
        suffix_table.sort(key=lambda item: len(item[0]), reverse=True)
        prefix_table.sort(key=lambda item: len(item[0]), reverse=True)
        infix_table.sort(key=lambda item: len(item[0]), reverse=True)
        return cls(
            surface_map=surface_map,
            stem_map=stem_map,
            root_map=root_map,
            suffix_table=suffix_table,
            prefix_table=prefix_table,
            infix_table=infix_table,
        )

    def lookup_candidates(
        self,
        surface_norm: str,
        source: LanguageState,
    ) -> list[CandidateReading]:
        """Return exact surface_map hits plus verified lazy multi-slot stem decompositions (C1-6)."""
        hits = list(self.surface_map.get(surface_norm, []))
        has_lazy_pars = any(
            par.estimated_cell_count() > _EAGER_INDEX_CELL_LIMIT
            for par in source.paradigms.values()
        )
        if (hits and not has_lazy_pars) or not self.stem_map or not surface_norm:
            return hits

        unicase = source.phonology.capitalisation == "none"

        def _norm(s: str) -> str:
            n = unicodedata.normalize("NFC", s)
            return n if unicase else n.lower()

        seen: set[tuple[str, str, tuple[tuple[str, str], ...]]] = {
            (r.lexeme_id, r.concept_id, tuple(sorted(r.features.items()))) for r in hits
        }
        results: list[CandidateReading] = list(hits)

        for par in source.paradigms.values():
            if not par.affixes and not par.stem_mutations:
                continue
            if hits and par.estimated_cell_count() <= _EAGER_INDEX_CELL_LIMIT:
                continue
            pref_slots: dict[int, list[tuple[str, dict[str, str]]]] = {}
            suf_slots: dict[int, list[tuple[str, dict[str, str]]]] = {}
            inf_rules: list[tuple[str, dict[str, str]]] = []
            circ_rules: list[tuple[str, str, dict[str, str]]] = []
            redup_rules: list[tuple[str, str, dict[str, str]]] = []
            for aff in par.affixes:
                aff_o = _norm(source.phonology.ipa_to_orthography(aff.ipa)) if aff.ipa else ""
                if aff.position == "prefix":
                    pref_slots.setdefault(aff.slot, []).append((aff_o, dict(aff.features)))
                elif aff.position == "suffix":
                    suf_slots.setdefault(aff.slot, []).append((aff_o, dict(aff.features)))
                elif aff.position == "infix" and aff_o:
                    inf_rules.append((aff_o, dict(aff.features)))
                elif aff.position == "circumfix":
                    suf_o = (
                        _norm(source.phonology.ipa_to_orthography(aff.circumfix_suffix_ipa))
                        if aff.circumfix_suffix_ipa
                        else ""
                    )
                    if aff_o or suf_o:
                        circ_rules.append((aff_o, suf_o, dict(aff.features)))
                elif aff.position == "reduplication" and aff.redup_mode:
                    lnk_o = (
                        _norm(source.phonology.ipa_to_orthography(aff.redup_linker_ipa))
                        if aff.redup_linker_ipa
                        else ""
                    )
                    redup_rules.append((aff.redup_mode, lnk_o, dict(aff.features)))

            # Order outer -> inner for peeling
            pref_order = [pref_slots[k] for k in sorted(pref_slots.keys(), reverse=True)]
            suf_order = [suf_slots[k] for k in sorted(suf_slots.keys(), reverse=True)]

            def _add_verified_stem_reading(sr: StemReading, feats: dict[str, str]) -> None:
                if sr.pos != par.pos or sr.inflection_class != par.inflection_class:
                    return
                lx = source.lexicon.get(sr.lexeme_id)
                if lx is None:
                    return
                merged_f = {**sr.inherent_features, **feats}
                inf_ipa, _ = par.inflect(lx, merged_f, word_gen=source.phonology.word_gen)
                acc = resolve_cell_accent(lx, merged_f, par, source.phonology.prosody)
                if _norm(render_lexeme_surface(source, lx, merged_f, inf_ipa, accent=acc)) != surface_norm:
                    return
                sig = (sr.lexeme_id, sr.concept_id, tuple(sorted(merged_f.items())))
                if sig in seen:
                    return
                seen.add(sig)
                results.append(
                    CandidateReading(
                        lexeme_id=sr.lexeme_id,
                        concept_id=sr.concept_id,
                        pos=sr.pos,
                        features=merged_f,
                        frequency=sr.frequency,
                    )
                )

            def _verify_stem(stem_str: str, feats: dict[str, str]) -> None:
                cands = self.stem_map.get(stem_str)
                if cands:
                    for sr in cands:
                        _add_verified_stem_reading(sr, feats)
                elif par.stem_mutations:
                    from strangelang_translate.models.stem_mutations import invert_stem_mutation_candidates

                    cands_ipa_sm = source.phonology.orthography_to_ipa_candidates(stem_str, max_candidates=4)
                    for p_seq in cands_ipa_sm:
                        for sm in par.stem_mutations:
                            if any(k in feats and feats[k] != v for k, v in sm.features.items()):
                                continue
                            for base_ipa in invert_stem_mutation_candidates(p_seq, sm):
                                base_key = _norm(source.phonology.ipa_to_orthography(base_ipa))
                                for sr in self.stem_map.get(base_key, []):
                                    _add_verified_stem_reading(sr, {**feats, **sm.features})

            def _peel_redup(cur: str, feats: dict[str, str]) -> None:
                _verify_stem(cur, feats)
                for r_mode, lnk_o, r_feats in redup_rules:
                    if any(k in feats and feats[k] != v for k, v in r_feats.items()):
                        continue
                    rf = {**feats, **r_feats}
                    if r_mode == "full":
                        if lnk_o:
                            parts = cur.split(lnk_o, 1)
                            if len(parts) == 2 and parts[0] and parts[0] == parts[1]:
                                _verify_stem(parts[0], rf)
                        elif len(cur) % 2 == 0 and cur[: len(cur) // 2] == cur[len(cur) // 2 :]:
                            _verify_stem(cur[: len(cur) // 2], rf)
                    elif r_mode in {"cv_prefix", "cvc_prefix"}:
                        for cut in range(1, min(len(cur), 6)):
                            if lnk_o:
                                if cur[cut:].startswith(lnk_o):
                                    stem_cand = cur[cut + len(lnk_o) :]
                                    if stem_cand and stem_cand.startswith(cur[:cut]):
                                        _verify_stem(stem_cand, rf)
                            else:
                                stem_cand = cur[cut:]
                                if stem_cand and stem_cand.startswith(cur[:cut]):
                                    _verify_stem(stem_cand, rf)
                    elif r_mode in {"cv_suffix", "cvc_suffix"}:
                        for cut in range(1, min(len(cur), 6)):
                            tail = cur[-cut:]
                            head = cur[:-cut]
                            if lnk_o and head.endswith(lnk_o):
                                head = head[: -len(lnk_o)]
                            if head and head.endswith(tail):
                                _verify_stem(head, rf)

            def _peel_circumfixes(cur: str, feats: dict[str, str]) -> None:
                _peel_redup(cur, feats)
                for pref_o, suf_o, c_feats in circ_rules:
                    if any(k in feats and feats[k] != v for k, v in c_feats.items()):
                        continue
                    if (not pref_o or cur.startswith(pref_o)) and (not suf_o or cur.endswith(suf_o)):
                        inner_start = len(pref_o)
                        inner_end = len(cur) - len(suf_o) if suf_o else len(cur)
                        if inner_end > inner_start:
                            _peel_redup(cur[inner_start:inner_end], {**feats, **c_feats})

            def _peel_infixes(cur: str, feats: dict[str, str]) -> None:
                _peel_circumfixes(cur, feats)
                for inf_o, inf_f in inf_rules:
                    if any(k in feats and feats[k] != v for k, v in inf_f.items()):
                        continue
                    idx_i = cur.find(inf_o, 1)
                    while idx_i != -1 and idx_i + len(inf_o) < len(cur):
                        _peel_circumfixes(cur[:idx_i] + cur[idx_i + len(inf_o) :], {**feats, **inf_f})
                        idx_i = cur.find(inf_o, idx_i + 1)

            budget = [0]

            def _dedup_sorted_slot(slot_rules: list[tuple[str, dict[str, str]]]) -> list[tuple[str, dict[str, str]]]:
                seen_r: set[tuple[str, tuple[tuple[str, str], ...]]] = set()
                non_empty: list[tuple[str, dict[str, str]]] = []
                empty: list[tuple[str, dict[str, str]]] = []
                for ao, af in slot_rules:
                    key_r = (ao, tuple(sorted(af.items())))
                    if key_r in seen_r:
                        continue
                    seen_r.add(key_r)
                    if ao:
                        non_empty.append((ao, af))
                    else:
                        empty.append((ao, af))
                non_empty.sort(key=lambda x: len(x[0]), reverse=True)
                return non_empty + empty

            pref_order = [_dedup_sorted_slot(s) for s in pref_order]
            suf_order = [_dedup_sorted_slot(s) for s in suf_order]

            def _peel_suf(slot_idx: int, cur: str, feats: dict[str, str]) -> None:
                budget[0] += 1
                if budget[0] > 2000:
                    return
                if slot_idx >= len(suf_order):
                    _peel_infixes(cur, feats)
                    return
                seen_empty = False
                for aff_o, aff_f in suf_order[slot_idx]:
                    if any(k in feats and feats[k] != v for k, v in aff_f.items()):
                        continue
                    if not aff_o:
                        _peel_suf(slot_idx + 1, cur, {**feats, **aff_f})
                        seen_empty = True
                    elif cur.endswith(aff_o) and len(cur) > len(aff_o):
                        _peel_suf(slot_idx + 1, cur[: -len(aff_o)], {**feats, **aff_f})
                if not seen_empty:
                    _peel_suf(slot_idx + 1, cur, feats)

            def _peel_pref(slot_idx: int, cur: str, feats: dict[str, str]) -> None:
                budget[0] += 1
                if budget[0] > 2000:
                    return
                if slot_idx >= len(pref_order):
                    _peel_suf(0, cur, feats)
                    return
                seen_empty = False
                for aff_o, aff_f in pref_order[slot_idx]:
                    if any(k in feats and feats[k] != v for k, v in aff_f.items()):
                        continue
                    if not aff_o:
                        _peel_pref(slot_idx + 1, cur, {**feats, **aff_f})
                        seen_empty = True
                    elif cur.startswith(aff_o) and len(cur) > len(aff_o):
                        _peel_pref(slot_idx + 1, cur[len(aff_o) :], {**feats, **aff_f})
                if not seen_empty:
                    _peel_pref(slot_idx + 1, cur, feats)

            _peel_pref(0, surface_norm, {})

            # Suprafix reverse lookup (tone/stress-stripped stem match — E2-4)
            sup_rules = [a for a in par.affixes if a.position == "suprafix"]
            if sup_rules and not results:
                from strangelang_translate.models.phonology import get_feature_engine

                eng_s = get_feature_engine()
                base_surf = unicodedata.normalize(
                    "NFC",
                    "".join(
                        ch
                        for ch in unicodedata.normalize("NFD", surface_norm)
                        if unicodedata.combining(ch) == 0 and ch not in {"\u02c8", "\u02cc"}
                    ),
                )
                for sr in self.stem_map.get(base_surf, []):
                    if sr.pos != par.pos or sr.inflection_class != par.inflection_class:
                        continue
                    lx = source.lexicon.get(sr.lexeme_id)
                    if lx is None:
                        continue
                    for s_aff in sup_rules:
                        merged_f = {**sr.inherent_features, **s_aff.features}
                        inf_ipa, _ = par.inflect(lx, merged_f)
                        acc = resolve_cell_accent(lx, merged_f, par, source.phonology.prosody)
                        if _norm(render_lexeme_surface(source, lx, merged_f, inf_ipa, accent=acc)) == surface_norm:
                            sig = (sr.lexeme_id, sr.concept_id, tuple(sorted(merged_f.items())))
                            if sig not in seen:
                                seen.add(sig)
                                results.append(
                                    CandidateReading(
                                        lexeme_id=sr.lexeme_id,
                                        concept_id=sr.concept_id,
                                        pos=sr.pos,
                                        features=merged_f,
                                        frequency=sr.frequency,
                                    )
                                )
                _ = eng_s

            # Templatic root-and-pattern reverse lookup via consonantal skeleton (E2-4)
            tmp_rules = [a for a in par.affixes if a.position == "template" and a.template_pattern]
            if tmp_rules and self.root_map:
                from strangelang_translate.models.morphosyntax import extract_consonantal_root

                cands_ipa = source.phonology.orthography_to_ipa_candidates(surface_norm, max_candidates=4)
                for p_seq in cands_ipa:
                    c_skel = _norm("".join(extract_consonantal_root(p_seq)))
                    for sr in self.root_map.get(c_skel, []):
                        if sr.pos != par.pos or sr.inflection_class != par.inflection_class:
                            continue
                        lx = source.lexicon.get(sr.lexeme_id)
                        if lx is None:
                            continue
                        for t_aff in tmp_rules:
                            merged_f = {**sr.inherent_features, **t_aff.features}
                            inf_ipa, _ = par.inflect(lx, merged_f)
                            acc = resolve_cell_accent(lx, merged_f, par, source.phonology.prosody)
                            if _norm(render_lexeme_surface(source, lx, merged_f, inf_ipa, accent=acc)) == surface_norm:
                                sig = (sr.lexeme_id, sr.concept_id, tuple(sorted(merged_f.items())))
                                if sig not in seen:
                                    seen.add(sig)
                                    results.append(
                                        CandidateReading(
                                            lexeme_id=sr.lexeme_id,
                                            concept_id=sr.concept_id,
                                            pos=sr.pos,
                                            features=merged_f,
                                            frequency=sr.frequency,
                                        )
                                    )

            # Synchronic stem mutation reversible lookup (N2-10)
            if par.stem_mutations and not results:
                from strangelang_translate.models.stem_mutations import invert_stem_mutation_candidates

                cands_ipa_sm = source.phonology.orthography_to_ipa_candidates(surface_norm, max_candidates=4)
                for p_seq in cands_ipa_sm:
                    for sm in par.stem_mutations:
                        for base_ipa in invert_stem_mutation_candidates(p_seq, sm):
                            base_key = _norm(source.phonology.ipa_to_orthography(base_ipa))
                            for sr in self.stem_map.get(base_key, []):
                                if sr.pos != par.pos or sr.inflection_class != par.inflection_class:
                                    continue
                                lx = source.lexicon.get(sr.lexeme_id)
                                if lx is None:
                                    continue
                                merged_f = {**sr.inherent_features, **sm.features}
                                inf_ipa, _ = par.inflect(lx, merged_f)
                                acc = resolve_cell_accent(lx, merged_f, par, source.phonology.prosody)
                                if _norm(render_lexeme_surface(source, lx, merged_f, inf_ipa, accent=acc)) == surface_norm:
                                    sig = (sr.lexeme_id, sr.concept_id, tuple(sorted(merged_f.items())))
                                    if sig not in seen:
                                        seen.add(sig)
                                        results.append(
                                            CandidateReading(
                                                lexeme_id=sr.lexeme_id,
                                                concept_id=sr.concept_id,
                                                pos=sr.pos,
                                                features=merged_f,
                                                frequency=sr.frequency,
                                            )
                                        )

        return results


class AnalysisResult(BaseModel):
    """Output of ConlangAnalyser including SentenceIR and any unresolved ambiguity prompts."""

    status: Literal["complete", "needs_disambiguation"] = "complete"
    ir: SentenceIR
    unresolved_prompts: list[AmbiguityPrompt] = Field(default_factory=list)
    confidence: float = 1.0


class ConlangAnalyser:
    """Decomposes conlang prose into SentenceIR and flags low-confidence ambiguities."""

    def analyse(
        self,
        text: str,
        source: LanguageState,
        reverse_index: ReverseIndex | None = None,
        manual_tags: dict[str, str] | None = None,
        confidence_threshold: float = 0.75,
        disambiguation_mode: Literal["interactive", "prompt_payload", "auto"] = "auto",
    ) -> AnalysisResult:
        idx = reverse_index or ReverseIndex.build(source)
        tags = manual_tags or {}

        cleaned = text.strip()
        punct = "."
        if cleaned and cleaned[-1] in {".", "?", "!"}:
            punct = cleaned[-1]
            cleaned = cleaned[:-1].strip()
        raw_words = [w for w in re.split(r"\s+", cleaned) if w]
        if not raw_words:
            return AnalysisResult(ir=SentenceIR(raw_text=text, punctuation=punct))

        # 1. Lookup candidate readings per token (with optional greedy multi-word merge)
        unicase = source.phonology.capitalisation == "none"

        def _norm_tok(w_str: str) -> str:
            s = unicodedata.normalize("NFC", w_str)
            return s if unicase else s.lower()

        if any(" " in k for k in idx.surface_map):
            merged_words: list[str] = []
            max_mw = min(5, max(len(k.split()) for k in idx.surface_map if " " in k))
            wi = 0
            while wi < len(raw_words):
                matched_mw = False
                for span_len in range(min(max_mw, len(raw_words) - wi), 1, -1):
                    cand_phrase = " ".join(
                        re.sub(r'^[,;:"()]+|[,;:"()]+$', "", _norm_tok(raw_words[wi + k]))
                        for k in range(span_len)
                    )
                    if cand_phrase in idx.surface_map:
                        merged_words.append(" ".join(raw_words[wi : wi + span_len]))
                        wi += span_len
                        matched_mw = True
                        break
                if not matched_mw:
                    merged_words.append(raw_words[wi])
                    wi += 1
            raw_words = merged_words

        per_tok_cands: list[list[CandidateReading]] = []
        stripped_clitic_feats: dict[int, dict[str, str]] = {}
        incorporated_objs: dict[int, str] = {}
        for wi_tok, w in enumerate(raw_words):
            raw_nfc = unicodedata.normalize("NFC", w)
            if not unicase:
                raw_nfc = raw_nfc.lower()
            w_punct = re.sub(r'^[,;()]+|[,;()]+$', "", raw_nfc)
            cands = idx.lookup_candidates(w_punct, source)
            if not cands:
                w_punct2 = re.sub(r'^[,;:"()]+|[,;:"()]+$', "", raw_nfc)
                if w_punct2 != w_punct:
                    w_punct = w_punct2
                    cands = idx.lookup_candidates(w_punct, source)
            w_clean = w_punct
            if not cands:
                w_no_apos = w_punct.strip("'")
                if w_no_apos != w_punct:
                    cands = idx.lookup_candidates(w_no_apos, source)
                w_clean = w_no_apos
            # Clitic peeling (E2-4)
            if not cands and source.syntax.clitics:
                for cl in source.syntax.clitics:
                    if not cl.ipa:
                        continue
                    cl_orth = _norm_tok(source.phonology.ipa_to_orthography(cl.ipa))
                    sep = "" if cl.orthography_join == "attach" else ("'" if cl.orthography_join == "apostrophe" else ("-" if cl.orthography_join == "hyphen" else " "))
                    if cl.placement in {"proclitic", "phrase_edge_initial"}:
                        pref_cl = f"{cl_orth}{sep}"
                        if w_clean.startswith(pref_cl) and len(w_clean) > len(pref_cl):
                            c_hit = idx.lookup_candidates(w_clean[len(pref_cl) :], source)
                            if c_hit:
                                cands = c_hit
                                stripped_clitic_feats.setdefault(wi_tok, {}).update(cl.features)
                                break
                    elif cl.placement in {"enclitic", "wackernagel_2p", "phrase_edge_final"}:
                        suf_cl = f"{sep}{cl_orth}"
                        if w_clean.endswith(suf_cl) and len(w_clean) > len(suf_cl):
                            c_hit = idx.lookup_candidates(w_clean[: -len(suf_cl)], source)
                            if c_hit:
                                cands = c_hit
                                stripped_clitic_feats.setdefault(wi_tok, {}).update(cl.features)
                                break
                    elif cl.placement in {"endoclitic", "mesoclitic"}:
                        token_mid = f"{sep}{cl_orth}{sep}"
                        if sep and token_mid in w_clean:
                            stripped_w = w_clean.replace(token_mid, "", 1)
                            c_hit = idx.lookup_candidates(stripped_w, source)
                            if c_hit:
                                cands = c_hit
                                stripped_clitic_feats.setdefault(wi_tok, {}).update(cl.features)
                                break
                        elif not sep and cl_orth:
                            idx_m = w_clean.find(cl_orth, 1)
                            while idx_m != -1 and idx_m + len(cl_orth) < len(w_clean):
                                stripped_w = w_clean[:idx_m] + w_clean[idx_m + len(cl_orth) :]
                                c_hit = idx.lookup_candidates(stripped_w, source)
                                if c_hit:
                                    cands = c_hit
                                    stripped_clitic_feats.setdefault(wi_tok, {}).update(cl.features)
                                    break
                                idx_m = w_clean.find(cl_orth, idx_m + 1)
                            if cands:
                                break
            # Suffixaufnahme outer-case peeling (E3-2): strip stacked outer case after Gen suffix
            if not cands and source.syntax.suffixaufnahme:
                n_par = source.get_paradigm("NOUN", "default")
                if n_par is not None:
                    outer_sufs = [
                        (
                            _norm_tok(source.phonology.ipa_to_orthography(a.ipa)),
                            a.features.get("Case", ""),
                        )
                        for a in n_par.affixes
                        if a.position == "suffix" and a.ipa and a.features.get("Case") not in {None, "", "Nom", "Abs", "Gen"}
                    ]
                    for o_suf, _ in sorted(outer_sufs, key=lambda x: len(x[0]), reverse=True):
                        if o_suf and w_clean.endswith(o_suf) and len(w_clean) > len(o_suf) + 1:
                            inner_cands = idx.lookup_candidates(w_clean[: -len(o_suf)], source)
                            if any(c.features.get("Case") == "Gen" for c in inner_cands):
                                cands = [c for c in inner_cands if c.features.get("Case") == "Gen"]
                                break
            # Bounded noun incorporation peeling (E2-4)
            if not cands and source.syntax.noun_incorporation != "none" and idx.stem_map:
                for cut_i in range(2, max(2, len(w_clean) - 1)):
                    left_s = w_clean[:cut_i]
                    right_s = w_clean[cut_i:]
                    n_hits = [s for s in idx.stem_map.get(left_s, []) if s.pos == "NOUN"]
                    if not n_hits:
                        continue
                    v_hits = [c for c in idx.lookup_candidates(right_s, source) if c.pos == "VERB"]
                    if v_hits:
                        cands = v_hits
                        incorporated_objs[wi_tok] = n_hits[0].concept_id
                        break
            if not cands:
                # Productive affix-stripping fallback for unknown/OOV loanwords (suffix, prefix & infix — B1-26)
                aff_matches: list[tuple[int, str, UniversalPOS, dict[str, str]]] = []
                for suf, s_pos, s_feats in idx.suffix_table:
                    if w_clean.endswith(suf) and len(w_clean) > len(suf) + 1:
                        aff_matches.append((len(suf), w_clean[: -len(suf)], s_pos, s_feats))
                for pref, p_pos, p_feats in idx.prefix_table:
                    if w_clean.startswith(pref) and len(w_clean) > len(pref) + 1:
                        aff_matches.append((len(pref), w_clean[len(pref) :], p_pos, p_feats))
                for inf, i_pos, i_feats in idx.infix_table:
                    pos_idx = w_clean.find(inf, 1)
                    if pos_idx != -1 and pos_idx + len(inf) < len(w_clean) and len(w_clean) > len(inf) + 1:
                        stem_inf = w_clean[:pos_idx] + w_clean[pos_idx + len(inf) :]
                        aff_matches.append((len(inf), stem_inf, i_pos, i_feats))
                if aff_matches:
                    max_len = max(m[0] for m in aff_matches)
                    for a_len, stem, a_pos, a_feats in aff_matches:
                        if a_len == max_len:
                            cands.append(
                                CandidateReading(
                                    lexeme_id=f"oov_{stem}",
                                    concept_id=f"{stem}|{a_pos}",
                                    pos=a_pos,
                                    features=dict(a_feats),
                                    frequency=3.0,
                                )
                            )
                if not cands:
                    cands.append(
                        CandidateReading(
                            lexeme_id=f"oov_{w_clean}",
                            concept_id=f"{w_clean}|NOUN",
                            pos="NOUN",
                            features={},
                            frequency=3.0,
                        )
                    )
            per_tok_cands.append(cands)

        # 2. Separate analytic particles (Definiteness, Polarity=Neg, Tense=Fut, Role=*) from content words
        verb_idx: int | None = None
        best_verb_score = -1.0
        for i, cands in enumerate(per_tok_cands):
            for c in cands:
                if c.pos == "VERB" and (
                    not c.is_analytic_marker
                    or c.is_analytic_marker.startswith(("Posture=", "Exist="))
                ):
                    v_score = c.frequency + (1.0 if len(cands) == 1 else 0.0)
                    if v_score > best_verb_score:
                        best_verb_score = v_score
                        verb_idx = i
        has_overt_verb = any(
            c.pos == "VERB"
            and (not c.is_analytic_marker or c.is_analytic_marker.startswith(("Posture=", "Exist=")))
            for cands in per_tok_cands
            for c in cands
        )
        virtual_copula = (
            not has_overt_verb
            and source.syntax.copula_strategy in {"zero_present", "zero_all"}
            and len(raw_words) >= 2
        )
        if verb_idx is None:
            verb_idx = len(raw_words) - 1 if source.syntax.clause_order.endswith("V") else 0

        absorbed: set[int] = set()
        verb_extra_feats: dict[str, str] = {}
        np_extra_feats: dict[int, dict[str, str]] = {}
        np_roles: dict[int, str] = {}

        for i, cands in enumerate(per_tok_cands):
            marker_cands = [c for c in cands if c.is_analytic_marker]
            if i == verb_idx:
                for mc in marker_cands:
                    if mc.is_analytic_marker == "Exist=Pos":
                        verb_extra_feats["Exist"] = "Pos"
                    elif mc.is_analytic_marker == "Exist=Neg":
                        verb_extra_feats["Exist"] = "Neg"
                        verb_extra_feats["Polarity"] = "Neg"
                continue
            if not marker_cands:
                # Standalone adpositions (e.g. on|ADP, at|ADP) attach to adjacent NP even when not mapped to Role=*
                adp_cand = next((c for c in cands if c.pos == "ADP"), None)
                if adp_cand is not None and not any(c.pos in {"NOUN", "VERB", "ADJ"} for c in cands):
                    step_r = 1 if source.syntax.adposition_order == "preposition" else -1
                    target_n = i + step_r
                    while 0 <= target_n < len(raw_words) and target_n in absorbed:
                        target_n += step_r
                    if 0 <= target_n < len(raw_words):
                        adp_lem = adp_cand.concept_id.split("|", 1)[0].lower()
                        np_roles[target_n] = "Location"
                        if adp_lem in {"in", "at", "on", "to", "for", "from", "with", "of", "than"}:
                            np_extra_feats.setdefault(target_n, {})["Prep"] = adp_lem
                        absorbed.add(i)
                continue
            # Prefer dedicated grammar markers in their canonical slots even if a content homophone exists
            mk_cand = marker_cands[0]
            mk = mk_cand.is_analytic_marker or ""
            _is_slot_grammar = mk.startswith((
                "Polarity=", "Role=", "Definiteness=", "Poss=", "PossClf=", "Discourse=", "InfoStruct=", "Specificity="
            ))
            if len(cands) > len(marker_cands) and any(c.pos in {"NOUN", "VERB"} for c in cands) and not _is_slot_grammar:
                continue
            if mk.startswith("Polarity="):
                verb_extra_feats["Polarity"] = mk.split("=", 1)[1]
                absorbed.add(i)
            elif mk.startswith("Tense="):
                verb_extra_feats["Tense"] = mk.split("=", 1)[1]
                absorbed.add(i)
            elif mk.startswith("Aspect="):
                verb_extra_feats["Aspect"] = mk.split("=", 1)[1]
                absorbed.add(i)
            elif mk.startswith("Mood="):
                verb_extra_feats["Mood"] = mk.split("=", 1)[1]
                absorbed.add(i)
            elif mk.startswith("Voice="):
                verb_extra_feats["Voice"] = mk.split("=", 1)[1]
                absorbed.add(i)
            elif mk.startswith("Evident="):
                verb_extra_feats["Evident"] = mk.split("=", 1)[1]
                absorbed.add(i)
            elif mk.startswith("Mirative="):
                verb_extra_feats["Mirative"] = mk.split("=", 1)[1]
                absorbed.add(i)
            elif mk.startswith("Polite="):
                verb_extra_feats["Polite"] = mk.split("=", 1)[1]
                absorbed.add(i)
            elif mk.startswith("SwitchRef="):
                verb_extra_feats["SwitchRef"] = mk.split("=", 1)[1]
                absorbed.add(i)
            elif mk.startswith("AssocMot="):
                verb_extra_feats["AssocMot"] = mk.split("=", 1)[1]
                absorbed.add(i)
            elif mk.startswith("SpeakerGender="):
                verb_extra_feats["SpeakerGender"] = mk.split("=", 1)[1]
                absorbed.add(i)
            elif mk.startswith("Register="):
                verb_extra_feats["Register"] = mk.split("=", 1)[1]
                absorbed.add(i)
            elif mk.startswith("Obviative="):
                step_obv = 1 if source.syntax.det_noun_order == "det_noun" else -1
                tn_obv = i + step_obv
                if 0 <= tn_obv < len(raw_words):
                    np_extra_feats.setdefault(tn_obv, {})["Obviative"] = mk.split("=", 1)[1]
                    absorbed.add(i)
            elif mk.startswith("Deixis="):
                step_dx = 1 if source.syntax.det_noun_order == "det_noun" else -1
                tn_dx = i + step_dx
                if 0 <= tn_dx < len(raw_words):
                    np_extra_feats.setdefault(tn_dx, {})["Deixis"] = mk.split("=", 1)[1]
                    absorbed.add(i)
            elif mk.startswith("Discourse="):
                verb_extra_feats["Discourse"] = mk.split("=", 1)[1]
                absorbed.add(i)
            elif mk.startswith("Clf="):
                absorbed.add(i)
            elif mk.startswith("Specificity="):
                step_sp = 1 if source.syntax.det_noun_order == "det_noun" else -1
                tn_sp = i + step_sp
                if 0 <= tn_sp < len(raw_words):
                    np_extra_feats.setdefault(tn_sp, {})["Specificity"] = mk.split("=", 1)[1]
                    absorbed.add(i)
            elif mk.startswith("InfoStruct="):
                step_is = 1 if source.syntax.adposition_order == "preposition" else -1
                tn_is = i + step_is
                if 0 <= tn_is < len(raw_words):
                    np_extra_feats.setdefault(tn_is, {})["InfoStruct"] = mk.split("=", 1)[1]
                    absorbed.add(i)
            elif mk == "Exist=Pos":
                verb_extra_feats["Exist"] = "Pos"
            elif mk == "Exist=Neg":
                verb_extra_feats["Exist"] = "Neg"
                verb_extra_feats["Polarity"] = "Neg"
            elif mk.startswith("Degree="):
                for step in (1, -1):
                    tn = i + step
                    if 0 <= tn < len(raw_words) and any(c.pos in {"ADJ", "ADV"} for c in per_tok_cands[tn]):
                        np_extra_feats.setdefault(tn, {})["Degree"] = mk.split("=", 1)[1]
                        absorbed.add(i)
                        break
            elif mk.startswith("Definiteness="):
                step = 1 if source.syntax.det_noun_order == "det_noun" else -1
                target_n = i + step
                while 0 <= target_n < len(raw_words) and any(
                    c.pos == "ADJ" for c in per_tok_cands[target_n]
                ) and not any(c.pos in {"NOUN", "PROPN"} for c in per_tok_cands[target_n]):
                    target_n += step
                if 0 <= target_n < len(raw_words):
                    np_extra_feats.setdefault(target_n, {})["Definiteness"] = mk.split("=", 1)[1]
                    absorbed.add(i)
            elif mk.startswith("PossClf=") or mk == "Poss=Al":
                mk_feats = marker_cands[0].features
                if "PossPerson" in mk_feats:
                    target_n = i + 1 if source.syntax.genitive_order == "possessor_possessed" else i - 1
                    if 0 <= target_n < len(raw_words):
                        tf = np_extra_feats.setdefault(target_n, {})
                        for pk in ("PossPerson", "PossNumber", "PossClusivity"):
                            if pk in mk_feats:
                                tf[pk] = mk_feats[pk]
                        absorbed.add(i)
                else:
                    poss_n = i - 1 if source.syntax.genitive_order == "possessor_possessed" else i + 1
                    if 0 <= poss_n < len(raw_words):
                        np_roles[poss_n] = "Possessor"
                        absorbed.add(i)
            elif mk.startswith("Role="):
                step_r = 1 if source.syntax.adposition_order == "preposition" else -1
                target_n = i + step_r
                while 0 <= target_n < len(raw_words) and target_n in absorbed:
                    target_n += step_r
                if 0 <= target_n < len(raw_words):
                    np_roles[target_n] = mk.split("=", 1)[1]
                    # Preserve specific preposition lemma (in/at/on/...) when available (B1-23)
                    adp_cid = mk_cand.concept_id
                    if adp_cid.endswith("|ADP"):
                        adp_lemma = adp_cid.split("|", 1)[0]
                        if adp_lemma in {"in", "at", "on", "to", "for", "from", "with", "of", "than"}:
                            np_extra_feats.setdefault(target_n, {})["Prep"] = adp_lemma
                    absorbed.add(i)

        # 3. Score readings on kept content tokens & detect homophone ambiguities
        prompts: list[AmbiguityPrompt] = []
        chosen_readings: dict[int, CandidateReading] = {}
        min_conf = 1.0

        for i in range(len(raw_words)):
            if i in absorbed:
                continue
            cands = per_tok_cands[i]
            expected_pos: str | None = "VERB" if i == verb_idx else None

            scored: list[tuple[CandidateReading, float]] = []
            for c in cands:
                s = c.frequency * 0.8
                if expected_pos == "VERB" and c.pos == "VERB":
                    s += 3.5
                elif expected_pos is None and c.pos in {"NOUN", "PROPN", "PRON"}:
                    s += 1.8
                elif expected_pos is None and c.pos == "ADJ":
                    has_adj_noun = any(
                        0 <= j < len(per_tok_cands) and j not in absorbed and any(nc.pos == "NOUN" for nc in per_tok_cands[j])
                        for j in (i - 1, i + 1)
                    )
                    s += 2.0 if has_adj_noun else 0.3
                if expected_pos is None and c.features.get("Case") == "Gen" and i not in np_roles:
                    # Prefer Genitive case reading when adjacent to a head NOUN in genitive_order position
                    adj_j = i + 1 if source.syntax.genitive_order == "possessor_possessed" else i - 1
                    if 0 <= adj_j < len(per_tok_cands) and adj_j not in absorbed and any(
                        nc.pos in {"NOUN", "PROPN"} for nc in per_tok_cands[adj_j]
                    ):
                        s += 2.2
                scored.append((c, s))

            by_concept: dict[str, tuple[CandidateReading, float]] = {}
            for c, s in scored:
                prev = by_concept.get(c.concept_id)
                # Prefer syntactic Case=Gen reading cleanly over homophonous Acc when adjacent noun favors Gen
                if prev is None or s > prev[1]:
                    by_concept[c.concept_id] = (c, s)

            ranked = sorted(by_concept.values(), key=lambda x: x[1], reverse=True)
            if len(ranked) == 1:
                chosen_readings[i] = ranked[0][0]
                continue

            max_s = ranked[0][1]
            exps = [math.exp(s - max_s) for _, s in ranked]
            total_exp = sum(exps)
            probs = [e / total_exp for e in exps]

            top_prob = probs[0]
            second_prob = probs[1] if len(probs) > 1 else 0.0
            min_conf = min(min_conf, top_prob)

            prompt_id = f"tok_{i}:homophone"
            if prompt_id in tags:
                selected_opt = tags[prompt_id]
                matched_r = next(
                    (c for c, _ in ranked if f"lexeme:{c.lexeme_id}:{c.concept_id}" == selected_opt or c.concept_id == selected_opt),
                    ranked[0][0],
                )
                chosen_readings[i] = matched_r
            else:
                chosen_readings[i] = ranked[0][0]
                if top_prob < confidence_threshold or (top_prob - second_prob) < 0.15:
                    opts = [
                        AmbiguityOption(
                            option_id=f"lexeme:{c.lexeme_id}:{c.concept_id}",
                            label=f"{c.concept_id.split('|')[0]} ({c.pos})",
                            detail=f"Surface '{raw_words[i]}' -> /{c.concept_id}/ (Zipf {c.frequency:.1f})",
                            confidence=round(p, 3),
                            concept_override=c.concept_id,
                            lexeme_override=c.lexeme_id,
                        )
                        for (c, _), p in zip(ranked, probs)
                    ]
                    prompts.append(
                        AmbiguityPrompt(
                            prompt_id=prompt_id,
                            kind="lexical_homophone",
                            token_index=i,
                            source_span=raw_words[i],
                            context_sentence=text,
                            question=f"Ambiguous homophone '{raw_words[i]}' in '{source.metadata.name}'. Which meaning is intended?",
                            options=opts,
                            recommended_option_id=opts[0].option_id,
                        )
                    )

        # 4. Build TokenIRs and resolve nsubj / obj / adj / nummod / poss / det / obl / recursive clauses
        kept_indices = [i for i in range(len(raw_words)) if i not in absorbed]
        orig_to_new = {orig: new_i for new_i, orig in enumerate(kept_indices)}
        new_root = orig_to_new.get(verb_idx, 0)

        # Identify secondary clause verb heads for multi-clause recursion (E1-6)
        extra_verb_indices = [
            i for i in kept_indices if i != verb_idx and chosen_readings[i].pos == "VERB"
        ]
        all_clause_verbs = sorted([verb_idx, *extra_verb_indices])

        def _owning_verb(pos_i: int) -> int:
            if not extra_verb_indices:
                return verb_idx
            # Pick nearest preceding clause verb when separated by CCONJ/SCONJ, else closest clause verb
            prev_vs = [v for v in all_clause_verbs if v < pos_i]
            next_vs = [v for v in all_clause_verbs if v > pos_i]
            for v in prev_vs:
                if any(
                    chosen_readings[k].pos in {"CCONJ", "SCONJ"}
                    for k in kept_indices
                    if v < k < pos_i
                ):
                    return prev_vs[-1]
            if prev_vs and next_vs:
                return prev_vs[-1] if (pos_i - prev_vs[-1]) <= (next_vs[0] - pos_i) else next_vs[0]
            return prev_vs[-1] if prev_vs else (next_vs[0] if next_vs else verb_idx)

        core_args: list[int] = []
        obl_args: list[int] = []
        adj_indices: list[int] = []
        num_indices: list[int] = []
        poss_indices: list[int] = []
        det_indices: list[int] = []
        for orig in kept_indices:
            if orig == verb_idx or orig in extra_verb_indices:
                continue
            r = chosen_readings[orig]
            if np_roles.get(orig) == "Standard":
                obl_args.append(orig)
            elif np_roles.get(orig) == "Possessor" or r.features.get("Case") == "Gen":
                poss_indices.append(orig)
            elif orig in np_roles or r.features.get("Case") in {"Dat", "Loc", "Abl", "Ins"}:
                obl_args.append(orig)
            elif r.pos == "DET":
                det_indices.append(orig)
            elif r.pos == "NUM":
                num_indices.append(orig)
            elif r.pos in {"NOUN", "PRON", "PROPN"}:
                core_args.append(orig)
            elif r.pos == "ADJ":
                adj_indices.append(orig)

        def _is_anaphor(idx_i: int) -> bool:
            rd = chosen_readings[idx_i]
            return (
                rd.concept_id in {"self|PRON", "each_other|PRON"}
                or rd.features.get("Reflex") == "Yes"
                or rd.features.get("Recip") == "Yes"
            )

        # Head-/zero-marked & construct-state overt nominal possessor attachment (N1-1, N2-5)
        direct_poss_host: dict[int, int] = {}
        if source.syntax.possession_locus in {"head", "zero"} or source.syntax.alienability_distinction or source.syntax.construct_state:
            to_move_poss: list[tuple[int, int]] = []
            already_moved: set[int] = set()
            for idx_pos, h_i in enumerate(core_args):
                h_rd = chosen_readings[h_i]
                if h_rd.pos not in {"NOUN", "PROPN"}:
                    continue
                h_has_poss3 = (
                    h_rd.features.get("PossPerson") == "3"
                    or np_extra_feats.get(h_i, {}).get("PossPerson") == "3"
                )
                h_is_const = (
                    h_rd.features.get("State") == "Const"
                    or np_extra_feats.get(h_i, {}).get("State") == "Const"
                )
                if not h_has_poss3 and not h_is_const and source.syntax.possession_locus != "zero":
                    continue
                step_p = -1 if source.syntax.genitive_order == "possessor_possessed" else 1
                p_i = h_i + step_p
                while 0 <= p_i < len(raw_words) and p_i in absorbed:
                    p_i += step_p
                if p_i not in core_args or p_i in already_moved or p_i in poss_indices:
                    continue
                if _is_anaphor(p_i):
                    continue
                p_case = chosen_readings[p_i].features.get("Case")
                if p_case not in {None, "Nom", "Abs"}:
                    continue
                if len(core_args) >= 3 or not has_overt_verb or h_is_const:
                    to_move_poss.append((p_i, h_i))
                    already_moved.add(p_i)
                elif (
                    len(core_args) == 2
                    and h_has_poss3
                    and ((p_i < verb_idx and h_i < verb_idx) or (p_i > verb_idx and h_i > verb_idx))
                    and h_rd.features.get("Case") not in {"Acc", "Pat"}
                ):
                    to_move_poss.append((p_i, h_i))
                    already_moved.add(p_i)
            if to_move_poss:
                moved_set = {p_i for p_i, _ in to_move_poss}
                core_args = [ci for ci in core_args if ci not in moved_set]
                for p_i, h_i in to_move_poss:
                    poss_indices.append(p_i)
                    direct_poss_host[p_i] = h_i

        nsubj_orig: int | None = None
        obj_orig: int | None = None

        nom_cands = [i for i in core_args if chosen_readings[i].features.get("Case") in {"Nom", "Erg", "Agt", "Intr"}]
        acc_cands = [i for i in core_args if chosen_readings[i].features.get("Case") in {"Acc", "Abs", "Pat"}]

        if nom_cands and acc_cands and nom_cands[0] != acc_cands[0]:
            nsubj_orig = nom_cands[0]
            obj_orig = acc_cands[0]
        elif len(core_args) == 1:
            c0 = core_args[0]
            if chosen_readings[c0].features.get("Case") == "Acc" or _is_anaphor(c0):
                obj_orig = c0
            else:
                nsubj_orig = c0
        elif len(core_args) >= 2:
            c0, c1 = core_args[0], core_args[1]
            c0_ana = _is_anaphor(c0)
            c1_ana = _is_anaphor(c1)
            if c0_ana != c1_ana:
                obj_orig = c0 if c0_ana else c1
                nsubj_orig = c1 if c0_ana else c0
            else:
                c0_case = chosen_readings[c0].features.get("Case")
                c1_case = chosen_readings[c1].features.get("Case")
                if c0_case == c1_case and c0_case is not None and "clause:syncretism" not in tags:
                    v_num = chosen_readings[verb_idx].features.get("Number")
                    n0_num = chosen_readings[c0].features.get("Number")
                    n1_num = chosen_readings[c1].features.get("Number")
                    agreement_ties = (v_num == n0_num) == (v_num == n1_num)
                    if agreement_ties and len(core_args) == 2 and c0_case == "Nom":
                        s_before_o = (
                            source.syntax.clause_order.index("S") < source.syntax.clause_order.index("O")
                            if ("S" in source.syntax.clause_order and "O" in source.syntax.clause_order)
                            else True
                        )
                        opt_a = AmbiguityOption(
                            option_id="order=S_first",
                            label=f"'{raw_words[c0]}' is Subject, '{raw_words[c1]}' is Object",
                            detail=f"Case syncretism ({c0_case} == {c1_case}) with standard {source.syntax.clause_order} order.",
                            confidence=0.65 if s_before_o else 0.35,
                        )
                        opt_b = AmbiguityOption(
                            option_id="order=O_first",
                            label=f"'{raw_words[c1]}' is Subject, '{raw_words[c0]}' is Object",
                            detail="Topicalised / inverted constituent order.",
                            confidence=0.35 if s_before_o else 0.65,
                        )
                        if disambiguation_mode != "auto":
                            prompts.append(
                                AmbiguityPrompt(
                                    prompt_id="clause:syncretism",
                                    kind="morphosyntactic_syncretism",
                                    token_index=c0,
                                    source_span=f"{raw_words[c0]} ... {raw_words[c1]}",
                                    context_sentence=text,
                                    question=f"Due to case syncretism, which argument is the subject in '{text}'?",
                                    options=[opt_a, opt_b] if s_before_o else [opt_b, opt_a],
                                    recommended_option_id=opt_a.option_id if s_before_o else opt_b.option_id,
                                )
                            )
                syn_tag = tags.get("clause:syncretism")
                s_before_o = (
                    source.syntax.clause_order.index("S") < source.syntax.clause_order.index("O")
                    if ("S" in source.syntax.clause_order and "O" in source.syntax.clause_order)
                    else True
                )
                if syn_tag == "order=O_first" or (syn_tag is None and not s_before_o):
                    obj_orig, nsubj_orig = c0, c1
                else:
                    nsubj_orig, obj_orig = c0, c1

        def _find_host_noun(orig: int, prefer_before: bool) -> int:
            if prefer_before:
                cands = [k for k in core_args + obl_args if k < orig]
                if cands:
                    return cands[-1]
            cands_after = [k for k in core_args + obl_args if k > orig]
            if cands_after:
                return cands_after[0]
            cands_before = [k for k in core_args + obl_args if k < orig]
            return cands_before[-1] if cands_before else verb_idx

        # Map secondary verbs to clause dep_rel (conj / ccomp / advcl / acl:relcl) (E1-6)
        extra_verb_attach: dict[int, tuple[int, str]] = {}
        marker_attach: dict[int, tuple[int, str]] = {}
        for ev_idx in extra_verb_indices:
            preceding = [k for k in kept_indices if k < ev_idx]
            prev_cc = next(
                (k for k in reversed(preceding) if chosen_readings[k].pos == "CCONJ" and k >= (verb_idx if verb_idx < ev_idx else 0)),
                None,
            )
            prev_sc = next(
                (
                    k
                    for k in reversed(preceding)
                    if (
                        chosen_readings[k].pos == "SCONJ"
                        or chosen_readings[k].concept_id.split("|", 1)[0].lower() in {"that", "when", "if", "because"}
                    )
                    and k >= (verb_idx if verb_idx < ev_idx else 0)
                ),
                None,
            )
            prev_rel = next(
                (k for k in reversed(preceding) if chosen_readings[k].features.get("PronType") == "Rel"),
                None,
            )
            if prev_sc is not None and (prev_cc is None or prev_sc > prev_cc):
                sc_lem = chosen_readings[prev_sc].concept_id.split("|", 1)[0].lower()
                rel_kind = "ccomp" if sc_lem == "that" else "advcl"
                extra_verb_attach[ev_idx] = (verb_idx, rel_kind)
                marker_attach[prev_sc] = (ev_idx, "mark")
            elif chosen_readings[ev_idx].features.get("VerbForm") == "Conv":
                extra_verb_attach[ev_idx] = (verb_idx, "advcl")
            elif prev_cc is not None:
                extra_verb_attach[ev_idx] = (verb_idx, "conj")
                marker_attach[prev_cc] = (ev_idx, "cc")
            elif prev_rel is not None:
                host_n = max((n for n in core_args + obl_args if n < prev_rel), default=verb_idx)
                extra_verb_attach[ev_idx] = (host_n, "acl:relcl")
            else:
                host_n = max((n for n in core_args + obl_args if n < ev_idx), default=None)
                if host_n is not None:
                    extra_verb_attach[ev_idx] = (host_n, "acl:relcl")
                else:
                    extra_verb_attach[ev_idx] = (verb_idx, "ccomp")

        ir_tokens: list[TokenIR] = []
        for orig in kept_indices:
            new_id = orig_to_new[orig]
            r = chosen_readings[orig]
            feats = dict(r.features)
            feats.update(stripped_clitic_feats.get(orig, {}))
            feats.update(np_extra_feats.get(orig, {}))
            if r.concept_id == "each_other|PRON":
                feats.setdefault("Recip", "Yes")
            elif r.concept_id == "self|PRON":
                feats.setdefault("Reflex", "Yes")
            if orig == verb_idx:
                feats.update(verb_extra_feats)
                head_id = -1
                dep_rel = "root"
            elif orig in extra_verb_attach:
                h_orig, d_rel = extra_verb_attach[orig]
                head_id = orig_to_new.get(h_orig, new_root)
                dep_rel = d_rel
            elif orig in marker_attach:
                h_orig, d_rel = marker_attach[orig]
                head_id = orig_to_new.get(h_orig, new_root)
                dep_rel = d_rel
            elif orig == nsubj_orig:
                head_id = orig_to_new.get(_owning_verb(orig), new_root) if extra_verb_indices else new_root
                dep_rel = "nsubj"
            elif orig == obj_orig:
                head_id = orig_to_new.get(_owning_verb(orig), new_root) if extra_verb_indices else new_root
                dep_rel = "obj"
            elif orig in poss_indices:
                if orig in direct_poss_host:
                    host_orig = direct_poss_host[orig]
                else:
                    prefer_before = (
                        np_roles.get(orig) == "Possessor"
                        and source.syntax.adposition_order == "preposition"
                    ) or (source.syntax.genitive_order == "possessed_possessor")
                    host_orig = _find_host_noun(orig, prefer_before=prefer_before)
                head_id = orig_to_new.get(host_orig, new_root)
                dep_rel = "nmod:poss" if host_orig != verb_idx else "obl"
            elif orig in obl_args or feats.get("Case") in {
                "Dat", "Loc", "Abl", "Ins", "Voc", "All", "Ben", "Com", "Part", "Ess", "Perl",
                "Ine", "Ill", "Ela", "Sup", "Subl", "Del", "Ade", "Appr", "Term", "Ori",
                "Abe", "Prop", "Trans", "Equ", "Sim", "Caus", "Purp", "Mal", "Avrs",
            }:
                if np_roles.get(orig) == "Standard":
                    adj_cand = next(
                        (a for a in reversed(adj_indices) if a < orig),
                        adj_indices[0] if adj_indices else None,
                    )
                    head_id = orig_to_new.get(adj_cand, new_root) if adj_cand is not None else new_root
                    dep_rel = "obl:cmp"
                else:
                    head_id = orig_to_new.get(_owning_verb(orig), new_root) if extra_verb_indices else new_root
                    if feats.get("Case") == "Voc":
                        dep_rel = "vocative"
                    elif feats.get("Case") in {"Dat", "Ben"} or np_roles.get(orig) in {"Recipient", "Beneficiary"}:
                        dep_rel = "iobj"
                    else:
                        dep_rel = "obl"
            elif orig in num_indices:
                host_orig = _find_host_noun(
                    orig, prefer_before=(source.syntax.num_noun_order == "noun_num")
                )
                head_id = orig_to_new.get(host_orig, new_root)
                dep_rel = "nummod" if host_orig != verb_idx else "obl"
            elif orig in adj_indices:
                step_a = 1 if source.syntax.adj_noun_order == "adj_noun" else -1
                target_noun = orig + step_a
                while 0 <= target_noun < len(raw_words) and target_noun in absorbed:
                    target_noun += step_a
                if target_noun in core_args or target_noun in obl_args or target_noun in poss_indices:
                    head_id = orig_to_new.get(target_noun, new_root)
                    dep_rel = "amod"
                else:
                    head_id = new_root
                    dep_rel = "acomp"
            elif orig in det_indices:
                host_orig = _find_host_noun(
                    orig, prefer_before=(source.syntax.det_noun_order == "noun_det")
                )
                head_id = orig_to_new.get(host_orig, new_root)
                dep_rel = "det" if host_orig != verb_idx else "obl"
            else:
                head_id = orig_to_new.get(_owning_verb(orig), new_root) if extra_verb_indices else new_root
                if r.pos == "AUX":
                    dep_rel = "aux"
                elif r.pos == "ADV":
                    dep_rel = "advmod"
                else:
                    dep_rel = "obl"

            case_to_role = {
                "Dat": "Recipient",
                "Ben": "Beneficiary",
                "Loc": "Location",
                "Ine": "Location",
                "Sup": "Location",
                "Ade": "Location",
                "Appr": "Location",
                "All": "Goal",
                "Ill": "Goal",
                "Subl": "Goal",
                "Ori": "Goal",
                "Abl": "Source",
                "Ela": "Source",
                "Del": "Source",
                "Perl": "Path",
                "Term": "Terminative",
                "Ins": "Instrument",
                "Com": "Comitative",
                "Prop": "Proprietive",
                "Abe": "Abessive",
                "Avrs": "Aversive",
                "Gen": "Possessor",
                "Part": "Partitive",
                "Ess": "Essive",
                "Trans": "Translative",
                "Equ": "Equative",
                "Sim": "Equative",
                "Caus": "Causal",
                "Purp": "Purposive",
                "Mal": "Malefactive",
                "Voc": "Vocative",
            }
            sem_role = np_roles.get(orig) or case_to_role.get(feats.get("Case", ""))
            ir_tokens.append(
                TokenIR(
                    token_id=new_id,
                    head_id=head_id,
                    dep_rel=dep_rel,
                    concept_id=r.concept_id,
                    pos=r.pos,
                    features=feats,
                    semantic_role=sem_role,
                    source_span=raw_words[orig],
                )
            )

        # Emit incorporated object TokenIRs (E2-4)
        for v_orig, obj_cid in incorporated_objs.items():
            v_new = orig_to_new.get(v_orig, new_root)
            inc_id = len(ir_tokens)
            ir_tokens.append(
                TokenIR(
                    token_id=inc_id,
                    head_id=v_new,
                    dep_rel="obj",
                    concept_id=obj_cid,
                    pos="NOUN",
                    features={"Number": "Sing"},
                    source_span=raw_words[v_orig],
                )
            )

        # Normalise Exist=Pos/Exist=Neg verb tokens to be|VERB & tag applicative roles (N2-3, N2-9)
        _appl_role_map = {
            "ApplBen": "Beneficiary",
            "ApplIns": "Instrument",
            "ApplLoc": "Location",
            "ApplCom": "Comitative",
            "ApplMal": "Malefactive",
        }
        root_tok_ref = next((tk for tk in ir_tokens if tk.token_id == new_root), None)
        if root_tok_ref is not None:
            if root_tok_ref.features.get("Exist") in {"Pos", "Neg"}:
                root_tok_ref.concept_id = "be|VERB"
            appl_role = _appl_role_map.get(root_tok_ref.features.get("Voice", ""))
            if appl_role:
                unmarked_obl = next(
                    (
                        tk
                        for tk in ir_tokens
                        if tk.head_id == new_root
                        and tk.dep_rel == "obl"
                        and not tk.semantic_role
                        and tk.pos in {"NOUN", "PRON", "PROPN"}
                    ),
                    None,
                )
                if unmarked_obl is not None:
                    unmarked_obl.semantic_role = appl_role
                else:
                    for tk in ir_tokens:
                        if tk.head_id == new_root and tk.dep_rel == "obj" and not tk.semantic_role:
                            tk.dep_rel = "obl"
                            tk.semantic_role = appl_role
                            break

        # Reconstruct pronominal nmod:poss from head-marking PossPerson/PossNumber affixes (N1-1)
        _poss_pron_by_pn = {
            ("1", "Sing"): "i|PRON",
            ("2", "Sing"): "you|PRON",
            ("2", "Plur"): "you|PRON",
            ("2", "Dual"): "you|PRON",
            ("3", "Sing"): "he|PRON",
            ("1", "Plur"): "we|PRON",
            ("1", "Dual"): "we|PRON",
            ("3", "Plur"): "they|PRON",
            ("3", "Dual"): "they|PRON",
        }
        for tk in list(ir_tokens):
            if "PossPerson" not in tk.features:
                continue
            if any(c.head_id == tk.token_id and c.dep_rel == "nmod:poss" for c in ir_tokens):
                continue
            p_pers = tk.features["PossPerson"]
            p_num = tk.features.get("PossNumber", "Sing")
            p_cid = _poss_pron_by_pn.get((p_pers, p_num))
            if p_cid is None:
                p_cid = (
                    "we|PRON" if p_pers == "1"
                    else ("you|PRON" if p_pers == "2" else "they|PRON")
                )
            p_feats = {"Person": p_pers, "Number": p_num, "Case": "Gen"}
            if "PossClusivity" in tk.features:
                p_feats["Clusivity"] = tk.features["PossClusivity"]
            ir_tokens.append(
                TokenIR(
                    token_id=len(ir_tokens),
                    head_id=tk.token_id,
                    dep_rel="nmod:poss",
                    concept_id=p_cid,
                    pos="PRON",
                    features=p_feats,
                    semantic_role="Possessor",
                    source_span="",
                )
            )

        # Synthesise virtual copula root for zero-copula nominal/adjectival clauses (E2-6)
        if virtual_copula and len(ir_tokens) >= 2:
            cop_id = len(ir_tokens)
            subj_tk = ir_tokens[0]
            pred_tk = ir_tokens[1]
            subj_tk.head_id = cop_id
            subj_tk.dep_rel = "nsubj"
            pred_tk.head_id = cop_id
            pred_tk.dep_rel = "acomp" if pred_tk.pos == "ADJ" else "attr"
            ir_tokens.append(
                TokenIR(
                    token_id=cop_id,
                    head_id=-1,
                    dep_rel="root",
                    concept_id="be|VERB",
                    pos="VERB",
                    features={"Tense": "Pres", "Person": subj_tk.features.get("Person", "3"), "Number": subj_tk.features.get("Number", "Sing")},
                    source_span="",
                )
            )
            new_root = cop_id

        _wh_words = {"who", "what", "where", "when", "why", "how", "which", "whom", "whose"}
        root_ir = next((tk for tk in ir_tokens if tk.token_id == new_root), None)
        has_wh_tok = any(
            tk.features.get("PronType") == "Int"
            or tk.concept_id.split("|", 1)[0].lower() in _wh_words
            for tk in ir_tokens
        )
        is_q = punct == "?" or (root_ir is not None and root_ir.features.get("Mood") == "Int")
        is_imp = root_ir is not None and root_ir.features.get("Mood") == "Imp"
        is_proh = is_imp and root_ir is not None and root_ir.features.get("Polarity") == "Neg"
        sentence_ir = SentenceIR(
            tokens=ir_tokens,
            root_id=new_root,
            sentence_type="interrogative" if is_q else ("imperative" if is_imp else "declarative"),
            question_type=("wh" if has_wh_tok else "polar") if is_q else "none",
            is_prohibitive=is_proh,
            punctuation=punct,
            raw_text=text,
        )
        status: Literal["complete", "needs_disambiguation"] = (
            "needs_disambiguation" if (prompts and disambiguation_mode == "prompt_payload") else "complete"
        )
        return AnalysisResult(
            status=status,
            ir=sentence_ir,
            unresolved_prompts=prompts,
            confidence=round(min_conf, 3),
        )
