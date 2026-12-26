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


class ReverseIndex(BaseModel):
    """Serialisable surface-form -> CandidateReading index compiled into .slang bundles."""

    surface_map: dict[str, list[CandidateReading]] = Field(default_factory=dict)
    suffix_table: list[tuple[str, UniversalPOS, dict[str, str]]] = Field(default_factory=list)
    prefix_table: list[tuple[str, UniversalPOS, dict[str, str]]] = Field(default_factory=list)
    infix_table: list[tuple[str, UniversalPOS, dict[str, str]]] = Field(default_factory=list)

    @classmethod
    def build(cls, state: LanguageState) -> ReverseIndex:
        surface_map: dict[str, list[CandidateReading]] = {}
        marker_by_lex_id = {v: k for k, v in state.syntax.analytic_markers.items()}
        unicase = state.phonology.capitalisation == "none"

        def _norm_key(text: str) -> str:
            norm = unicodedata.normalize("NFC", text)
            return norm if unicase else norm.lower()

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

            paradigm = state.get_paradigm(lex.pos, lex.inflection_class)
            forms: list[tuple[dict[str, str], list[str]]]
            if paradigm is not None:
                forms = paradigm.enumerate_forms(lex)
            elif lex.irregular_forms:
                forms = [(parse_feature_key(k), v) for k, v in lex.irregular_forms.items()]
            else:
                forms = [(dict(lex.inherent_features), list(lex.ipa))]

            # Also ensure bare citation form is indexed
            base_surf = _norm_key(
                render_lexeme_surface(state, lex, dict(lex.inherent_features), lex.ipa)
            )
            if base_surf:
                for cid in concepts_for_lex:
                    if cid in remapped_concepts and cid not in override_concepts_by_lex.get(lex.lexeme_id, []):
                        continue
                    reading = CandidateReading(
                        lexeme_id=lex.lexeme_id,
                        concept_id=cid,
                        pos=lex.pos,
                        features=dict(lex.inherent_features),
                        frequency=lex.frequency,
                        is_analytic_marker=marker_by_lex_id.get(lex.lexeme_id),
                    )
                    surface_map.setdefault(base_surf, []).append(reading)

            for feats, form_ipa in forms:
                f_accent = resolve_cell_accent(lex, feats, paradigm, state.phonology.prosody)
                surf = _norm_key(render_lexeme_surface(state, lex, feats, form_ipa, accent=f_accent))
                if not surf:
                    continue
                for cid in concepts_for_lex:
                    if cid in remapped_concepts and cid not in override_concepts_by_lex.get(lex.lexeme_id, []):
                        continue
                    reading = CandidateReading(
                        lexeme_id=lex.lexeme_id,
                        concept_id=cid,
                        pos=lex.pos,
                        features=feats,
                        frequency=lex.frequency,
                        is_analytic_marker=marker_by_lex_id.get(lex.lexeme_id),
                    )
                    existing = surface_map.setdefault(surf, [])
                    if not any(
                        e.lexeme_id == reading.lexeme_id
                        and e.concept_id == reading.concept_id
                        and e.features == reading.features
                        for e in existing
                    ):
                        existing.append(reading)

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
            suffix_table=suffix_table,
            prefix_table=prefix_table,
            infix_table=infix_table,
        )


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
        for w in raw_words:
            raw_nfc = unicodedata.normalize("NFC", w)
            if not unicase:
                raw_nfc = raw_nfc.lower()
            w_punct = re.sub(r'^[,;()]+|[,;()]+$', "", raw_nfc)
            cands = list(idx.surface_map.get(w_punct, []))
            if not cands:
                w_punct2 = re.sub(r'^[,;:"()]+|[,;:"()]+$', "", raw_nfc)
                if w_punct2 != w_punct:
                    w_punct = w_punct2
                    cands = list(idx.surface_map.get(w_punct, []))
            w_clean = w_punct
            if not cands:
                w_no_apos = w_punct.strip("'")
                if w_no_apos != w_punct:
                    cands = list(idx.surface_map.get(w_no_apos, []))
                w_clean = w_no_apos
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
                if c.pos == "VERB" and not c.is_analytic_marker:
                    v_score = c.frequency + (1.0 if len(cands) == 1 else 0.0)
                    if v_score > best_verb_score:
                        best_verb_score = v_score
                        verb_idx = i
        if verb_idx is None:
            verb_idx = len(raw_words) - 1 if source.syntax.clause_order.endswith("V") else 0

        absorbed: set[int] = set()
        verb_extra_feats: dict[str, str] = {}
        np_extra_feats: dict[int, dict[str, str]] = {}
        np_roles: dict[int, str] = {}

        for i, cands in enumerate(per_tok_cands):
            if i == verb_idx:
                continue
            marker_cands = [c for c in cands if c.is_analytic_marker]
            if not marker_cands or (len(cands) > len(marker_cands) and any(c.pos in {"NOUN", "VERB"} for c in cands)):
                continue
            mk = marker_cands[0].is_analytic_marker or ""
            if mk.startswith("Polarity="):
                verb_extra_feats["Polarity"] = mk.split("=", 1)[1]
                absorbed.add(i)
            elif mk.startswith("Tense="):
                verb_extra_feats["Tense"] = mk.split("=", 1)[1]
                absorbed.add(i)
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
            elif mk.startswith("Role="):
                target_n = i + 1 if source.syntax.adposition_order == "preposition" else i - 1
                if 0 <= target_n < len(raw_words):
                    np_roles[target_n] = mk.split("=", 1)[1]
                    # Preserve specific preposition lemma (in/at/on/...) when available (B1-23)
                    adp_cid = marker_cands[0].concept_id
                    if adp_cid.endswith("|ADP"):
                        adp_lemma = adp_cid.split("|", 1)[0]
                        if adp_lemma in {"in", "at", "on", "to", "for", "from", "with", "of"}:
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

        # 4. Build TokenIRs and resolve nsubj / obj / adj / poss / det / obl dependencies
        kept_indices = [i for i in range(len(raw_words)) if i not in absorbed]
        orig_to_new = {orig: new_i for new_i, orig in enumerate(kept_indices)}
        new_root = orig_to_new.get(verb_idx, 0)

        core_args: list[int] = []
        obl_args: list[int] = []
        adj_indices: list[int] = []
        poss_indices: list[int] = []
        det_indices: list[int] = []
        for orig in kept_indices:
            if orig == verb_idx:
                continue
            r = chosen_readings[orig]
            if np_roles.get(orig) == "Possessor" or r.features.get("Case") == "Gen":
                poss_indices.append(orig)
            elif orig in np_roles or r.features.get("Case") in {"Dat", "Loc", "Abl", "Ins"}:
                obl_args.append(orig)
            elif r.pos == "DET":
                det_indices.append(orig)
            elif r.pos in {"NOUN", "PRON", "PROPN"}:
                core_args.append(orig)
            elif r.pos == "ADJ":
                adj_indices.append(orig)

        nsubj_orig: int | None = None
        obj_orig: int | None = None

        nom_cands = [i for i in core_args if chosen_readings[i].features.get("Case") in {"Nom", "Erg"}]
        acc_cands = [i for i in core_args if chosen_readings[i].features.get("Case") in {"Acc", "Abs"}]

        if nom_cands and acc_cands and nom_cands[0] != acc_cands[0]:
            nsubj_orig = nom_cands[0]
            obj_orig = acc_cands[0]
        elif len(core_args) == 1:
            c0 = core_args[0]
            if chosen_readings[c0].features.get("Case") == "Acc":
                obj_orig = c0
            else:
                nsubj_orig = c0
        elif len(core_args) >= 2:
            c0, c1 = core_args[0], core_args[1]
            c0_case = chosen_readings[c0].features.get("Case")
            c1_case = chosen_readings[c1].features.get("Case")
            if c0_case == c1_case and c0_case is not None and "clause:syncretism" not in tags:
                v_num = chosen_readings[verb_idx].features.get("Number")
                n0_num = chosen_readings[c0].features.get("Number")
                n1_num = chosen_readings[c1].features.get("Number")
                agreement_ties = (v_num == n0_num) == (v_num == n1_num)
                if agreement_ties and len(core_args) == 2 and c0_case == "Nom":
                    s_before_o = source.syntax.clause_order.index("S") < source.syntax.clause_order.index("O")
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
            s_before_o = source.syntax.clause_order.index("S") < source.syntax.clause_order.index("O")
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

        ir_tokens: list[TokenIR] = []
        for orig in kept_indices:
            new_id = orig_to_new[orig]
            r = chosen_readings[orig]
            feats = dict(r.features)
            feats.update(np_extra_feats.get(orig, {}))
            if orig == verb_idx:
                feats.update(verb_extra_feats)
                head_id = -1
                dep_rel = "root"
            elif orig == nsubj_orig:
                head_id = new_root
                dep_rel = "nsubj"
            elif orig == obj_orig:
                head_id = new_root
                dep_rel = "obj"
            elif orig in poss_indices:
                prefer_before = (
                    np_roles.get(orig) == "Possessor"
                    and source.syntax.adposition_order == "preposition"
                ) or (source.syntax.genitive_order == "possessed_possessor")
                host_orig = _find_host_noun(orig, prefer_before=prefer_before)
                head_id = orig_to_new.get(host_orig, new_root)
                dep_rel = "nmod:poss" if host_orig != verb_idx else "obl"
            elif orig in obl_args:
                head_id = new_root
                dep_rel = "iobj" if feats.get("Case") == "Dat" or np_roles.get(orig) == "Recipient" else "obl"
            elif orig in adj_indices:
                target_noun = orig + 1 if source.syntax.adj_noun_order == "adj_noun" else orig - 1
                head_id = orig_to_new.get(target_noun, new_root)
                dep_rel = "amod"
            elif orig in det_indices:
                host_orig = _find_host_noun(
                    orig, prefer_before=(source.syntax.det_noun_order == "noun_det")
                )
                head_id = orig_to_new.get(host_orig, new_root)
                dep_rel = "det" if host_orig != verb_idx else "obl"
            else:
                head_id = new_root
                if r.pos == "AUX":
                    dep_rel = "aux"
                elif r.pos == "ADV":
                    dep_rel = "advmod"
                else:
                    dep_rel = "obl"

            case_to_role = {"Dat": "Recipient", "Loc": "Location", "Abl": "Source", "Ins": "Instrument", "Gen": "Possessor"}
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

        sentence_ir = SentenceIR(
            tokens=ir_tokens,
            root_id=new_root,
            sentence_type="interrogative" if punct == "?" else "declarative",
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
