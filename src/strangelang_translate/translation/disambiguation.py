"""Ambiguity detection, linguistic information asymmetry detection, and interactive CLI tagger."""

from __future__ import annotations

import re
from typing import Literal, Protocol

from pydantic import BaseModel, Field

from strangelang_translate.models.lexicon import UniversalPOS
from strangelang_translate.models.morphosyntax import resolve_irregular_form
from strangelang_translate.models.state import LanguageState
from strangelang_translate.translation.ir import SentenceIR, TokenIR
from strangelang_translate.translation.mwe import CALENDAR_NOUNS, PERSON_TITLES

AmbiguityKind = Literal["lexical_homophone", "morphosyntactic_syncretism", "information_asymmetry"]

_VOCATIVE_TITLES: set[str] = {
    "sir",
    "madam",
    "madame",
    "monsieur",
    "lord",
    "lady",
    "captain",
    "doctor",
    "father",
    "brother",
    "sister",
    "master",
    "mistress",
    "king",
    "queen",
    "prince",
    "princess",
    "miss",
    "mr",
    "mrs",
}


def language_marks_definiteness(state: LanguageState) -> tuple[bool, bool]:
    """Return ``(marks_def, marks_ind)`` considering both analytic articles and noun affixes."""
    markers = state.syntax.analytic_markers
    marks_def = "Definiteness=Def" in markers
    marks_ind = "Definiteness=Ind" in markers or "Definiteness=Ind|Number=Plur" in markers
    for p in state.paradigms.values():
        if p.pos != "NOUN":
            continue
        for aff in p.affixes:
            d = aff.features.get("Definiteness")
            if d == "Def":
                marks_def = True
            elif d == "Ind":
                marks_ind = True
    return marks_def, marks_ind


def _target_marks_plural_indefinite(state: LanguageState) -> bool:
    """Return True when the target language realises an explicit indefinite article/affix in the plural."""
    if state.syntax.indefinite_article_in_plural:
        return True
    if "Definiteness=Ind|Number=Plur" in state.syntax.analytic_markers:
        return True
    for p in state.paradigms.values():
        if p.pos != "NOUN":
            continue
        if any(
            aff.features.get("Definiteness") == "Ind" and aff.features.get("Number") == "Plur"
            for aff in p.affixes
        ):
            return True
    return False


def _is_non_article_noun_context(tok: TokenIR, children: list[TokenIR]) -> bool:
    """Return True when a NOUN is in a compound, vocative, title, calendar, ordinal, or post-nominal numbered role."""
    if tok.dep_rel in {"compound", "vocative", "intj", "npadvmod", "discourse"}:
        return True
    lemma_low = tok.concept_id.split("|", 1)[0].lower()
    if lemma_low in CALENDAR_NOUNS or tok.features.get("NumType") == "Ord":
        return True
    if lemma_low in _VOCATIVE_TITLES and tok.dep_rel in {"appos", "root"}:
        return True
    if lemma_low in PERSON_TITLES and any(c.pos == "PROPN" and c.dep_rel == "appos" for c in children):
        return True
    if any(c.dep_rel == "compound" and c.pos == "PROPN" for c in children):
        return True
    if any(c.dep_rel == "nummod" and c.token_id > tok.token_id for c in children):
        return True
    return False


class AmbiguityOption(BaseModel):
    """One selectable candidate interpretation or obligatory feature tag."""

    option_id: str
    label: str
    detail: str
    confidence: float = 0.5
    feature_patch: dict[str, str] = Field(default_factory=dict)
    concept_override: str | None = None
    lexeme_override: str | None = None
    pos_override: UniversalPOS | None = None
    mark_proper_noun: bool = False


class AmbiguityPrompt(BaseModel):
    """Structured prompt emitted whenever disambiguation or manual tagging is required."""

    prompt_id: str
    kind: AmbiguityKind
    token_index: int
    source_span: str
    context_sentence: str
    question: str
    options: list[AmbiguityOption]
    recommended_option_id: str
    severity: Literal["blocking", "silent_default"] = "blocking"
    category: str = ""


def _possessor_is_analytic_preposition(poss_tok: TokenIR, target: LanguageState) -> bool:
    """Return True if target will realise this possessor as an analytic post-nominal preposition."""
    if target.syntax.possession_locus in {"head", "zero"}:
        return False
    if target.syntax.adposition_order != "preposition":
        return False
    if "Role=Possessor" not in target.syntax.analytic_markers:
        return False
    if poss_tok.features.get("PossForm") == "Analytic":
        return True
    # Check whether target has synthetic Case=Gen paradigm affix for this POS
    for p in target.paradigms.values():
        if p.pos == poss_tok.pos and any(a.features.get("Case") == "Gen" for a in p.affixes):
            return False
    # Check whether resolved lexeme has an irregular Case=Gen form
    cands = target.find_lexemes_by_concept(poss_tok.concept_id, pos=poss_tok.pos)
    if not cands:
        cands = target.find_lexemes_by_concept(poss_tok.concept_id)
    if cands:
        best = sorted(
            cands,
            key=lambda l: sum(
                1 for k, v in l.inherent_features.items() if poss_tok.features.get(k) == v
            ),
            reverse=True,
        )[0]
        irreg = resolve_irregular_form(best, {**poss_tok.features, "Case": "Gen"})
        if irreg is not None and "Case" in irreg[2]:
            return False
    return True


class AsymmetryDetector:
    """Detects obligatory grammatical distinctions missing between source IR and target grammar."""

    @staticmethod
    def detect_for_conlang(
        ir: SentenceIR,
        target: LanguageState,
        manual_tags: dict[str, str] | None = None,
        source_has_articles: bool = False,
    ) -> list[AmbiguityPrompt]:
        tags = manual_tags or {}
        prompts: list[AmbiguityPrompt] = []

        # Collect available 2nd-person and 1st-person plural pronoun/verb distinctions
        pron_2_numbers: set[str] = set()
        pron_1pl_clusivity: set[str] = set()
        for lex in target.lexicon.values():
            if lex.pos == "PRON":
                if "you|PRON" in lex.concepts and "Number" in lex.inherent_features:
                    pron_2_numbers.add(lex.inherent_features["Number"])
                if "we|PRON" in lex.concepts and "Clusivity" in lex.inherent_features:
                    pron_1pl_clusivity.add(lex.inherent_features["Clusivity"])

        verb_dims: dict[str, set[str]] = {}
        for p in target.paradigms.values():
            if p.pos == "VERB":
                for k, vals in p.required_dimensions().items():
                    verb_dims.setdefault(k, set()).update(vals)
                # Also check 2nd-person verb numbers specifically
                for aff in p.affixes:
                    if aff.features.get("Person") == "2" and "Number" in aff.features:
                        pron_2_numbers.add(aff.features["Number"])
                    if aff.features.get("Person") == "1" and "Clusivity" in aff.features:
                        pron_1pl_clusivity.add(aff.features["Clusivity"])

        for tok in ir.tokens:
            # 1. English 'you' -> 2SG / 2DU / 2PL asymmetry
            if tok.concept_id == "you|PRON" or (
                tok.pos == "PRON"
                and tok.features.get("Person") == "2"
                and "Number" in tok.underspecified_features
            ):
                if len(pron_2_numbers) > 1 and "Number" in tok.underspecified_features:
                    pid = f"tok_{tok.token_id}:asymmetry:Number"
                    if pid not in tags:
                        ordered = [
                            n for n in ("Sing", "Dual", "Trial", "Paucal", "Plur") if n in pron_2_numbers
                        ]
                        labels = {
                            "Sing": ("Number=Sing", "Singular 'you' (2SG, one addressee)"),
                            "Dual": ("Number=Dual", "Dual 'you two' (2DU, two addressees)"),
                            "Trial": ("Number=Trial", "Trial 'you three' (2TR, three addressees)"),
                            "Paucal": ("Number=Paucal", "Paucal 'you few' (2PAU, a few addressees)"),
                            "Plur": ("Number=Plur", "Plural 'you all' (2PL, multiple addressees)"),
                        }
                        opts = [
                            AmbiguityOption(
                                option_id=labels[n][0],
                                label=labels[n][1],
                                detail=f"Target '{target.metadata.name}' obligatorily marks 2nd-person {n}.",
                                confidence=0.55 if n == "Sing" else 0.45 / max(1, len(ordered) - 1),
                                feature_patch={"Number": n},
                            )
                            for n in ordered
                        ]
                        prompts.append(
                            AmbiguityPrompt(
                                prompt_id=pid,
                                kind="information_asymmetry",
                                token_index=tok.token_id,
                                source_span=tok.source_span or "you",
                                context_sentence=ir.raw_text,
                                question=f"'{target.metadata.name}' distinguishes 2nd-person number for '{tok.source_span or 'you'}'. Which number is intended?",
                                options=opts,
                                recommended_option_id=opts[0].option_id,
                                severity="blocking",
                                category="second_person_number",
                            )
                        )

            # 2. English 'we' -> Minimal-Augmented (N3-3) or Inclusive vs Exclusive asymmetry
            if (
                tok.concept_id == "we|PRON"
                and target.syntax.minimal_augmented_pronouns
                and "MinAug" not in tok.features
            ):
                pid = f"tok_{tok.token_id}:asymmetry:MinAug"
                if pid not in tags:
                    prompts.append(
                        AmbiguityPrompt(
                            prompt_id=pid,
                            kind="information_asymmetry",
                            token_index=tok.token_id,
                            source_span=tok.source_span or "we",
                            context_sentence=ir.raw_text,
                            question=f"'{target.metadata.name}' uses a Minimal–Augmented pronoun system for '{tok.source_span or 'we'}'. Who is included?",
                            options=[
                                AmbiguityOption(
                                    option_id="MinAug=Min|Clusivity=Incl",
                                    label="1+2 Minimal (you and I)",
                                    detail="Speaker and single addressee only.",
                                    confidence=0.4,
                                    feature_patch={"MinAug": "Min", "Clusivity": "Incl", "Number": "Dual"},
                                ),
                                AmbiguityOption(
                                    option_id="MinAug=Aug|Clusivity=Incl",
                                    label="1+2+3 Augmented Inclusive (you, I, and others)",
                                    detail="Speaker, addressee(s), and at least one other.",
                                    confidence=0.35,
                                    feature_patch={"MinAug": "Aug", "Clusivity": "Incl", "Number": "Plur"},
                                ),
                                AmbiguityOption(
                                    option_id="MinAug=Aug|Clusivity=Excl",
                                    label="1+3 Exclusive (I and others, not you)",
                                    detail="Speaker and others, excluding addressee.",
                                    confidence=0.25,
                                    feature_patch={"MinAug": "Aug", "Clusivity": "Excl", "Number": "Plur"},
                                ),
                            ],
                            recommended_option_id="MinAug=Min|Clusivity=Incl",
                            severity="silent_default",
                            category="minimal_augmented",
                        )
                    )
            elif tok.concept_id == "we|PRON" and len(pron_1pl_clusivity) > 1 and "Clusivity" not in tok.features:
                pid = f"tok_{tok.token_id}:asymmetry:Clusivity"
                if pid not in tags:
                    opts = [
                        AmbiguityOption(
                            option_id="Clusivity=Incl",
                            label="Inclusive 'we' (1PL.INCL — includes listener)",
                            detail=f"Target '{target.metadata.name}' distinguishes inclusive vs exclusive 'we'.",
                            confidence=0.5,
                            feature_patch={"Clusivity": "Incl"},
                        ),
                        AmbiguityOption(
                            option_id="Clusivity=Excl",
                            label="Exclusive 'we' (1PL.EXCL — excludes listener)",
                            detail=f"Target '{target.metadata.name}' distinguishes inclusive vs exclusive 'we'.",
                            confidence=0.5,
                            feature_patch={"Clusivity": "Excl"},
                        ),
                    ]
                    prompts.append(
                        AmbiguityPrompt(
                            prompt_id=pid,
                            kind="information_asymmetry",
                            token_index=tok.token_id,
                            source_span=tok.source_span or "we",
                            context_sentence=ir.raw_text,
                            question=f"'{target.metadata.name}' distinguishes clusivity for '{tok.source_span or 'we'}'. Does 'we' include the listener?",
                            options=opts,
                            recommended_option_id="Clusivity=Incl",
                            severity="blocking",
                            category="clusivity",
                        )
                    )

            # 3. Other obligatory categories configured on target syntax (e.g. Definiteness)
            _marks_def, target_marks_ind = language_marks_definiteness(target)
            target_marks_plur_ind = _target_marks_plural_indefinite(target)
            for cat in target.syntax.obligatory_categories:
                if cat == "Definiteness" and tok.pos == "NOUN" and "Definiteness" not in tok.features:
                    children = ir.children_of(tok.token_id)
                    if _is_non_article_noun_context(tok, children):
                        continue
                    has_det = any(c.dep_rel == "det" for c in children)
                    poss_children = [c for c in children if c.dep_rel == "nmod:poss"]
                    skip_for_poss = (
                        bool(poss_children)
                        and not target.syntax.possessive_cooccurs_with_article
                        and not all(_possessor_is_analytic_preposition(p, target) for p in poss_children)
                    )
                    if has_det or skip_for_poss:
                        continue
                    needs_poss_article = (
                        any(p.features.get("PossForm") != "Analytic" for p in poss_children)
                        and not skip_for_poss
                    )
                    if source_has_articles and not needs_poss_article:
                        continue
                    pid = f"tok_{tok.token_id}:asymmetry:Definiteness"
                    if pid not in tags:
                        if tok.features.get("Number") == "Plur":
                            if target_marks_plur_ind:
                                ind_label = "Indefinite plural"
                                ind_detail = f"Target '{target.metadata.name}' marks plural indefiniteness."
                            else:
                                ind_label = "Indefinite (bare plural / no article)"
                                ind_detail = f"Target '{target.metadata.name}' leaves indefinite plurals unmarked."
                        else:
                            if target_marks_ind:
                                ind_label = "Indefinite ('a/an')"
                                ind_detail = f"Target '{target.metadata.name}' marks indefiniteness."
                            else:
                                ind_label = "Indefinite (unmarked / zero article)"
                                ind_detail = f"Target '{target.metadata.name}' leaves indefinite nouns unmarked."

                        opts = [
                            AmbiguityOption(
                                option_id="Definiteness=Def",
                                label="Definite ('the')",
                                detail=f"Target '{target.metadata.name}' marks definiteness.",
                                confidence=0.55,
                                feature_patch={"Definiteness": "Def"},
                            ),
                            AmbiguityOption(
                                option_id="Definiteness=Ind",
                                label=ind_label,
                                detail=ind_detail,
                                confidence=0.45,
                                feature_patch={"Definiteness": "Ind"},
                            ),
                        ]
                        if not source_has_articles:
                            opts.append(
                                AmbiguityOption(
                                    option_id="Definiteness=Bare",
                                    label="No article / Bare mass noun",
                                    detail="Keep as noun without an article (e.g. mass or generic referent).",
                                    confidence=0.0,
                                    feature_patch={"Definiteness": "Bare"},
                                )
                            )
                        opts.append(
                            AmbiguityOption(
                                option_id="POS=PROPN",
                                label="Retag as Proper Noun (untranslated, no article)",
                                detail="Correct a parser mistake: treat this word as a proper name and skip definiteness.",
                                confidence=0.0,
                                pos_override="PROPN",
                                mark_proper_noun=True,
                            )
                        )
                        prompts.append(
                            AmbiguityPrompt(
                                prompt_id=pid,
                                kind="information_asymmetry",
                                token_index=tok.token_id,
                                source_span=tok.source_span or tok.concept_id,
                                context_sentence=ir.raw_text,
                                question=f"Select definiteness for '{tok.source_span or tok.concept_id}':",
                                options=opts,
                                recommended_option_id="Definiteness=Def",
                                severity="blocking",
                                category="definiteness",
                            )
                        )

            # 4. Silent-default smart prompts for unmarked English remoteness / number precision (C2-2, C2-5)
            if tok.pos == "VERB" and not verb_dims.get("_checked_rem"):
                t_val = tok.features.get("Tense", "Pres")
                if t_val == "Past" and any(
                    a.features.get("Tense") == "RemPast"
                    for p in target.paradigms.values()
                    if p.pos == "VERB"
                    for a in p.affixes
                ):
                    pid = f"tok_{tok.token_id}:silent:RemPast"
                    if pid not in tags:
                        prompts.append(
                            AmbiguityPrompt(
                                prompt_id=pid,
                                kind="information_asymmetry",
                                token_index=tok.token_id,
                                source_span=tok.source_span or tok.concept_id,
                                context_sentence=ir.raw_text,
                                question=f"'{target.metadata.name}' distinguishes Recent vs Remote Past for '{tok.source_span or tok.concept_id}'.",
                                options=[
                                    AmbiguityOption(
                                        option_id="Tense=Past",
                                        label="Standard / Recent Past",
                                        detail="Default unmarked past tense.",
                                        confidence=0.85,
                                        feature_patch={"Tense": "Past"},
                                    ),
                                    AmbiguityOption(
                                        option_id="Tense=RemPast",
                                        label="Remote Past",
                                        detail="Distant past / historical event.",
                                        confidence=0.15,
                                        feature_patch={"Tense": "RemPast"},
                                    ),
                                ],
                                recommended_option_id="Tense=Past",
                                severity="silent_default",
                                category="tense_remoteness",
                            )
                        )
                elif t_val == "Fut" and any(
                    a.features.get("Tense") == "RemFut"
                    for p in target.paradigms.values()
                    if p.pos == "VERB"
                    for a in p.affixes
                ):
                    pid = f"tok_{tok.token_id}:silent:RemFut"
                    if pid not in tags:
                        prompts.append(
                            AmbiguityPrompt(
                                prompt_id=pid,
                                kind="information_asymmetry",
                                token_index=tok.token_id,
                                source_span=tok.source_span or tok.concept_id,
                                context_sentence=ir.raw_text,
                                question=f"'{target.metadata.name}' distinguishes Near vs Remote Future for '{tok.source_span or tok.concept_id}'.",
                                options=[
                                    AmbiguityOption(
                                        option_id="Tense=Fut",
                                        label="Standard / Near Future",
                                        detail="Default unmarked future tense.",
                                        confidence=0.85,
                                        feature_patch={"Tense": "Fut"},
                                    ),
                                    AmbiguityOption(
                                        option_id="Tense=RemFut",
                                        label="Remote Future",
                                        detail="Distant future event.",
                                        confidence=0.15,
                                        feature_patch={"Tense": "RemFut"},
                                    ),
                                ],
                                recommended_option_id="Tense=Fut",
                                severity="silent_default",
                                category="tense_remoteness",
                            )
                        )
            if tok.pos == "NOUN" and tok.features.get("Number") == "Plur":
                noun_nums = {
                    a.features.get("Number")
                    for p in target.paradigms.values()
                    if p.pos == "NOUN"
                    for a in p.affixes
                    if a.features.get("Number") in {
                        "Dual", "Trial", "Quadral", "Paucal", "GrPaucal", "Coll", "Singv", "Assoc", "Distr", "Inverse"
                    }
                }
                if noun_nums:
                    has_num_child = any(c.dep_rel == "nummod" for c in ir.children_of(tok.token_id))
                    if not has_num_child:
                        pid = f"tok_{tok.token_id}:silent:NumberPrecision"
                        if pid not in tags:
                            n_opts = [
                                AmbiguityOption(
                                    option_id="Number=Plur",
                                    label="Plural (general)",
                                    detail="Default unmarked plural.",
                                    confidence=0.8,
                                    feature_patch={"Number": "Plur"},
                                )
                            ]
                            for nv, lbl in (
                                ("Dual", "Dual (2)"),
                                ("Trial", "Trial (3)"),
                                ("Quadral", "Quadral (4)"),
                                ("Paucal", "Paucal (a few)"),
                                ("GrPaucal", "Greater Paucal (several)"),
                                ("Coll", "Collective"),
                                ("Singv", "Singulative"),
                                ("Assoc", "Associative plural"),
                                ("Distr", "Distributive plural"),
                                ("Inverse", "Inverse number"),
                            ):
                                if nv in noun_nums:
                                    n_opts.append(
                                        AmbiguityOption(
                                            option_id=f"Number={nv}",
                                            label=lbl,
                                            detail=f"Target '{target.metadata.name}' marks {nv} number.",
                                            confidence=0.2 / max(1, len(noun_nums)),
                                            feature_patch={"Number": nv},
                                        )
                                    )
                            prompts.append(
                                AmbiguityPrompt(
                                    prompt_id=pid,
                                    kind="information_asymmetry",
                                    token_index=tok.token_id,
                                    source_span=tok.source_span or tok.concept_id,
                                    context_sentence=ir.raw_text,
                                    question=f"'{target.metadata.name}' has finer number distinctions for '{tok.source_span or tok.concept_id}'.",
                                    options=n_opts,
                                    recommended_option_id="Number=Plur",
                                    severity="silent_default",
                                    category="number_precision",
                                )
                            )
            # 3-way+ demonstratives on 'that|DET' (E2-5)
            if (
                tok.concept_id == "that|DET"
                and target.syntax.demonstrative_system in {"three_way", "three_way_visibility"}
                and "Deixis" not in tok.features
            ):
                pid = f"tok_{tok.token_id}:silent:Deixis"
                if pid not in tags:
                    d_opts = [
                        AmbiguityOption(
                            option_id="Deixis=Dist",
                            label="Distal (away from speaker & listener)",
                            detail="Default unmarked distal demonstrative.",
                            confidence=0.7,
                            feature_patch={"Deixis": "Dist"},
                        ),
                        AmbiguityOption(
                            option_id="Deixis=Med",
                            label="Medial (near listener)",
                            detail="Listener-proximal demonstrative.",
                            confidence=0.2,
                            feature_patch={"Deixis": "Med"},
                        ),
                    ]
                    if target.syntax.demonstrative_system == "three_way_visibility":
                        d_opts.append(
                            AmbiguityOption(
                                option_id="Deixis=Invis",
                                label="Invisible / Out of sight",
                                detail="Referent not currently visible.",
                                confidence=0.1,
                                feature_patch={"Deixis": "Invis"},
                            )
                        )
                    prompts.append(
                        AmbiguityPrompt(
                            prompt_id=pid,
                            kind="information_asymmetry",
                            token_index=tok.token_id,
                            source_span=tok.source_span or "that",
                            context_sentence=ir.raw_text,
                            question=f"'{target.metadata.name}' distinguishes multiple distal demonstratives for '{tok.source_span or 'that'}'.",
                            options=d_opts,
                            recommended_option_id="Deixis=Dist",
                            severity="silent_default",
                            category="deixis",
                        )
                    )

            # 5. Tier 2 Silent-Default Evidentiality prompt (N2-1)
            if (
                tok.pos == "VERB"
                and target.syntax.evidentiality_system != "none"
                and "Evident" not in tok.features
                and tok.token_id == ir.root_id
            ):
                pid = f"tok_{tok.token_id}:silent:Evident"
                if pid not in tags:
                    ev_sets: dict[str, list[tuple[str, str, str]]] = {
                        "two_way": [
                            ("Dir", "Direct / Firsthand", "Default unmarked direct evidence."),
                            ("Ind", "Indirect (Inferred / Reported)", "Non-firsthand evidence."),
                        ],
                        "three_way": [
                            ("Dir", "Direct / Firsthand", "Default unmarked direct evidence."),
                            ("Inf", "Inferred", "Inferred from visible results or traces."),
                            ("Rep", "Reported / Hearsay", "Learned second-hand."),
                        ],
                        "four_way": [
                            ("Vis", "Visual / Direct", "Default unmarked visual evidence."),
                            ("NonVis", "Non-Visual Sensory", "Heard, felt, or smelled directly."),
                            ("Inf", "Inferred", "Inferred from evidence."),
                            ("Rep", "Reported / Hearsay", "Learned second-hand."),
                        ],
                        "five_way": [
                            ("Vis", "Visual / Direct", "Default unmarked visual evidence."),
                            ("NonVis", "Non-Visual Sensory", "Heard, felt, or smelled directly."),
                            ("Inf", "Inferred", "Inferred from physical traces."),
                            ("Rep", "Reported / Hearsay", "Learned second-hand."),
                            ("Assum", "Assumed", "Assumed from general knowledge."),
                        ],
                    }
                    choices = ev_sets.get(target.syntax.evidentiality_system, ev_sets["two_way"])
                    ev_opts = [
                        AmbiguityOption(
                            option_id=f"Evident={code}",
                            label=lbl,
                            detail=det,
                            confidence=0.8 if idx_c == 0 else 0.2 / max(1, len(choices) - 1),
                            feature_patch={"Evident": code},
                        )
                        for idx_c, (code, lbl, det) in enumerate(choices)
                    ]
                    prompts.append(
                        AmbiguityPrompt(
                            prompt_id=pid,
                            kind="information_asymmetry",
                            token_index=tok.token_id,
                            source_span=tok.source_span or tok.concept_id,
                            context_sentence=ir.raw_text,
                            question=f"'{target.metadata.name}' marks evidentiality on '{tok.source_span or tok.concept_id}'.",
                            options=ev_opts,
                            recommended_option_id=ev_opts[0].option_id,
                            severity="silent_default",
                            category="evidentiality",
                        )
                    )

            # 6. Tier 2 Silent-Default Honorific / Speech Level prompt (N2-6)
            if (
                tok.pos == "VERB"
                and tok.token_id == ir.root_id
                and target.syntax.honorific_system != "none"
                and "Polite" not in tok.features
            ):
                pid = f"tok_{tok.token_id}:silent:Polite"
                if pid not in tags:
                    pol_sets: dict[str, list[tuple[str, str, str]]] = {
                        "tv_binary": [
                            ("Infm", "Familiar (T)", "Default unmarked familiar register."),
                            ("Form", "Formal / Respectful (V)", "Polite or distant register."),
                        ],
                        "keigo": [
                            ("Plain", "Plain (Futsū)", "Default unmarked plain register."),
                            ("Polite", "Polite (Teineigo)", "Polite addressee honorific."),
                            ("Humble", "Humble (Kenjōgo)", "Subject-humbling honorific."),
                            ("Exalted", "Exalted (Sonkeigo)", "Subject-exalting honorific."),
                        ],
                        "javanese": [
                            ("Ngoko", "Ngoko (Low / Casual)", "Default unmarked familiar level."),
                            ("Madya", "Madya (Mid / Neutral)", "Semi-polite level."),
                            ("Krama", "Krama (High / Deferential)", "High polite level."),
                        ],
                    }
                    p_choices = pol_sets.get(target.syntax.honorific_system, pol_sets["tv_binary"])
                    pol_opts = [
                        AmbiguityOption(
                            option_id=f"Polite={code}",
                            label=lbl,
                            detail=det,
                            confidence=0.8 if idx_p == 0 else 0.2 / max(1, len(p_choices) - 1),
                            feature_patch={"Polite": code},
                        )
                        for idx_p, (code, lbl, det) in enumerate(p_choices)
                    ]
                    prompts.append(
                        AmbiguityPrompt(
                            prompt_id=pid,
                            kind="information_asymmetry",
                            token_index=tok.token_id,
                            source_span=tok.source_span or tok.concept_id,
                            context_sentence=ir.raw_text,
                            question=f"'{target.metadata.name}' marks speech level / honorifics.",
                            options=pol_opts,
                            recommended_option_id=pol_opts[0].option_id,
                            severity="silent_default",
                            category="honorifics",
                        )
                    )

            # 7. Tier 2 Silent-Default Specificity prompt (N2-5)
            if (
                tok.pos == "NOUN"
                and target.syntax.specificity_marking
                and tok.features.get("Definiteness") == "Ind"
                and "Specificity" not in tok.features
            ):
                pid = f"tok_{tok.token_id}:silent:Specificity"
                if pid not in tags:
                    prompts.append(
                        AmbiguityPrompt(
                            prompt_id=pid,
                            kind="information_asymmetry",
                            token_index=tok.token_id,
                            source_span=tok.source_span or tok.concept_id,
                            context_sentence=ir.raw_text,
                            question=f"'{target.metadata.name}' distinguishes specific vs non-specific indefinite nouns for '{tok.source_span or tok.concept_id}'.",
                            options=[
                                AmbiguityOption(
                                    option_id="Specificity=Spec",
                                    label="Specific ('a certain…')",
                                    detail="Speaker has a particular referent in mind.",
                                    confidence=0.65,
                                    feature_patch={"Specificity": "Spec"},
                                ),
                                AmbiguityOption(
                                    option_id="Specificity=NonSpec",
                                    label="Non-Specific ('any / some…')",
                                    detail="No particular referent implied.",
                                    confidence=0.35,
                                    feature_patch={"Specificity": "NonSpec"},
                                ),
                            ],
                            recommended_option_id="Specificity=Spec",
                            severity="silent_default",
                            category="specificity",
                        )
                    )

            # Tier 3 Spatial Deixis silent-default prompt (N3-3)
            if (
                target.syntax.spatial_deixis_system != "none"
                and tok.concept_id in {"that|DET", "there|ADV"}
                and "Deixis" not in tok.features
            ):
                pid = f"tok_{tok.token_id}:silent:SpatialDeixis"
                if pid not in tags:
                    sd_sys = target.syntax.spatial_deixis_system
                    if sd_sys == "elevation":
                        sd_opts = [
                            ("Level", "Level / Same elevation", "Default unmarked elevation.", 0.6),
                            ("Uphill", "Uphill / Above", "Referent is higher than speaker.", 0.2),
                            ("Downhill", "Downhill / Below", "Referent is lower than speaker.", 0.2),
                        ]
                    elif sd_sys == "riverine":
                        sd_opts = [
                            ("Across", "Across river / Level", "Default across-bank reference.", 0.5),
                            ("Upriver", "Upriver / Upstream", "Referent is upstream.", 0.25),
                            ("Downriver", "Downriver / Downstream", "Referent is downstream.", 0.25),
                        ]
                    else:
                        sd_opts = [
                            ("Vis", "Visible", "Default visible referent.", 0.5),
                            ("Invis", "Invisible / Out of sight", "Out-of-sight referent.", 0.2),
                            ("Uphill", "Uphill / Above", "Higher elevation referent.", 0.15),
                            ("Downhill", "Downhill / Below", "Lower elevation referent.", 0.15),
                        ]
                    prompts.append(
                        AmbiguityPrompt(
                            prompt_id=pid,
                            kind="information_asymmetry",
                            token_index=tok.token_id,
                            source_span=tok.source_span or tok.concept_id.split("|", 1)[0],
                            context_sentence=ir.raw_text,
                            question=f"'{target.metadata.name}' marks spatial deixis ({sd_sys}) on '{tok.source_span or tok.concept_id}'.",
                            options=[
                                AmbiguityOption(
                                    option_id=f"Deixis={val}",
                                    label=lbl,
                                    detail=det,
                                    confidence=conf,
                                    feature_patch={"Deixis": val},
                                )
                                for val, lbl, det, conf in sd_opts
                            ],
                            recommended_option_id=f"Deixis={sd_opts[0][0]}",
                            severity="silent_default",
                            category="spatial_deixis",
                        )
                    )

            # Tier 3 Logophoric Pronoun silent-default prompt (N3-3)
            if (
                target.syntax.logophoric_pronouns
                and tok.pos == "PRON"
                and tok.features.get("Person") == "3"
                and tok.dep_rel in {"nsubj", "nsubj:pass"}
                and "Logophoric" not in tok.features
            ):
                head_cl = ir.by_id(tok.head_id)
                mat_cl = ir.by_id(head_cl.head_id) if head_cl is not None and head_cl.dep_rel == "ccomp" else None
                if mat_cl is not None and mat_cl.concept_id.split("|", 1)[0].lower() in {
                    "say", "tell", "think", "believe", "know", "hear", "ask", "claim", "fear", "report"
                }:
                    pid = f"tok_{tok.token_id}:silent:Logophoric"
                    if pid not in tags:
                        prompts.append(
                            AmbiguityPrompt(
                                prompt_id=pid,
                                kind="information_asymmetry",
                                token_index=tok.token_id,
                                source_span=tok.source_span or tok.concept_id.split("|", 1)[0],
                                context_sentence=ir.raw_text,
                                question=f"'{target.metadata.name}' distinguishes logophoric pronouns inside reported speech/thought.",
                                options=[
                                    AmbiguityOption(
                                        option_id="Logophoric=Yes",
                                        label="Co-referential with matrix speaker (LOG)",
                                        detail="Same referent as the main-clause subject.",
                                        confidence=0.65,
                                        feature_patch={"Logophoric": "Yes"},
                                    ),
                                    AmbiguityOption(
                                        option_id="Logophoric=No",
                                        label="Disjoint referent (ordinary 3rd person)",
                                        detail="A different person from the main-clause subject.",
                                        confidence=0.35,
                                        feature_patch={"Logophoric": "No"},
                                    ),
                                ],
                                recommended_option_id="Logophoric=Yes",
                                severity="silent_default",
                                category="logophoricity",
                            )
                        )

            # Tier 3 Speaker Genderlect & Kin-Avoidance Register prompts (N3-3)
            if tok.token_id == ir.root_id and target.syntax.speaker_genderlect != "none" and "SpeakerGender" not in tok.features:
                pid = f"tok_{tok.token_id}:silent:SpeakerGender"
                if pid not in tags:
                    prompts.append(
                        AmbiguityPrompt(
                            prompt_id=pid,
                            kind="information_asymmetry",
                            token_index=tok.token_id,
                            source_span=tok.source_span or tok.concept_id.split("|", 1)[0],
                            context_sentence=ir.raw_text,
                            question=f"'{target.metadata.name}' marks speaker genderlect.",
                            options=[
                                AmbiguityOption(
                                    option_id="SpeakerGender=Neutral",
                                    label="Neutral / Unmarked",
                                    detail="Default gender-neutral register.",
                                    confidence=0.6,
                                    feature_patch={"SpeakerGender": "Neutral"},
                                ),
                                AmbiguityOption(
                                    option_id="SpeakerGender=Male",
                                    label="Male speaker register",
                                    detail="Applies male speaker lexical/particle variants.",
                                    confidence=0.2,
                                    feature_patch={"SpeakerGender": "Male"},
                                ),
                                AmbiguityOption(
                                    option_id="SpeakerGender=Female",
                                    label="Female speaker register",
                                    detail="Applies female speaker lexical/particle variants.",
                                    confidence=0.2,
                                    feature_patch={"SpeakerGender": "Female"},
                                ),
                            ],
                            recommended_option_id="SpeakerGender=Neutral",
                            severity="silent_default",
                            category="speaker_genderlect",
                        )
                    )

            if tok.token_id == ir.root_id and target.syntax.kin_avoidance_register and "Register" not in tok.features:
                pid = f"tok_{tok.token_id}:silent:Register"
                if pid not in tags:
                    prompts.append(
                        AmbiguityPrompt(
                            prompt_id=pid,
                            kind="information_asymmetry",
                            token_index=tok.token_id,
                            source_span=tok.source_span or tok.concept_id.split("|", 1)[0],
                            context_sentence=ir.raw_text,
                            question=f"'{target.metadata.name}' has a kin-avoidance register (Dyalŋuy).",
                            options=[
                                AmbiguityOption(
                                    option_id="Register=Everyday",
                                    label="Everyday register (Guwal)",
                                    detail="Default unmarked everyday vocabulary.",
                                    confidence=0.8,
                                    feature_patch={"Register": "Everyday"},
                                ),
                                AmbiguityOption(
                                    option_id="Register=Avoidance",
                                    label="Kin-avoidance register (Dyalŋuy)",
                                    detail="Uses avoidance lexical doublets where attested.",
                                    confidence=0.2,
                                    feature_patch={"Register": "Avoidance"},
                                ),
                            ],
                            recommended_option_id="Register=Everyday",
                            severity="silent_default",
                            category="kin_avoidance",
                        )
                    )
        return prompts

    @staticmethod
    def detect_for_english(
        ir: SentenceIR,
        source: LanguageState,
        manual_tags: dict[str, str] | None = None,
    ) -> list[AmbiguityPrompt]:
        tags = manual_tags or {}
        prompts: list[AmbiguityPrompt] = []

        # 1. Pro-drop 3SG subject pronoun gender gap (skip existentials; default weather to 'it')
        root = ir.by_id(ir.root_id)
        if root is not None:
            has_subj = any(
                t.head_id == root.token_id and t.dep_rel in {"nsubj", "nsubj:pass"}
                for t in ir.tokens
            )
            is_existential = root.features.get("Exist") in {"Pos", "Neg"}
            root_lem = root.concept_id.split("|", 1)[0].lower()
            is_weather = root_lem in {"rain", "snow", "hail", "drizzle", "sleet", "thunder", "storm", "freeze"} or (
                root_lem == "be"
                and any(
                    t.head_id == root.token_id
                    and t.dep_rel in {"acomp", "attr"}
                    and t.concept_id.split("|", 1)[0].lower()
                    in {"cold", "hot", "warm", "sunny", "cloudy", "windy", "foggy", "rainy", "snowy"}
                    for t in ir.tokens
                )
            )
            if (
                not has_subj
                and not is_existential
                and root.features.get("Person") == "3"
                and root.features.get("Number", "Sing") == "Sing"
            ):
                pid = f"tok_{root.token_id}:asymmetry:SubjPronoun"
                if pid not in tags:
                    rec_id = "concept=it|PRON" if is_weather else "concept=he|PRON"
                    sev: Literal["blocking", "silent_default"] = "silent_default" if is_weather else "blocking"
                    opts = [
                        AmbiguityOption(
                            option_id="concept=he|PRON",
                            label="he (3SG.MASC)",
                            detail="Omitted 3SG subject realised as 'he'.",
                            confidence=0.10 if is_weather else 0.35,
                            concept_override="he|PRON",
                        ),
                        AmbiguityOption(
                            option_id="concept=she|PRON",
                            label="she (3SG.FEM)",
                            detail="Omitted 3SG subject realised as 'she'.",
                            confidence=0.05 if is_weather else 0.35,
                            concept_override="she|PRON",
                        ),
                        AmbiguityOption(
                            option_id="concept=it|PRON",
                            label="it (3SG.NEUT)",
                            detail="Omitted 3SG subject realised as 'it'.",
                            confidence=0.80 if is_weather else 0.20,
                            concept_override="it|PRON",
                        ),
                        AmbiguityOption(
                            option_id="concept=they|PRON",
                            label="they (singular neutral)",
                            detail="Omitted 3SG subject realised as gender-neutral 'they'.",
                            confidence=0.05 if is_weather else 0.10,
                            concept_override="they|PRON",
                        ),
                    ]
                    prompts.append(
                        AmbiguityPrompt(
                            prompt_id=pid,
                            kind="information_asymmetry",
                            token_index=root.token_id,
                            source_span=root.source_span or root.concept_id,
                            context_sentence=ir.raw_text,
                            question=f"'{source.metadata.name}' dropped the 3SG subject on '{root.source_span or root.concept_id}'. Which English subject pronoun should be used?",
                            options=opts,
                            recommended_option_id=rec_id,
                            severity=sev,
                            category="subject_pronoun",
                        )
                    )

        # 2. Article-less source nouns lacking Definiteness for English realisation
        source_has_articles = any(language_marks_definiteness(source))
        if not source_has_articles:
            for tok in ir.tokens:
                if tok.pos == "NOUN" and tok.dep_rel in {"nsubj", "obj", "iobj", "obl"}:
                    children = ir.children_of(tok.token_id)
                    if _is_non_article_noun_context(tok, children):
                        continue
                    has_det = any(c.dep_rel == "det" for c in children)
                    has_poss = any(c.dep_rel == "nmod:poss" for c in children)
                    if has_det or has_poss:
                        continue
                    if "Definiteness" not in tok.features and tok.features.get("Number", "Sing") == "Sing":
                        pid = f"tok_{tok.token_id}:asymmetry:Definiteness"
                        if pid not in tags:
                            opts = [
                                AmbiguityOption(
                                    option_id="Definiteness=Def",
                                    label=f"Definite ('the {tok.concept_id.split('|')[0]}')",
                                    detail="Specific / known referent in English.",
                                    confidence=0.55,
                                    feature_patch={"Definiteness": "Def"},
                                ),
                                AmbiguityOption(
                                    option_id="Definiteness=Ind",
                                    label=f"Indefinite ('a/an {tok.concept_id.split('|')[0]}')",
                                    detail="Non-specific singular referent in English.",
                                    confidence=0.35,
                                    feature_patch={"Definiteness": "Ind"},
                                ),
                                AmbiguityOption(
                                    option_id="Definiteness=Bare",
                                    label=f"Bare / Mass ('{tok.concept_id.split('|')[0]}')",
                                    detail="Mass or generic noun without article.",
                                    confidence=0.10,
                                    feature_patch={"Definiteness": "Bare"},
                                ),
                                AmbiguityOption(
                                    option_id="POS=PROPN",
                                    label="Retag as Proper Noun (untranslated, no article)",
                                    detail="Correct a parser mistake: treat this word as a proper name without an article.",
                                    confidence=0.0,
                                    pos_override="PROPN",
                                    mark_proper_noun=True,
                                ),
                            ]
                            prompts.append(
                                AmbiguityPrompt(
                                    prompt_id=pid,
                                    kind="information_asymmetry",
                                    token_index=tok.token_id,
                                    source_span=tok.source_span or tok.concept_id,
                                    context_sentence=ir.raw_text,
                                    question=f"'{source.metadata.name}' has no articles. How should '{tok.source_span or tok.concept_id}' be determined in English?",
                                    options=opts,
                                    recommended_option_id="Definiteness=Def",
                                    severity="blocking",
                                    category="definiteness",
                                )
                            )
        return prompts


def apply_manual_tags_to_ir(
    ir: SentenceIR,
    prompts: list[AmbiguityPrompt],
    manual_tags: dict[str, str],
    auto_fallback: bool = False,
) -> tuple[SentenceIR, dict[str, str]]:
    """Apply manual (or auto-recommended) tags onto a cloned SentenceIR."""
    patched = ir.model_copy(deep=True)
    applied: dict[str, str] = {}

    for prompt in prompts:
        chosen_id = manual_tags.get(prompt.prompt_id)
        if chosen_id is None:
            if not auto_fallback:
                continue
            chosen_id = prompt.recommended_option_id
        applied[prompt.prompt_id] = chosen_id

        option = next((o for o in prompt.options if o.option_id == chosen_id), None)
        if option is None:
            continue

        if prompt.prompt_id.endswith(":asymmetry:SubjPronoun") and option.concept_override:
            # Insert synthesised overt pronoun subject for English realisation
            next_id = max((t.token_id for t in patched.tokens), default=0) + 1
            gender_map = {
                "he|PRON": {"Person": "3", "Number": "Sing", "Gender": "Masc"},
                "she|PRON": {"Person": "3", "Number": "Sing", "Gender": "Fem"},
                "it|PRON": {"Person": "3", "Number": "Sing", "Gender": "Neut"},
                "they|PRON": {"Person": "3", "Number": "Plur"},
            }
            patched.tokens.append(
                TokenIR(
                    token_id=next_id,
                    head_id=prompt.token_index,
                    dep_rel="nsubj",
                    concept_id=option.concept_override,
                    pos="PRON",
                    features=gender_map.get(option.concept_override, {"Person": "3", "Number": "Sing"}),
                    source_span="",
                )
            )
            continue

        tok = patched.by_id(prompt.token_index)
        if tok is None:
            continue
        for k, v in option.feature_patch.items():
            tok.features[k] = v
            if k in tok.underspecified_features:
                tok.underspecified_features.remove(k)
        if option.pos_override:
            tok.pos = option.pos_override
        if option.mark_proper_noun:
            lit = tok.source_span or tok.concept_id.split("|", 1)[0]
            tok.pos = "PROPN"
            tok.proper_noun_literal = lit
            tok.concept_id = f"{lit}|PROPN"
            tok.features.pop("Definiteness", None)
            tok.features.pop("Number", None)
        if option.concept_override:
            tok.concept_id = option.concept_override
        if option.lexeme_override:
            tok.forced_lexeme_id = option.lexeme_override

    return patched, applied


class DisambiguationTaggerProtocol(Protocol):
    """Optional interactive tagger protocol supplied by frontends or CLI wrappers."""

    def collect_tags(
        self, prompts: list[AmbiguityPrompt], existing_tags: dict[str, str] | None = None
    ) -> dict[str, str]:
        """Collect manual selections for *prompts*, extending *existing_tags*."""
