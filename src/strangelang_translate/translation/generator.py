"""Forward generator: SentenceIR -> Target Conlang prose and IPA."""

from __future__ import annotations

import re
import threading
from typing import Any, Callable, Literal

from pydantic import BaseModel, Field

from strangelang_translate.models.lexicon import LexicalRegister, Lexeme, UniversalPOS
from strangelang_translate.models.morphosyntax import (
    MorphParadigm,
    resolve_cell_accent,
    resolve_irregular_form,
)
from strangelang_translate.models.phonology import IPASegmenter, get_feature_engine
from strangelang_translate.models.state import LanguageState
from strangelang_translate.orthography.surface import render_lexeme_surface
from strangelang_translate.runtime.domains import DomainResolver
from strangelang_translate.runtime.lexicon_cache import PronunciationResolver
from strangelang_translate.runtime.oov_eval import (
    ProbabilisticOOVRoute,
    adapt_loan_word,
    apply_word_normalisation,
    deterministic_unit_float,
    evolve_oov_cells_forward,
    match_assimilated_proper_noun_paradigm,
    materialise_lexeme_forms,
    select_productive_class_for_new_word,
)
from strangelang_translate.runtime.sound_eval import (
    SoundRuleAST,
    apply_phrase_tone_sandhi,
    apply_sound_rule_to_phones,
    apply_tone_sandhi,
    parse_sound_rules,
)
from strangelang_translate.runtime.word_gen import synthesise_proto_root
from strangelang_translate.translation.disambiguation import (
    AmbiguityPrompt,
    AsymmetryDetector,
    apply_manual_tags_to_ir,
)
from strangelang_translate.translation.ir import SentenceIR, TokenIR
from strangelang_translate.translation.mwe import PERSON_TITLES


class OOVBorrowingRecord(BaseModel):
    """Structured record of an OOV borrowing computed during translation."""

    concept_id: str
    pos: UniversalPOS
    donor_ipa: list[str]
    evolved_ipa: list[str]
    surface: str
    donor_node_id: str = "proto"
    target_node_id: str = ""
    persist_node_id: str = ""
    persist_ipa: list[str] = Field(default_factory=list)
    persist_register: LexicalRegister = "neutral"
    was_borrowed: bool = False
    borrow_node_id: str | None = None
    donor_irregular_forms: dict[str, list[str]] = Field(default_factory=dict)
    persist_inflection_class: str = "default"
    pronunciation_source: str = ""


class RenderedTokenEvent(BaseModel):
    """Generic per-token alignment metadata emitted to optional caller observers."""

    surface: str
    ipa: str = ""
    concept_id: str = ""
    pos: str = ""
    root_label: str = ""
    feature_tags: list[str] = Field(default_factory=list)
    is_analytic_marker: bool = False


class TranslationOutput(BaseModel):
    """Unified bidirectional translation output (supports stateless disambiguation loop)."""

    status: Literal["complete", "needs_disambiguation"] = "complete"
    text: str = ""
    ipa: str = ""
    ir: SentenceIR | None = None
    unresolved_prompts: list[AmbiguityPrompt] = Field(default_factory=list)
    applied_tags: dict[str, str] = Field(default_factory=dict)
    oov_borrowings: list[str] = Field(default_factory=list)
    oov_records: list[OOVBorrowingRecord] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    rate_limit_notice: str | None = None
    rate_limited_words: list[str] = Field(default_factory=list)


_EN_G2P_DIGRAPHS: list[tuple[str, list[str]]] = [
    ("tion", ["ʃ", "ə", "n"]),
    ("igh", ["a", "j"]),
    ("ch", ["t͡ʃ"]),
    ("sh", ["ʃ"]),
    ("th", ["θ"]),
    ("ph", ["f"]),
    ("qu", ["k", "w"]),
    ("ng", ["ŋ"]),
    ("ee", ["iː"]),
    ("oo", ["uː"]),
    ("ea", ["iː"]),
    ("ou", ["a", "w"]),
    ("er", ["ə"]),
    ("ar", ["ɑː"]),
    ("or", ["ɔː"]),
    ("c", ["k"]),
    ("j", ["d͡ʒ"]),
    ("y", ["j"]),
    ("x", ["k", "s"]),
]


def _english_fallback_g2p(lemma: str) -> list[str]:
    w = re.sub(r"[^a-z]", "", lemma.lower())
    phones: list[str] = []
    i = 0
    while i < len(w):
        # Preserve prevocalic /ɹ/ in er/ar/or before vowels
        if w[i : i + 2] in {"er", "ar", "or"} and i + 2 < len(w) and w[i + 2] in "aeiouy":
            phones.append("e" if w[i] == "e" else ("ɑː" if w[i] == "a" else "ɔː"))
            phones.append("ɹ")
            i += 2
            continue
        matched = False
        for g, p in _EN_G2P_DIGRAPHS:
            if w.startswith(g, i):
                phones.extend(p)
                i += len(g)
                matched = True
                break
        if not matched:
            phones.append("ɹ" if w[i] == "r" else w[i])
            i += 1
    return phones or ["a"]


_INVARIANT_ANIMATE_PLURALS = {"sheep", "deer", "fish", "species", "series", "aircraft"}


def detect_english_oov_irregulars(lemma: str, pos: UniversalPOS) -> dict[str, str]:
    """Use lemminflect to detect irregular English VBD/NNS inflections on OOV words."""
    w = lemma.strip().lower()
    if not w or not w.isalpha():
        return {}
    try:
        import lemminflect
    except ImportError:
        return {}

    out: dict[str, str] = {}
    if pos == "VERB":
        forms = lemminflect.getInflection(w, tag="VBD")
        if not forms:
            return {}
        cand = forms[0].lower()
        reg_candidates = {f"{w}ed", f"{w}d"}
        if len(w) >= 2 and w.endswith("y") and w[-2] not in "aeiou":
            reg_candidates.add(f"{w[:-1]}ied")
        if len(w) >= 3 and w[-1] not in "aeiouwxy" and w[-2] in "aeiou" and w[-3] not in "aeiou":
            reg_candidates.add(f"{w}{w[-1]}ed")
        if cand not in reg_candidates:
            out["Tense=Past"] = cand
    elif pos == "NOUN":
        forms = lemminflect.getInflection(w, tag="NNS")
        if not forms:
            return {}
        cand = forms[0].lower()
        if cand == w and w not in _INVARIANT_ANIMATE_PLURALS:
            # Skip uncountable/mass nouns whose plural simply equals singular
            return {}
        reg_candidates = {f"{w}s", f"{w}es"}
        if len(w) >= 2 and w.endswith("y") and w[-2] not in "aeiou":
            reg_candidates.add(f"{w[:-1]}ies")
        if cand not in reg_candidates:
            out["Number=Plur"] = cand
    return out


def _apply_sound_chain_to_phones(
    phones: list[str],
    chain: list[str] | None,
    stress_rule: str,
    phonotactics: Any = None,
) -> list[str]:
    out = list(phones)
    if not chain:
        return out
    engine = get_feature_engine()
    for raw_rule in chain:
        for ast_r in parse_sound_rules(raw_rule):
            if isinstance(ast_r, SoundRuleAST):
                out = apply_sound_rule_to_phones(
                    out, ast_r, stress_rule, engine, phonotactics=phonotactics
                )
    return out


def _capitalise_word(word: str, prefix_len: int = 0, skip_prefix: bool = False) -> str:
    """Capitalise `word`, optionally skipping an inflectional prefix or proclitic marker."""
    if not word:
        return word
    if skip_prefix:
        if 0 < prefix_len < len(word):
            for idx in range(prefix_len, len(word)):
                if word[idx].isalpha():
                    return word[:idx] + word[idx].upper() + word[idx + 1 :]
        for sep in ("-", "'"):
            idx_sep = word.find(sep)
            if 0 <= idx_sep <= 3 and idx_sep + 1 < len(word):
                for idx in range(idx_sep + 1, len(word)):
                    if word[idx].isalpha():
                        return word[:idx] + word[idx].upper() + word[idx + 1 :]
    for idx, ch in enumerate(word):
        if ch.isalpha():
            return word[:idx] + ch.upper() + word[idx + 1 :]
    return word[0].upper() + word[1:]


class ConlangGenerator:
    """Realises a SentenceIR into target conlang surface text and IPA."""

    def __init__(self) -> None:
        self._tls = threading.local()

    def _ctx(self) -> dict[str, Any]:
        ctx = getattr(self._tls, "ctx", None)
        if ctx is None:
            ctx = {
                "active_register": None,
                "active_domain_donors": None,
                "active_domain_resolver": None,
                "active_prob_routes": None,
                "active_route_donors": None,
                "active_pron_resolver": None,
                "active_oov_warnings": [],
                "token_prefix_lens": {},
                "on_token_rendered": None,
            }
            self._tls.ctx = ctx
        return ctx

    @property
    def _active_register(self) -> LexicalRegister | None:
        return self._ctx()["active_register"]

    @_active_register.setter
    def _active_register(self, v: LexicalRegister | None) -> None:
        self._ctx()["active_register"] = v

    @property
    def _active_domain_donors(self) -> dict[str, tuple[str, LanguageState, bool]] | None:
        return self._ctx()["active_domain_donors"]

    @_active_domain_donors.setter
    def _active_domain_donors(self, v: dict[str, tuple[str, LanguageState, bool]] | None) -> None:
        self._ctx()["active_domain_donors"] = v

    @property
    def _active_domain_resolver(self) -> DomainResolver | None:
        return self._ctx()["active_domain_resolver"]

    @_active_domain_resolver.setter
    def _active_domain_resolver(self, v: DomainResolver | None) -> None:
        self._ctx()["active_domain_resolver"] = v

    @property
    def _active_prob_routes(self) -> list[ProbabilisticOOVRoute] | None:
        return self._ctx()["active_prob_routes"]

    @_active_prob_routes.setter
    def _active_prob_routes(self, v: list[ProbabilisticOOVRoute] | None) -> None:
        self._ctx()["active_prob_routes"] = v

    @property
    def _active_route_donors(self) -> dict[str, LanguageState] | None:
        return self._ctx()["active_route_donors"]

    @_active_route_donors.setter
    def _active_route_donors(self, v: dict[str, LanguageState] | None) -> None:
        self._ctx()["active_route_donors"] = v

    @property
    def _active_pron_resolver(self) -> PronunciationResolver | None:
        return self._ctx()["active_pron_resolver"]

    @_active_pron_resolver.setter
    def _active_pron_resolver(self, v: PronunciationResolver | None) -> None:
        self._ctx()["active_pron_resolver"] = v

    @property
    def _active_oov_warnings(self) -> list[str]:
        return self._ctx()["active_oov_warnings"]

    @_active_oov_warnings.setter
    def _active_oov_warnings(self, v: list[str]) -> None:
        self._ctx()["active_oov_warnings"] = v

    @property
    def _token_prefix_lens(self) -> dict[str, int]:
        return self._ctx()["token_prefix_lens"]

    @_token_prefix_lens.setter
    def _token_prefix_lens(self, v: dict[str, int]) -> None:
        self._ctx()["token_prefix_lens"] = v

    def generate(
        self,
        ir: SentenceIR,
        target: LanguageState,
        oov_mode: Literal["borrow", "flag", "synthesise"] = "borrow",
        donor_state: LanguageState | None = None,
        declarative_oov_chain: list[str] | None = None,
        manual_tags: dict[str, str] | None = None,
        disambiguation_mode: Literal["interactive", "prompt_payload", "auto"] = "auto",
        oov_cache: dict[str, Lexeme] | None = None,
        source_has_articles: bool = False,
        register: LexicalRegister | None = None,
        domain_donors: dict[str, tuple[str, LanguageState, bool]] | None = None,
        domain_resolver: DomainResolver | None = None,
        probabilistic_routes: list[ProbabilisticOOVRoute] | None = None,
        route_donors: dict[str, LanguageState] | None = None,
        pronunciation_resolver: PronunciationResolver | None = None,
        on_token_rendered: Callable[[RenderedTokenEvent], None] | None = None,
    ) -> TranslationOutput:
        tags = manual_tags or {}
        all_prompts = AsymmetryDetector.detect_for_conlang(
            ir, target, source_has_articles=source_has_articles
        )
        unresolved = [p for p in all_prompts if p.prompt_id not in tags]
        self._active_register = register
        self._active_domain_donors = domain_donors
        self._active_domain_resolver = domain_resolver
        self._active_prob_routes = probabilistic_routes
        self._active_route_donors = route_donors
        self._active_pron_resolver = pronunciation_resolver
        self._active_oov_warnings = []
        self._token_prefix_lens = {}
        self._ctx()["on_token_rendered"] = on_token_rendered
        try:
            if unresolved and disambiguation_mode == "prompt_payload":
                # C2-5: only block translation when at least one prompt is severity="blocking".
                # Silent-default prompts apply recommended defaults automatically for post-review.
                has_blocking = any(p.severity == "blocking" for p in unresolved)
                if has_blocking:
                    preview_ir, _ = apply_manual_tags_to_ir(ir, all_prompts, tags, auto_fallback=True)
                    out = self._realize_ir(
                        preview_ir, target, oov_mode, donor_state, declarative_oov_chain, oov_cache=oov_cache
                    )
                    out.status = "needs_disambiguation"
                    out.unresolved_prompts = unresolved
                    out.applied_tags = dict(tags)
                    return out

            resolved_ir, applied = apply_manual_tags_to_ir(
                ir, all_prompts, tags, auto_fallback=(disambiguation_mode in {"auto", "prompt_payload"} or bool(tags))
            )
            out = self._realize_ir(
                resolved_ir, target, oov_mode, donor_state, declarative_oov_chain, oov_cache=oov_cache
            )
            out.applied_tags = {**tags, **applied}
            if unresolved and disambiguation_mode in {"auto", "prompt_payload"}:
                out.unresolved_prompts = unresolved
            return out
        finally:
            self._active_register = None
            self._active_domain_donors = None
            self._active_domain_resolver = None
            self._active_prob_routes = None
            self._active_route_donors = None
            self._active_pron_resolver = None
            self._active_oov_warnings = []
            self._token_prefix_lens = {}
            self._ctx()["on_token_rendered"] = None

    def _realize_ir(
        self,
        ir: SentenceIR,
        target: LanguageState,
        oov_mode: Literal["borrow", "flag", "synthesise"],
        donor_state: LanguageState | None,
        declarative_oov_chain: list[str] | None,
        oov_cache: dict[str, Lexeme] | None = None,
    ) -> TranslationOutput:
        oov_borrowings: list[str] = []
        oov_records: list[OOVBorrowingRecord] = []
        visited_ids: set[int] = set()
        root = ir.by_id(ir.root_id)
        if root is None:
            return TranslationOutput(text="", ipa="", ir=ir)
        visited_ids.add(root.token_id)

        # Resolve subject agreement features for root verb
        subj = next(
            (t for t in ir.tokens if t.head_id == root.token_id and t.dep_rel in {"nsubj", "nsubj:pass"}),
            None,
        )
        obj = next(
            (t for t in ir.tokens if t.head_id == root.token_id and t.dep_rel == "obj"),
            None,
        )
        is_transitive = obj is not None

        verb_features = dict(root.features)
        subj_lex = self._resolve_lexeme(subj, dict(subj.features), target) if subj is not None else None
        if subj is not None:
            if "Person" in subj.features:
                verb_features["Person"] = subj.features["Person"]
            elif subj.pos in {"NOUN", "PROPN"}:
                verb_features.setdefault("Person", "3")
            if "Number" in subj.features:
                verb_features["Number"] = subj.features["Number"]
            if "Clusivity" in subj.features:
                verb_features["Clusivity"] = subj.features["Clusivity"]
            # Propagate subject nominal class/gender/animacy to verb if paradigm references it (C1-5)
            subj_combined = {**(subj_lex.inherent_features if subj_lex else {}), **subj.features}
            for agr_k in ("Gender", "NounClass", "Animacy"):
                if agr_k in subj_combined and any(
                    agr_k in a.features for p in target.paradigms.values() if p.pos == "VERB" for a in p.affixes
                ):
                    verb_features.setdefault(agr_k, subj_combined[agr_k])

        # Detect reflexive object -> Voice=Refl when target marks reflexive voice (C1-5)
        absorb_refl_obj = False
        if (
            obj is not None
            and (obj.features.get("Reflex") == "Yes" or (obj.source_span or "").lower() in {
                "myself", "yourself", "himself", "herself", "itself", "ourselves", "yourselves", "themselves"
            })
            and (
                self._paradigm_has_feature(target, "VERB", "Voice", "Refl")
                or "Voice=Refl" in target.syntax.analytic_markers
            )
        ):
            verb_features["Voice"] = "Refl"
            absorb_refl_obj = True

        # Polypersonal object indexing (ObjPerson / ObjNumber — C1-5)
        if obj is not None and not absorb_refl_obj:
            verb_features["ObjPerson"] = obj.features.get("Person", "3")
            verb_features["ObjNumber"] = obj.features.get("Number", "Sing")

        # Aspect fallback Prog -> Ipfv and habitual adverb trigger -> Hab (C1-5)
        if (
            verb_features.get("Aspect") == "Prog"
            and not self._paradigm_has_feature(target, "VERB", "Aspect", "Prog")
            and "Aspect=Prog" not in target.syntax.analytic_markers
            and (
                self._paradigm_has_feature(target, "VERB", "Aspect", "Ipfv")
                or "Aspect=Ipfv" in target.syntax.analytic_markers
            )
        ):
            verb_features["Aspect"] = "Ipfv"
        elif "Aspect" not in verb_features and (
            self._paradigm_has_feature(target, "VERB", "Aspect", "Hab")
            or "Aspect=Hab" in target.syntax.analytic_markers
        ):
            if any(
                t.head_id == root.token_id
                and t.dep_rel == "advmod"
                and t.concept_id.split("|", 1)[0].lower() in {"always", "usually", "often"}
                for t in ir.tokens
            ):
                verb_features["Aspect"] = "Hab"

        # Remoteness tense upgrades from lexical adverb cues (C2-2)
        adv_lemmas = {
            t.concept_id.split("|", 1)[0].lower()
            for t in ir.tokens
            if t.dep_rel == "advmod"
        }
        raw_low = (ir.raw_text or "").lower()
        if (
            verb_features.get("Tense") == "Past"
            and (self._paradigm_has_feature(target, "VERB", "Tense", "RemPast") or "Tense=RemPast" in target.syntax.analytic_markers)
            and ("long ago" in raw_low or "formerly" in adv_lemmas or "anciently" in adv_lemmas)
        ):
            verb_features["Tense"] = "RemPast"
        elif (
            verb_features.get("Tense") == "Fut"
            and (self._paradigm_has_feature(target, "VERB", "Tense", "RemFut") or "Tense=RemFut" in target.syntax.analytic_markers)
            and ("someday" in adv_lemmas or "eventually" in adv_lemmas)
        ):
            verb_features["Tense"] = "RemFut"

        # Interrogative mood from punctuation/sentence_type (C1-5)
        if (
            (ir.punctuation == "?" or getattr(ir, "sentence_type", "") == "interrogative")
            and "Mood" not in verb_features
            and (
                self._paradigm_has_feature(target, "VERB", "Mood", "Int")
                or "Mood=Int" in target.syntax.analytic_markers
            )
        ):
            verb_features["Mood"] = "Int"

        # Dedicated prohibitive mood affix when requested (E1-6)
        if ir.is_prohibitive and target.syntax.prohibitive_strategy == "dedicated_affix":
            if self._paradigm_has_feature(target, "VERB", "Mood", "Proh"):
                verb_features["Mood"] = "Proh"

        is_bare_inf = (
            subj is None
            and root.features.get("VerbForm") == "Inf"
            and root.features.get("Tense", "Pres") == "Pres"
            and "Person" not in root.features
            and "Number" not in root.features
            and root.features.get("Mood") != "Imp"
        )
        if is_bare_inf:
            verb_features.pop("Tense", None)
        else:
            verb_features.setdefault("Person", "3")
            verb_features.setdefault("Number", "Sing")
            verb_features.setdefault("Tense", "Pres")

        def _pick_case_for_role(role_name: str, tok_pos: UniversalPOS) -> str:
            chains: dict[str, tuple[str, ...]] = {
                "Recipient": ("Dat", "All"),
                "Beneficiary": ("Ben", "Dat"),
                "Location": ("Loc",),
                "Goal": ("All", "Dat", "Loc"),
                "Source": ("Abl",),
                "Path": ("Perl", "Loc", "Abl"),
                "Instrument": ("Ins",),
                "Comitative": ("Com", "Ins"),
                "Possessor": ("Gen",),
                "Partitive": ("Part", "Gen"),
                "Essive": ("Ess", "Loc", "Nom"),
                "Vocative": ("Voc", "Nom"),
            }
            candidates = chains.get(role_name, ("Abl",))
            for cand_c in candidates:
                if self._paradigm_has_case(target, tok_pos, cand_c):
                    return cand_c
            return candidates[0]

        role_to_case = {
            "Recipient": "Dat",
            "Beneficiary": "Ben",
            "Location": "Loc",
            "Goal": "All",
            "Source": "Abl",
            "Path": "Perl",
            "Instrument": "Ins",
            "Comitative": "Com",
            "Possessor": "Gen",
            "Partitive": "Part",
            "Essive": "Ess",
            "Vocative": "Voc",
        }
        _role_fallback_adp: dict[str, tuple[str, ...]] = {
            "Beneficiary": ("Recipient",),
            "Comitative": ("Instrument",),
            "Goal": ("Location", "Recipient"),
            "Path": ("Location",),
            "Essive": ("Location",),
            "Partitive": ("Possessor", "Source"),
        }

        # Realize Noun Phrases (nsubj, obj, iobj, obl)
        def realize_mod_with_degree(
            mod: TokenIR, m_feats: dict[str, str]
        ) -> list[tuple[str, str, RenderedTokenEvent]]:
            visited_ids.add(mod.token_id)
            deg = mod.features.get("Degree")
            items_m: list[tuple[str, str, RenderedTokenEvent]] = []
            if deg in {"Cmp", "Sup"}:
                m_feats = {**m_feats, "Degree": deg}
                has_synth = self._paradigm_has_feature(target, mod.pos, "Degree", deg)
                if not has_synth:
                    mk_key = f"Degree={deg}"
                    mk_ref = target.syntax.analytic_markers.get(mk_key) or (
                        "more|ADV" if deg == "Cmp" else "most|ADV"
                    )
                    mk_lex = target.find_lexeme_by_id_or_concept(mk_ref)
                    if mk_lex is not None:
                        mk_surf = render_lexeme_surface(target, mk_lex, {}, mk_lex.ipa)
                        items_m.append(
                            (
                                mk_surf,
                                "".join(mk_lex.ipa),
                                RenderedTokenEvent(
                                    surface=mk_surf,
                                    ipa="".join(mk_lex.ipa),
                                    concept_id=mk_key,
                                    pos=mk_lex.pos,
                                    root_label=deg.upper(),
                                    feature_tags=[],
                                    is_analytic_marker=True,
                                ),
                            )
                        )
            items_m.append(
                self._render_token(
                    mod,
                    m_feats,
                    target,
                    oov_mode,
                    donor_state,
                    declarative_oov_chain,
                    oov_borrowings,
                    oov_records=oov_records,
                    oov_cache=oov_cache,
                )
            )
            # Stassen comparison standard (obl:cmp)
            for cmp_std in [c for c in ir.children_of(mod.token_id) if c.dep_rel == "obl:cmp" and c.token_id not in visited_ids]:
                strat = target.syntax.comparison_strategy
                if strat == "ablative":
                    items_m.extend(realize_np(cmp_std, _pick_case_for_role("Source", cmp_std.pos), "Source"))
                elif strat == "locative":
                    items_m.extend(realize_np(cmp_std, _pick_case_for_role("Location", cmp_std.pos), "Location"))
                elif strat == "exceed":
                    ex_ref = target.syntax.analytic_markers.get("Role=Exceed", "exceed|VERB")
                    ex_lex = target.find_lexeme_by_id_or_concept(ex_ref)
                    if ex_lex is not None:
                        ex_surf = render_lexeme_surface(target, ex_lex, {}, ex_lex.ipa)
                        items_m.append(
                            (
                                ex_surf,
                                "".join(ex_lex.ipa),
                                RenderedTokenEvent(
                                    surface=ex_surf,
                                    ipa="".join(ex_lex.ipa),
                                    concept_id="Role=Exceed",
                                    pos=ex_lex.pos,
                                    root_label="EXCEED",
                                    feature_tags=[],
                                    is_analytic_marker=True,
                                ),
                            )
                        )
                    items_m.extend(realize_np(cmp_std, "Acc"))
                else:
                    th_ref = target.syntax.analytic_markers.get("Role=Standard", "than|ADP")
                    th_lex = target.find_lexeme_by_id_or_concept(th_ref)
                    if th_lex is not None:
                        th_surf = render_lexeme_surface(target, th_lex, {}, th_lex.ipa)
                        items_m.append(
                            (
                                th_surf,
                                "".join(th_lex.ipa),
                                RenderedTokenEvent(
                                    surface=th_surf,
                                    ipa="".join(th_lex.ipa),
                                    concept_id="Role=Standard",
                                    pos=th_lex.pos,
                                    root_label="THAN",
                                    feature_tags=[],
                                    is_analytic_marker=True,
                                ),
                            )
                        )
                    items_m.extend(realize_np(cmp_std, "Nom"))
            return items_m

        def realize_np_parts(
            tok: TokenIR, role_case: str, sem_role: str | None = None
        ) -> tuple[list[tuple[str, str, RenderedTokenEvent]], bool]:
            visited_ids.add(tok.token_id)
            tok_feats = dict(tok.features)
            tok_feats.setdefault("Number", "Sing")

            children = [c for c in ir.children_of(tok.token_id) if c.token_id not in visited_ids]
            mods = [c for c in children if c.dep_rel == "amod"]
            nummods = [c for c in children if c.dep_rel == "nummod"]
            compounds = [c for c in children if c.dep_rel == "compound"]
            poss = [c for c in children if c.dep_rel == "nmod:poss"]
            noun_obls = [c for c in children if c.dep_rel in {"obl", "nmod", "appos"}]
            rel_clauses = [c for c in children if c.dep_rel == "acl:relcl"]
            np_conjs = [c for c in children if c.dep_rel == "conj"]
            np_ccs = [c for c in children if c.dep_rel == "cc"]
            explicit_dets = [
                c
                for c in children
                if c.dep_rel == "det" and c.concept_id not in {"the|DET", "a|DET"}
            ]

            # Upgrade Number=Dual/Trial/Paucal from numeral/quantifier children when target marks them (C1-5, C2-2)
            if tok.pos == "NOUN":
                if self._paradigm_has_feature(target, "NOUN", "Number", "Dual") and (
                    any(c.concept_id in {"two|NUM", "2|NUM"} for c in nummods)
                    or any(c.concept_id == "both|DET" for c in explicit_dets)
                ):
                    tok_feats["Number"] = "Dual"
                elif self._paradigm_has_feature(target, "NOUN", "Number", "Trial") and (
                    any(c.concept_id in {"three|NUM", "3|NUM"} for c in nummods)
                ):
                    tok_feats["Number"] = "Trial"
                elif self._paradigm_has_feature(target, "NOUN", "Number", "Paucal") and (
                    any(c.concept_id in {"four|NUM", "4|NUM", "five|NUM", "5|NUM"} for c in nummods)
                    or any(c.concept_id.split("|", 1)[0].lower() in {"few", "several"} for c in (*mods, *explicit_dets))
                ):
                    tok_feats["Number"] = "Paucal"

            if tok.dep_rel == "vocative":
                role_case = _pick_case_for_role("Vocative", tok.pos)
                sem_role = sem_role or "Vocative"

            is_verbless_vocative_appos = (
                tok.dep_rel == "appos" and not any(t.pos == "VERB" for t in ir.tokens)
            )
            non_vocative = (
                tok.dep_rel not in {"vocative", "npadvmod", "discourse"}
                and not is_verbless_vocative_appos
            )
            is_titled_propn = (
                tok.pos == "PROPN"
                and non_vocative
                and any(c.concept_id.split("|", 1)[0].lower() in PERSON_TITLES for c in compounds)
            )
            is_title_head = (
                tok.pos == "NOUN"
                and non_vocative
                and tok.concept_id.split("|", 1)[0].lower() in PERSON_TITLES
                and any(c.pos == "PROPN" and c.dep_rel == "appos" for c in noun_obls)
            )
            comp_title_def = False
            if (
                target.syntax.title_takes_article
                and "Definiteness" not in tok_feats
                and not explicit_dets
                and (is_titled_propn or is_title_head)
            ):
                tok_feats["Definiteness"] = "Def"
                if is_titled_propn and "Definiteness=Def" not in target.syntax.analytic_markers:
                    comp_title_def = True

            if (
                target.syntax.proper_noun_takes_article == "non_vocative"
                and tok.pos == "PROPN"
                and non_vocative
                and "Definiteness" not in tok_feats
                and not explicit_dets
            ):
                tok_feats["Definiteness"] = "Def"

            force_analytic = (
                sem_role is not None
                and tok_feats.get("PossForm") == "Analytic"
                and f"Role={sem_role}" in target.syntax.analytic_markers
            )
            tok_feats["Case"] = role_case
            head_lex = self._resolve_lexeme(tok, tok_feats, target)
            if force_analytic:
                has_morph_case = False
                acc_feats = {**tok_feats, "Case": "Acc"}
                if tok.pos == "PROPN" and head_lex is None:
                    unreg_par = self._unregistered_propn_paradigm(tok, target)
                    if unreg_par is not None and any(a.features.get("Case") == "Acc" for a in unreg_par.affixes):
                        tok_feats["Case"] = "Acc"
                    else:
                        tok_feats["Case"] = "Nom"
                elif self._marks_case_morphologically(target, head_lex, tok.pos, acc_feats, "Acc"):
                    tok_feats["Case"] = "Acc"
                else:
                    tok_feats["Case"] = "Nom"
            elif tok.pos == "PROPN" and head_lex is None:
                unreg_par = self._unregistered_propn_paradigm(tok, target)
                has_morph_case = bool(
                    unreg_par is not None
                    and any(a.features.get("Case") == role_case for a in unreg_par.affixes)
                )
            else:
                has_morph_case = self._marks_case_morphologically(
                    target, head_lex, tok.pos, tok_feats, role_case
                )
                if not has_morph_case and sem_role == "Possessor" and f"Role={sem_role}" in target.syntax.analytic_markers:
                    acc_feats = {**tok_feats, "Case": "Acc"}
                    if self._marks_case_morphologically(target, head_lex, tok.pos, acc_feats, "Acc"):
                        tok_feats["Case"] = "Acc"

            # Resolve noun/pronoun stem (handling calque_phrase overrides)
            head_surf, head_ipa, head_ev = self._render_token(
                tok,
                tok_feats,
                target,
                oov_mode,
                donor_state,
                declarative_oov_chain,
                oov_borrowings,
                oov_records=oov_records,
                oov_cache=oov_cache,
            )

            # Extract head nominal agreement features (Gender, NounClass, Animacy) for NP propagation (C1-5)
            np_agree_feats: dict[str, str] = {}
            head_combined = {**(head_lex.inherent_features if head_lex else {}), **tok_feats}
            for agr_k in ("Gender", "NounClass", "Animacy"):
                if agr_k in head_combined:
                    np_agree_feats[agr_k] = head_combined[agr_k]

            comp_items: list[tuple[str, str, RenderedTokenEvent]] = []
            for comp in compounds:
                visited_ids.add(comp.token_id)
                comp_feats = {"Number": "Sing", "Case": "Nom"}
                if comp_title_def and comp.concept_id.split("|", 1)[0].lower() in PERSON_TITLES:
                    comp_feats["Definiteness"] = "Def"
                comp_items.append(
                    self._render_token(
                        comp,
                        comp_feats,
                        target,
                        oov_mode,
                        donor_state,
                        declarative_oov_chain,
                        oov_borrowings,
                        oov_records=oov_records,
                        oov_cache=oov_cache,
                    )
                )

            num_items: list[tuple[str, str, RenderedTokenEvent]] = []
            for num_tok in nummods:
                visited_ids.add(num_tok.token_id)
                num_items.append(
                    self._render_token(
                        num_tok,
                        {},
                        target,
                        oov_mode,
                        donor_state,
                        declarative_oov_chain,
                        oov_borrowings,
                        oov_records=oov_records,
                        oov_cache=oov_cache,
                    )
                )

            adj_items: list[tuple[str, str, RenderedTokenEvent]] = []
            for mod in mods:
                m_feats = {**np_agree_feats, "Case": role_case, "Number": tok_feats["Number"]}
                adj_items.extend(realize_mod_with_degree(mod, m_feats))

            inline_poss_items: list[tuple[str, str, RenderedTokenEvent]] = []
            prep_poss_items: list[tuple[str, str, RenderedTokenEvent]] = []
            for p_tok in poss:
                p_items, p_used_prep = realize_np_parts(p_tok, "Gen", "Possessor")
                if p_used_prep:
                    prep_poss_items.extend(p_items)
                else:
                    inline_poss_items.extend(p_items)

            post_np_items: list[tuple[str, str, RenderedTokenEvent]] = []
            for nobl in noun_obls:
                if nobl.dep_rel == "appos":
                    n_items, _ = realize_np_parts(nobl, role_case)
                else:
                    n_role = nobl.semantic_role or "Location"
                    n_case = role_to_case.get(n_role, "Abl")
                    n_items, _ = realize_np_parts(nobl, n_case, n_role)
                post_np_items.extend(n_items)

            # Determiner particle: explicit demonstratives/quantifiers first, else analytic Definiteness
            det_items: list[tuple[str, str, RenderedTokenEvent]] = []
            if explicit_dets:
                for d_tok in explicit_dets:
                    visited_ids.add(d_tok.token_id)
                    d_feats = {**np_agree_feats, "Case": role_case, "Number": tok_feats["Number"]}
                    det_items.append(
                        self._render_token(
                            d_tok,
                            d_feats,
                            target,
                            oov_mode,
                            donor_state,
                            declarative_oov_chain,
                            oov_borrowings,
                            oov_records=oov_records,
                            oov_cache=oov_cache,
                        )
                    )
            else:
                def_val = tok_feats.get("Definiteness")
                num_val = tok_feats.get("Number", "Sing")
                allow_article_with_poss = (
                    not inline_poss_items or target.syntax.possessive_cooccurs_with_article
                )
                det_id: str | None = None
                if allow_article_with_poss and def_val and def_val != "Bare":
                    if def_val == "Ind" and num_val == "Plur":
                        det_id = target.syntax.analytic_markers.get("Definiteness=Ind|Number=Plur")
                        if det_id is None and target.syntax.indefinite_article_in_plural:
                            det_id = target.syntax.analytic_markers.get("Definiteness=Ind")
                    else:
                        det_id = (
                            target.syntax.analytic_markers.get(f"Definiteness={def_val}|Number={num_val}")
                            or target.syntax.analytic_markers.get(f"Definiteness={def_val}")
                        )
                if det_id is not None:
                    det_lex = target.find_lexeme_by_id_or_concept(det_id, pos="DET")
                    if det_lex:
                        det_feats = {**np_agree_feats, "Case": role_case, "Number": num_val}
                        det_par = target.get_paradigm("DET", det_lex.inflection_class)
                        d_feat_tags: list[str] = []
                        if det_par is not None:
                            d_prefs, d_stem, d_sufs, d_feat_tags = det_par.inflect_parts(det_lex, det_feats)
                            d_ipa_list = d_prefs + d_stem + d_sufs
                        else:
                            d_irreg = resolve_irregular_form(det_lex, det_feats)
                            if d_irreg is not None:
                                d_ipa_list = d_irreg[0]
                                d_feat_tags = list(d_irreg[1])
                            else:
                                d_ipa_list = list(det_lex.ipa)
                        d_surf = render_lexeme_surface(target, det_lex, det_feats, d_ipa_list)
                        d_tag = "DEF" if def_val == "Def" else "INDF"
                        det_items.append(
                            (
                                d_surf,
                                "".join(d_ipa_list),
                                RenderedTokenEvent(
                                    surface=d_surf,
                                    ipa="".join(d_ipa_list),
                                    concept_id=det_id,
                                    pos="DET",
                                    root_label=d_tag,
                                    feature_tags=d_feat_tags,
                                    is_analytic_marker=True,
                                ),
                            )
                        )

            core_np: list[tuple[str, str, RenderedTokenEvent]] = comp_items + [(head_surf, head_ipa, head_ev)]
            if target.syntax.adj_noun_order == "adj_noun":
                core_np = adj_items + core_np
            else:
                core_np = core_np + adj_items

            if num_items:
                if target.syntax.num_noun_order == "noun_num":
                    core_np = core_np + num_items
                else:
                    core_np = num_items + core_np

            if inline_poss_items:
                if target.syntax.genitive_order == "possessor_possessed":
                    core_np = inline_poss_items + core_np
                else:
                    core_np = core_np + inline_poss_items

            if det_items:
                if target.syntax.det_noun_order == "det_noun":
                    core_np = det_items + core_np
                else:
                    core_np = core_np + det_items

            if rel_clauses:
                rc_items: list[tuple[str, str, RenderedTokenEvent]] = []
                for rc_tok in rel_clauses:
                    if rc_tok.token_id not in visited_ids:
                        rc_items.extend(realize_clause(rc_tok, is_main=False, rel_head=tok))
                if target.syntax.rel_clause_order == "rel_n":
                    core_np = rc_items + core_np
                else:
                    core_np = core_np + rc_items

            if prep_poss_items:
                core_np = core_np + prep_poss_items
            if post_np_items:
                core_np = core_np + post_np_items

            # NP coordination (conj + cc) propagating role_case (E1-6)
            if np_conjs:
                cc_items: list[tuple[str, str, RenderedTokenEvent]] = []
                for cc_tok in np_ccs:
                    visited_ids.add(cc_tok.token_id)
                    coord_ref = target.syntax.analytic_markers.get("Coord=NP")
                    cc_lex = (
                        target.find_lexeme_by_id_or_concept(coord_ref, pos="CCONJ")
                        if coord_ref
                        else None
                    )
                    if cc_lex is not None:
                        cc_surf = render_lexeme_surface(target, cc_lex, {}, cc_lex.ipa)
                        cc_items.append(
                            (
                                cc_surf,
                                "".join(cc_lex.ipa),
                                RenderedTokenEvent(
                                    surface=cc_surf,
                                    ipa="".join(cc_lex.ipa),
                                    concept_id="Coord=NP",
                                    pos=cc_lex.pos,
                                    root_label="AND",
                                    feature_tags=[],
                                    is_analytic_marker=True,
                                ),
                            )
                        )
                    else:
                        cc_items.append(
                            self._render_token(
                                cc_tok,
                                {},
                                target,
                                oov_mode,
                                donor_state,
                                declarative_oov_chain,
                                oov_borrowings,
                                oov_records=oov_records,
                                oov_cache=oov_cache,
                            )
                        )
                for cj_tok in np_conjs:
                    if cj_tok.token_id not in visited_ids:
                        if cc_items:
                            core_np = core_np + cc_items
                            cc_items = []
                        core_np = core_np + realize_np(cj_tok, role_case, sem_role)

            # Adposition compensation if semantic_role isn't covered by synthetic/irregular case
            used_preposition = False
            if sem_role and sem_role != "Vocative" and not has_morph_case:
                prep_lemma = tok_feats.get("Prep")
                adp_lex: Lexeme | None = None
                adp_concept_key = f"Role={sem_role}"
                if prep_lemma:
                    adp_lex = target.find_lexeme_by_id_or_concept(f"{prep_lemma}|ADP", pos="ADP")
                    if adp_lex is not None:
                        adp_concept_key = f"{prep_lemma}|ADP"
                if adp_lex is None:
                    for role_cand in (sem_role, *_role_fallback_adp.get(sem_role, ())):
                        adp_ref = target.syntax.analytic_markers.get(f"Role={role_cand}")
                        if adp_ref:
                            found_adp = target.find_lexeme_by_id_or_concept(adp_ref, pos="ADP")
                            if found_adp is not None:
                                adp_lex = found_adp
                                adp_concept_key = f"Role={role_cand}"
                                break
                if adp_lex is not None:
                    a_surf = render_lexeme_surface(target, adp_lex, {}, adp_lex.ipa)
                    r_lbl = prep_lemma.upper() if (prep_lemma and adp_concept_key != f"Role={sem_role}") else sem_role[:3].upper()
                    a_item = (
                        a_surf,
                        "".join(adp_lex.ipa),
                        RenderedTokenEvent(
                            surface=a_surf,
                            ipa="".join(adp_lex.ipa),
                            concept_id=adp_concept_key,
                            pos="ADP",
                            root_label=r_lbl,
                            feature_tags=[],
                            is_analytic_marker=True,
                        ),
                    )
                    if target.syntax.adposition_order == "preposition":
                        core_np = [a_item] + core_np
                        used_preposition = True
                    else:
                        core_np = core_np + [a_item]

            return core_np, used_preposition

        def realize_np(tok: TokenIR, role_case: str, sem_role: str | None = None) -> list[tuple[str, str, RenderedTokenEvent]]:
            items, _ = realize_np_parts(tok, role_case, sem_role)
            return items

        # Determine core case labels under nom_acc vs erg_abs
        if target.syntax.alignment == "erg_abs":
            subj_case = "Erg" if is_transitive else "Abs"
            obj_case = "Abs"
        else:
            subj_case = "Nom"
            obj_case = "Acc"

        # Recursive clause realiser supporting main, ccomp/xcomp, advcl, acl:relcl, conj/cc (E1-6)
        def _need_resumptive(rel_role: str) -> bool:
            cutoff = target.syntax.resumptive_cutoff
            if cutoff == "none":
                return False
            if cutoff == "all":
                return True
            if cutoff == "direct_object":
                return rel_role in {"direct_object", "oblique"}
            return rel_role == "oblique"

        def _make_resumptive_pron(head_tok: TokenIR, case_name: str) -> list[tuple[str, str, RenderedTokenEvent]]:
            g_val = head_tok.features.get("Gender")
            n_val = head_tok.features.get("Number", "Sing")
            if n_val in {"Plur", "Dual", "Trial", "Paucal"}:
                p_cid = "they|PRON"
            elif g_val == "Fem":
                p_cid = "she|PRON"
            elif g_val == "Masc":
                p_cid = "he|PRON"
            else:
                p_cid = "it|PRON"
            if not target.find_lexemes_by_concept(p_cid, pos="PRON"):
                for fallback_cid in ("he|PRON", "she|PRON", "it|PRON", "they|PRON"):
                    if target.find_lexemes_by_concept(fallback_cid, pos="PRON"):
                        p_cid = fallback_cid
                        break
            rt = TokenIR(
                token_id=-99,
                concept_id=p_cid,
                pos="PRON",
                features={"Person": "3", "Number": n_val, "Case": case_name},
            )
            return [
                self._render_token(
                    rt,
                    {"Person": "3", "Number": n_val, "Case": case_name},
                    target,
                    oov_mode,
                    donor_state,
                    declarative_oov_chain,
                    oov_borrowings,
                    oov_records=oov_records,
                    oov_cache=oov_cache,
                )
            ]

        # Adverbs modifying verb (preserving nested advmod chains such as "over there")
        def realize_adv(tok: TokenIR) -> list[tuple[str, str, RenderedTokenEvent]]:
            visited_ids.add(tok.token_id)
            children = [
                c
                for c in ir.children_of(tok.token_id)
                if c.token_id not in visited_ids and c.dep_rel in {"advmod", "fixed", "flat"}
            ]
            pre_mods = [c for c in children if c.token_id < tok.token_id]
            post_mods = [c for c in children if c.token_id >= tok.token_id]
            items: list[tuple[str, str, RenderedTokenEvent]] = []
            for m in sorted(pre_mods, key=lambda x: x.token_id):
                items.extend(realize_adv(m))
            items.append(
                self._render_token(
                    tok,
                    {},
                    target,
                    oov_mode,
                    donor_state,
                    declarative_oov_chain,
                    oov_borrowings,
                    oov_records=oov_records,
                    oov_cache=oov_cache,
                )
            )
            for m in sorted(post_mods, key=lambda x: x.token_id):
                items.extend(realize_adv(m))
            return items

        def realize_clause(
            c_root: TokenIR,
            *,
            is_main: bool = False,
            rel_head: TokenIR | None = None,
            main_parts: tuple[
                list[tuple[str, str, RenderedTokenEvent]],
                list[tuple[str, str, RenderedTokenEvent]],
                list[tuple[str, str, RenderedTokenEvent]],
                list[tuple[str, str, RenderedTokenEvent]],
                list[tuple[str, str, RenderedTokenEvent]],
                list[tuple[str, str, RenderedTokenEvent]],
            ]
            | None = None,
        ) -> list[tuple[str, str, RenderedTokenEvent]]:
            visited_ids.add(c_root.token_id)
            c_children = [c for c in ir.children_of(c_root.token_id) if c.token_id not in visited_ids]
            c_marks = [c for c in c_children if c.dep_rel == "mark"]
            c_subj = next((c for c in c_children if c.dep_rel in {"nsubj", "nsubj:pass"}), None)
            c_obj = next((c for c in c_children if c.dep_rel == "obj"), None)
            c_comps = [c for c in c_children if c.dep_rel in {"acomp", "attr", "oprd"}]
            c_obls = [c for c in c_children if c.dep_rel in {"iobj", "obl", "vocative"}]
            c_advs = [c for c in c_children if c.dep_rel == "advmod"]
            c_modals = [c for c in c_children if c.dep_rel == "aux" and c.pos == "AUX"]
            c_ccomps = [c for c in c_children if c.dep_rel in {"ccomp", "xcomp"}]
            c_advcls = [c for c in c_children if c.dep_rel == "advcl"]
            c_conjs = [c for c in c_children if c.dep_rel == "conj" and c.pos in {"VERB", "AUX"}]
            c_ccs = [c for c in c_children if c.dep_rel == "cc"]

            # Subordinator / complementiser markers (keep 'that', 'because', 'if', 'when', etc.)
            mark_items: list[tuple[str, str, RenderedTokenEvent]] = []
            for mk in c_marks:
                visited_ids.add(mk.token_id)
                if mk.concept_id == "to|PART" and c_root.dep_rel == "xcomp":
                    continue
                mark_items.append(
                    self._render_token(
                        mk,
                        {},
                        target,
                        oov_mode,
                        donor_state,
                        declarative_oov_chain,
                        oov_borrowings,
                        oov_records=oov_records,
                        oov_cache=oov_cache,
                    )
                )

            c_vf = verb_features if is_main else dict(c_root.features)
            c_subj_lex = (
                self._resolve_lexeme(c_subj, dict(c_subj.features), target) if c_subj is not None else None
            )
            if not is_main:
                if c_subj is not None:
                    if "Person" in c_subj.features:
                        c_vf["Person"] = c_subj.features["Person"]
                    elif c_subj.pos in {"NOUN", "PROPN"}:
                        c_vf.setdefault("Person", "3")
                    if "Number" in c_subj.features:
                        c_vf["Number"] = c_subj.features["Number"]
                c_vf.setdefault("Person", "3")
                c_vf.setdefault("Number", "Sing")
                c_vf.setdefault("Tense", "Pres")

            if is_main and main_parts is not None:
                c_subj_case, c_obj_case = subj_case, obj_case
                c_subj_phrase, c_obj_phrase = main_parts[0], main_parts[1]
            else:
                if target.syntax.alignment == "erg_abs":
                    c_subj_case = "Erg" if c_obj is not None else "Abs"
                    c_obj_case = "Abs"
                else:
                    c_subj_case = "Nom"
                    c_obj_case = "Acc"

                # Handle relativiser / resumptive cutoff (Keenan-Comrie) inside acl:relcl
                rel_gap_role = "subject"
                if rel_head is not None and c_subj is not None and c_subj.features.get("PronType") == "Rel":
                    rel_gap_role = "subject"
                    visited_ids.add(c_subj.token_id)
                    c_subj_phrase = (
                        _make_resumptive_pron(rel_head, c_subj_case)
                        if _need_resumptive("subject")
                        else []
                    )
                elif c_subj is not None:
                    skip_p = (
                        target.syntax.pro_drop
                        and c_subj.pos == "PRON"
                        and c_subj.features.get("Focus") != "Contrastive"
                    )
                    if skip_p:
                        visited_ids.add(c_subj.token_id)
                        c_subj_phrase = []
                    else:
                        c_subj_phrase = realize_np(c_subj, c_subj_case)
                else:
                    c_subj_phrase = []

                if rel_head is not None and c_obj is not None and c_obj.features.get("PronType") == "Rel":
                    rel_gap_role = "direct_object"
                    visited_ids.add(c_obj.token_id)
                    c_obj_phrase = (
                        _make_resumptive_pron(rel_head, c_obj_case)
                        if _need_resumptive("direct_object")
                        else []
                    )
                elif c_obj is not None:
                    c_obj_phrase = realize_np(c_obj, c_obj_case)
                else:
                    c_obj_phrase = []

                if rel_head is not None and rel_gap_role == "subject":
                    for ob in c_obls:
                        if ob.features.get("PronType") == "Rel":
                            rel_gap_role = "oblique"
                            visited_ids.add(ob.token_id)
                            if _need_resumptive("oblique"):
                                c_role = ob.semantic_role or "Location"
                                c_obls = [x for x in c_obls if x.token_id != ob.token_id]
                                c_obj_phrase = c_obj_phrase + _make_resumptive_pron(
                                    rel_head, _pick_case_for_role(c_role, ob.pos)
                                )
                            break

            # Clausal complements (ccomp/xcomp) fit inside the O slot
            ccomp_items: list[tuple[str, str, RenderedTokenEvent]] = []
            for cc_cl in c_ccomps:
                if cc_cl.token_id not in visited_ids:
                    ccomp_items.extend(realize_clause(cc_cl, is_main=False))

            # Complements (with Degree/Stassen support on ADJ acomp)
            c_subj_agree: dict[str, str] = {}
            if c_subj is not None:
                sc_m = {**(c_subj_lex.inherent_features if c_subj_lex else {}), **c_subj.features}
                for ak in ("Gender", "NounClass", "Animacy", "Number"):
                    if ak in sc_m:
                        c_subj_agree[ak] = sc_m[ak]

            c_comp_phrases: list[tuple[str, str, RenderedTokenEvent]] = []
            if is_main and main_parts is not None:
                c_comp_phrases = main_parts[2]
            else:
                for ct in c_comps:
                    if ct.pos in {"NOUN", "PRON", "PROPN"}:
                        c_comp_phrases.extend(realize_np(ct, c_subj_case))
                    else:
                        cf = {**c_subj_agree, "Case": c_subj_case} if ct.pos == "ADJ" else {}
                        c_comp_phrases.extend(realize_mod_with_degree(ct, cf))

            c_obl_phrases: list[tuple[str, str, RenderedTokenEvent]] = []
            if is_main and main_parts is not None:
                c_obl_phrases = main_parts[3]
            else:
                for ot in c_obls:
                    if ot.token_id in visited_ids:
                        continue
                    role_o = "Vocative" if ot.dep_rel == "vocative" else (
                        ot.semantic_role or ("Recipient" if ot.dep_rel == "iobj" else "Location")
                    )
                    c_obl_phrases.extend(realize_np(ot, _pick_case_for_role(role_o, ot.pos), role_o))

            c_adv_items: list[tuple[str, str, RenderedTokenEvent]] = []
            if is_main and main_parts is not None:
                c_adv_items = main_parts[4]
            else:
                for av in c_advs:
                    if av.token_id not in visited_ids:
                        c_adv_items.extend(realize_adv(av))

            if is_main and main_parts is not None:
                c_verb_phrase = main_parts[5]
            else:
                for ma in c_modals:
                    visited_ids.add(ma.token_id)
                c_verb_phrase = self._render_verb_cluster(
                    c_root,
                    c_vf,
                    target,
                    oov_mode,
                    donor_state,
                    declarative_oov_chain,
                    oov_borrowings,
                    oov_records=oov_records,
                    oov_cache=oov_cache,
                    modal_auxs=c_modals,
                )

            eff_obj = (c_obj_phrase + ccomp_items) if (c_obj_phrase or ccomp_items) else c_comp_phrases

            # Polar question inversion strategy (E1-6)
            if (
                is_main
                and ir.question_type == "polar"
                and target.syntax.polar_q_strategy == "inversion"
            ):
                local_items: list[tuple[str, str, RenderedTokenEvent]] = (
                    c_verb_phrase + c_subj_phrase + eff_obj
                )
            else:
                order_s = target.syntax.clause_order
                cmap = {"S": c_subj_phrase, "O": eff_obj, "V": c_verb_phrase}
                local_items = []
                for ch in order_s:
                    local_items.extend(cmap.get(ch, []))

            if (c_obj_phrase or ccomp_items) and c_comp_phrases:
                local_items.extend(c_comp_phrases)
            local_items.extend(c_obl_phrases)
            local_items.extend(c_adv_items)

            # Subordinate adverbial clauses (advcl)
            for avcl in c_advcls:
                if avcl.token_id not in visited_ids:
                    local_items.extend(realize_clause(avcl, is_main=False))

            # Wh-fronting strategy (E1-6)
            if is_main and ir.question_type == "wh" and target.syntax.wh_strategy == "fronting":
                wh_items = [
                    it
                    for it in local_items
                    if it[2].concept_id.split("|", 1)[0].lower() in {
                        "who", "what", "where", "when", "why", "how", "which", "whom", "whose"
                    }
                ]
                if wh_items:
                    wh_set = {id(it) for it in wh_items}
                    local_items = wh_items + [it for it in local_items if id(it) not in wh_set]

            # Polar question particle strategy (E1-6)
            if is_main and ir.question_type == "polar" and not self._paradigm_has_feature(
                target, "VERB", "Mood", "Int"
            ):
                strat_q = target.syntax.polar_q_strategy
                if strat_q in {"particle_initial", "particle_final"}:
                    q_ref = target.syntax.analytic_markers.get("Mood=Int", "q_part|PART")
                    q_lex = target.find_lexeme_by_id_or_concept(q_ref)
                    if q_lex is not None:
                        q_surf = render_lexeme_surface(target, q_lex, {}, q_lex.ipa)
                        q_item = (
                            q_surf,
                            "".join(q_lex.ipa),
                            RenderedTokenEvent(
                                surface=q_surf,
                                ipa="".join(q_lex.ipa),
                                concept_id="Mood=Int",
                                pos=q_lex.pos,
                                root_label="Q",
                                feature_tags=[],
                                is_analytic_marker=True,
                            ),
                        )
                        if strat_q == "particle_initial":
                            local_items = [q_item] + local_items
                        else:
                            local_items = local_items + [q_item]

            # Dedicated prohibitive particle when requested (E1-6)
            if is_main and ir.is_prohibitive and target.syntax.prohibitive_strategy == "dedicated_particle":
                proh_ref = target.syntax.analytic_markers.get("Mood=Imp|Polarity=Neg")
                if proh_ref:
                    p_lex = target.find_lexeme_by_id_or_concept(proh_ref)
                    if p_lex is not None:
                        p_surf = render_lexeme_surface(target, p_lex, {}, p_lex.ipa)
                        p_item = (
                            p_surf,
                            "".join(p_lex.ipa),
                            RenderedTokenEvent(
                                surface=p_surf,
                                ipa="".join(p_lex.ipa),
                                concept_id="Mood=Imp|Polarity=Neg",
                                pos=p_lex.pos,
                                root_label="PROH",
                                feature_tags=[],
                                is_analytic_marker=True,
                            ),
                        )
                        local_items = [p_item] + [it for it in local_items if it[2].root_label != "NEG"]

            if mark_items:
                local_items = mark_items + local_items

            # Coordinated clauses (conj + cc) using Coord=Clause or cc token (E1-6)
            if c_conjs:
                cc_cl_items: list[tuple[str, str, RenderedTokenEvent]] = []
                for cc_tok in c_ccs:
                    visited_ids.add(cc_tok.token_id)
                    cl_coord_ref = target.syntax.analytic_markers.get("Coord=Clause")
                    cc_cl_lex = (
                        target.find_lexeme_by_id_or_concept(cl_coord_ref, pos="CCONJ")
                        if cl_coord_ref
                        else None
                    )
                    if cc_cl_lex is not None:
                        cl_surf = render_lexeme_surface(target, cc_cl_lex, {}, cc_cl_lex.ipa)
                        cc_cl_items.append(
                            (
                                cl_surf,
                                "".join(cc_cl_lex.ipa),
                                RenderedTokenEvent(
                                    surface=cl_surf,
                                    ipa="".join(cc_cl_lex.ipa),
                                    concept_id="Coord=Clause",
                                    pos=cc_cl_lex.pos,
                                    root_label="AND",
                                    feature_tags=[],
                                    is_analytic_marker=True,
                                ),
                            )
                        )
                    else:
                        cc_cl_items.append(
                            self._render_token(
                                cc_tok,
                                {},
                                target,
                                oov_mode,
                                donor_state,
                                declarative_oov_chain,
                                oov_borrowings,
                                oov_records=oov_records,
                                oov_cache=oov_cache,
                            )
                        )
                for cj_cl in c_conjs:
                    if cj_cl.token_id not in visited_ids:
                        if cc_cl_items:
                            local_items = local_items + cc_cl_items
                            cc_cl_items = []
                        local_items = local_items + realize_clause(cj_cl, is_main=False)

            return local_items

        # Subject & object resolved in original order (subj -> obj -> comp -> obl -> adv -> verb)
        subj_phrase: list[tuple[str, str, RenderedTokenEvent]] = []
        if subj is not None:
            skip_pro = (
                target.syntax.pro_drop
                and subj.pos == "PRON"
                and subj.features.get("Focus") != "Contrastive"
            )
            if skip_pro:
                visited_ids.add(subj.token_id)
            else:
                subj_phrase = realize_np(subj, subj_case)

        if obj is not None and absorb_refl_obj:
            visited_ids.add(obj.token_id)
            obj_phrase: list[tuple[str, str, RenderedTokenEvent]] = []
        else:
            obj_phrase = realize_np(obj, obj_case) if obj is not None else []

        # Predicate complements (copular acomp/attr/oprd) with subject agreement (C1-5, E1-5)
        subj_agree_feats: dict[str, str] = {}
        if subj is not None:
            sc_map = {**(subj_lex.inherent_features if subj_lex else {}), **subj.features}
            for agr_k in ("Gender", "NounClass", "Animacy", "Number"):
                if agr_k in sc_map:
                    subj_agree_feats[agr_k] = sc_map[agr_k]

        comp_phrases: list[tuple[str, str, RenderedTokenEvent]] = []
        for t in ir.tokens:
            if t.head_id == root.token_id and t.dep_rel in {"acomp", "attr", "oprd"}:
                if t.pos in {"NOUN", "PRON", "PROPN"}:
                    comp_phrases.extend(realize_np(t, subj_case))
                else:
                    c_feats = {**subj_agree_feats, "Case": subj_case} if t.pos == "ADJ" else {}
                    comp_phrases.extend(realize_mod_with_degree(t, c_feats))

        # Obliques, vocatives & iobjs
        obl_phrases: list[tuple[str, str, RenderedTokenEvent]] = []
        for t in ir.tokens:
            if t.head_id == root.token_id and t.dep_rel in {"iobj", "obl", "vocative"}:
                if t.dep_rel == "vocative":
                    role = "Vocative"
                else:
                    role = t.semantic_role or ("Recipient" if t.dep_rel == "iobj" else "Location")
                c_name = _pick_case_for_role(role, t.pos)
                obl_phrases.extend(realize_np(t, c_name, role))

        adv_items: list[tuple[str, str, RenderedTokenEvent]] = []
        for t in ir.tokens:
            if t.head_id == root.token_id and t.dep_rel == "advmod" and t.token_id not in visited_ids:
                adv_items.extend(realize_adv(t))

        # Render Verb (handling calque_phrase overrides + modal/analytic TAMV + negation)
        modal_auxs = [
            t
            for t in ir.tokens
            if t.head_id == root.token_id and t.dep_rel == "aux" and t.pos == "AUX"
        ]
        for ma in modal_auxs:
            visited_ids.add(ma.token_id)
        # If target marks Mood=Cond (synthetically or analytically), consume English 'would|AUX' (C1-5)
        if any(ma.concept_id == "would|AUX" for ma in modal_auxs) and (
            self._paradigm_has_feature(target, "VERB", "Mood", "Cond")
            or "Mood=Cond" in target.syntax.analytic_markers
        ):
            verb_features["Mood"] = "Cond"
            modal_auxs = [ma for ma in modal_auxs if ma.concept_id != "would|AUX"]

        verb_phrase: list[tuple[str, str, RenderedTokenEvent]] = self._render_verb_cluster(
            root,
            verb_features,
            target,
            oov_mode,
            donor_state,
            declarative_oov_chain,
            oov_borrowings,
            oov_records=oov_records,
            oov_cache=oov_cache,
            modal_auxs=modal_auxs,
        )

        # Order main clause (and recursively embedded/coordinated clauses)
        clause_items: list[tuple[str, str, RenderedTokenEvent]] = realize_clause(
            root,
            is_main=True,
            main_parts=(subj_phrase, obj_phrase, comp_phrases, obl_phrases, adv_items, verb_phrase),
        )

        # Top-down zero-drop safety sweep: render parents before dependents (prevents duplicate compounds)
        while True:
            remaining = [t for t in ir.tokens if t.token_id not in visited_ids]
            if not remaining:
                break
            next_tok = next(
                (t for t in remaining if t.head_id < 0 or t.head_id in visited_ids),
                remaining[0],
            )
            if next_tok.pos in {"NOUN", "PRON", "PROPN"}:
                role = next_tok.semantic_role
                c_name = role_to_case.get(role or "", "Acc")
                clause_items.extend(realize_np(next_tok, c_name, role))
            else:
                visited_ids.add(next_tok.token_id)
                clause_items.append(
                    self._render_token(
                        next_tok,
                        dict(next_tok.features),
                        target,
                        oov_mode,
                        donor_state,
                        declarative_oov_chain,
                        oov_borrowings,
                        oov_records=oov_records,
                        oov_cache=oov_cache,
                    )
                )

        # Phrase-domain tone sandhi across rendered clause items (E2-1)
        if clause_items and any(r.domain == "phrase" for r in target.phonology.prosody.tone_sandhi_rules):
            eng_ts = get_feature_engine()
            seg_words = [
                IPASegmenter.segment(ip, diphthongs=target.phonology.diphthongs) if ip else []
                for _, ip, _ in clause_items
            ]
            sandhi_words = apply_phrase_tone_sandhi(
                seg_words, target.phonology.prosody.tone_sandhi_rules, eng_ts
            )
            updated_items: list[tuple[str, str, RenderedTokenEvent]] = []
            for (orig_w, orig_ip, ev), old_p, new_p in zip(clause_items, seg_words, sandhi_words):
                if new_p != old_p and new_p:
                    new_ip = target.phonology.format_ipa(new_p)
                    new_w = target.phonology.ipa_to_orthography(new_p)
                    if orig_w and orig_w[0].isupper() and new_w:
                        new_w = new_w[0].upper() + new_w[1:]
                    ev = ev.model_copy(update={"surface": new_w, "ipa": new_ip})
                    updated_items.append((new_w, new_ip, ev))
                else:
                    updated_items.append((orig_w, orig_ip, ev))
            clause_items = updated_items

        words = [w for w, _, _ in clause_items if w]
        ipas = [ip for _, ip, _ in clause_items if ip]
        cb = self._ctx().get("on_token_rendered")
        if cb is not None:
            for _, _, ev in clause_items:
                if ev.root_label or ev.surface:
                    cb(ev)

        cap_policy = target.phonology.capitalisation
        skip_pref = target.phonology.capitalise_after_prefix
        if words and cap_policy in {"sentence_and_proper", "all_nouns", "sentence_only"}:
            if (
                skip_pref
                and len(words) >= 2
                and words[0].startswith("'")
                and 2 <= len(words[0]) <= 3
                and words[0][1:].isalpha()
            ):
                p_len_1 = self._token_prefix_lens.get(words[1], 0)
                words[1] = _capitalise_word(words[1], prefix_len=p_len_1, skip_prefix=True)
            else:
                p_len_0 = self._token_prefix_lens.get(words[0], 0)
                words[0] = _capitalise_word(words[0], prefix_len=p_len_0, skip_prefix=skip_pref)

        text_out = " ".join(words)
        if text_out:
            text_out = text_out + ir.punctuation

        warnings_out: list[str] = list(dict.fromkeys(self._active_oov_warnings))
        if self._active_domain_resolver is not None:
            for w in self._active_domain_resolver.warnings:
                if w not in warnings_out:
                    warnings_out.append(w)
        if self._active_pron_resolver is not None:
            for w in self._active_pron_resolver.warnings:
                if w not in warnings_out:
                    warnings_out.append(w)

        return TranslationOutput(
            status="complete",
            text=text_out,
            ipa=f"/{' '.join(ipas)}/" if ipas else "",
            ir=ir,
            oov_borrowings=oov_borrowings,
            oov_records=oov_records,
            warnings=warnings_out,
        )

    def _render_verb_cluster(
        self,
        root: TokenIR,
        verb_features: dict[str, str],
        target: LanguageState,
        oov_mode: Literal["borrow", "flag", "synthesise"],
        donor_state: LanguageState | None,
        declarative_oov_chain: list[str] | None,
        oov_borrowings: list[str],
        oov_records: list[OOVBorrowingRecord] | None = None,
        oov_cache: dict[str, Lexeme] | None = None,
        modal_auxs: list[TokenIR] | None = None,
    ) -> list[tuple[str, str, RenderedTokenEvent]]:
        cluster: list[tuple[str, str, RenderedTokenEvent]] = []

        # Check calque_phrase override (e.g. understand -> stand + under)
        ov = target.overrides.get(root.concept_id)
        if ov and ov.kind == "calque_phrase" and ov.calque_template:
            head_cid = ov.calque_template[0]
            mod_cids = ov.calque_template[1:]
            head_tok = root.model_copy(update={"concept_id": head_cid})
            cluster.append(
                self._render_token(
                    head_tok,
                    verb_features,
                    target,
                    oov_mode,
                    donor_state,
                    declarative_oov_chain,
                    oov_borrowings,
                    oov_records=oov_records,
                    oov_cache=oov_cache,
                )
            )
            for mc in mod_cids:
                m_pos: UniversalPOS = mc.split("|")[1] if "|" in mc else "ADV"  # type: ignore[assignment]
                m_tok = TokenIR(token_id=-1, concept_id=mc, pos=m_pos)
                cluster.append(
                    self._render_token(
                        m_tok,
                        {},
                        target,
                        oov_mode,
                        donor_state,
                        declarative_oov_chain,
                        oov_borrowings,
                        oov_records=oov_records,
                        oov_cache=oov_cache,
                    )
                )
        elif modal_auxs:
            modal_items = [
                self._render_token(
                    m_tok,
                    {},
                    target,
                    oov_mode,
                    donor_state,
                    declarative_oov_chain,
                    oov_borrowings,
                    oov_records=oov_records,
                    oov_cache=oov_cache,
                )
                for m_tok in modal_auxs
            ]
            main_feats = {k: v for k, v in verb_features.items() if k != "Tense"}
            main_item = self._render_token(
                root,
                main_feats,
                target,
                oov_mode,
                donor_state,
                declarative_oov_chain,
                oov_borrowings,
                oov_records=oov_records,
                oov_cache=oov_cache,
            )
            if target.syntax.aux_verb_order == "aux_verb":
                cluster = modal_items + [main_item]
            else:
                cluster = [main_item] + modal_items
        else:
            # Analytic future auxiliary if not covered by synthetic paradigm affix
            tense = verb_features.get("Tense", "Pres")
            if (
                tense != "Pres"
                and f"Tense={tense}" in target.syntax.analytic_markers
                and not self._paradigm_has_feature(target, "VERB", "Tense", tense)
            ):
                aux_id = target.syntax.analytic_markers[f"Tense={tense}"]
                aux_lex = target.find_lexeme_by_id_or_concept(aux_id)
                if aux_lex is not None:
                    aux_p = target.get_paradigm(aux_lex.pos, aux_lex.inflection_class)
                    aux_feats = {
                        "Tense": "Pres",
                        "Person": verb_features.get("Person", "3"),
                        "Number": verb_features.get("Number", "Sing"),
                    }
                    if aux_p:
                        a_ipa, a_gl = aux_p.inflect(aux_lex, aux_feats)
                    else:
                        a_ipa, a_gl = list(aux_lex.ipa), [tense.upper()]
                    a_surf = render_lexeme_surface(target, aux_lex, aux_feats, a_ipa)
                    a_tags = (["FUT"] + a_gl) if tense == "Fut" else list(a_gl)
                    a_item = (
                        a_surf,
                        "".join(a_ipa),
                        RenderedTokenEvent(
                            surface=a_surf,
                            ipa="".join(a_ipa),
                            concept_id=aux_id,
                            pos="AUX",
                            root_label=a_tags[0] if a_tags else "AUX",
                            feature_tags=a_tags[1:],
                            is_analytic_marker=True,
                        ),
                    )
                    # Main verb takes base/infinitive when analytic aux carries tense
                    main_feats = {k: v for k, v in verb_features.items() if k != "Tense"}
                    main_item = self._render_token(
                        root,
                        main_feats,
                        target,
                        oov_mode,
                        donor_state,
                        declarative_oov_chain,
                        oov_borrowings,
                        oov_records=oov_records,
                        oov_cache=oov_cache,
                    )
                    if target.syntax.aux_verb_order == "aux_verb":
                        cluster = [a_item, main_item]
                    else:
                        cluster = [main_item, a_item]
                else:
                    cluster = [
                        self._render_token(
                            root,
                            verb_features,
                            target,
                            oov_mode,
                            donor_state,
                            declarative_oov_chain,
                            oov_borrowings,
                            oov_records=oov_records,
                            oov_cache=oov_cache,
                        )
                    ]
            else:
                cluster = [
                    self._render_token(
                        root,
                        verb_features,
                        target,
                        oov_mode,
                        donor_state,
                        declarative_oov_chain,
                        oov_borrowings,
                        oov_records=oov_records,
                        oov_cache=oov_cache,
                    )
                ]

        # Analytic TAMV markers (Tense, Aspect, Mood, Voice) when not covered synthetically (C1-5)
        if cluster:
            extra_particles: list[tuple[str, str, RenderedTokenEvent]] = []
            for dim_key in ("Voice", "Aspect", "Mood"):
                dim_val = verb_features.get(dim_key)
                if not dim_val or (dim_key == "Mood" and dim_val == "Ind"):
                    continue
                if (
                    dim_key == "Mood"
                    and dim_val == "Int"
                    and target.syntax.polar_q_strategy in {"particle_initial", "particle_final"}
                ):
                    continue
                marker_key = f"{dim_key}={dim_val}"
                if marker_key in target.syntax.analytic_markers and not self._paradigm_has_feature(
                    target, "VERB", dim_key, dim_val
                ):
                    mk_ref = target.syntax.analytic_markers[marker_key]
                    mk_lex = target.find_lexeme_by_id_or_concept(mk_ref)
                    if mk_lex is not None:
                        mk_surf = render_lexeme_surface(target, mk_lex, {}, mk_lex.ipa)
                        extra_particles.append(
                            (
                                mk_surf,
                                "".join(mk_lex.ipa),
                                RenderedTokenEvent(
                                    surface=mk_surf,
                                    ipa="".join(mk_lex.ipa),
                                    concept_id=marker_key,
                                    pos=mk_lex.pos,
                                    root_label=dim_val.upper(),
                                    feature_tags=[],
                                    is_analytic_marker=True,
                                ),
                            )
                        )
            if extra_particles:
                if target.syntax.aux_verb_order == "aux_verb":
                    cluster = extra_particles + cluster
                else:
                    cluster = cluster + extra_particles

        # Negation particle if Polarity=Neg
        if verb_features.get("Polarity") == "Neg" and not self._paradigm_has_feature(
            target, "VERB", "Polarity", "Neg"
        ):
            neg_ref = target.syntax.analytic_markers.get("Polarity=Neg", "not|PART")
            neg_lex = target.find_lexeme_by_id_or_concept(neg_ref, pos="PART")
            if neg_lex is None:
                cands = target.find_lexemes_by_concept("not|PART")
                neg_lex = cands[0] if cands else None
            if neg_lex is not None:
                n_surf = render_lexeme_surface(target, neg_lex, {}, neg_lex.ipa)
                neg_item = (
                    n_surf,
                    "".join(neg_lex.ipa),
                    RenderedTokenEvent(
                        surface=n_surf,
                        ipa="".join(neg_lex.ipa),
                        concept_id=neg_ref,
                        pos="PART",
                        root_label="NEG",
                        feature_tags=[],
                        is_analytic_marker=True,
                    ),
                )
                if target.syntax.negation_strategy == "post_verbal_particle":
                    cluster.append(neg_item)
                else:
                    cluster.insert(0, neg_item)
        return cluster

    @staticmethod
    def _rank_lexeme_candidates(cands: list[Lexeme], active_reg: LexicalRegister | None) -> Lexeme:
        if len(cands) > 1:
            if active_reg is not None:
                cands = sorted(
                    cands,
                    key=lambda l: (
                        1 if l.register == active_reg else 0,
                        1 if l.register == "neutral" else 0,
                        1 if l.register not in {"archaic", "conservative"} else 0,
                        l.frequency,
                    ),
                    reverse=True,
                )
            else:
                cands = sorted(
                    cands,
                    key=lambda l: (
                        1 if l.register not in {"archaic", "conservative"} else 0,
                        1 if l.register in {"neutral", "colloquial"} else 0,
                        l.frequency,
                    ),
                    reverse=True,
                )
        return cands[0]

    def _unregistered_propn_paradigm(
        self, tok: TokenIR, target: LanguageState
    ) -> MorphParadigm | None:
        mode = target.syntax.unregistered_proper_noun_case
        if mode == "indeclinable":
            return None
        if mode == "all":
            par = target.get_paradigm("PROPN") or target.get_paradigm("NOUN")
            if par is not None and any("Case" in a.features for a in par.affixes):
                return par
            cands = [
                p
                for p in target.paradigms.values()
                if p.pos in {"PROPN", "NOUN"} and any("Case" in a.features for a in p.affixes)
            ]
            if not cands:
                return par
            counts: dict[str, int] = {}
            for lx in target.lexicon.values():
                if lx.pos in {"PROPN", "NOUN"} and lx.register != "archaic":
                    counts[lx.inflection_class] = counts.get(lx.inflection_class, 0) + 1
            return max(
                cands,
                key=lambda p: (
                    1 if p.pos == "PROPN" else 0,
                    1 if p.productive else 0,
                    counts.get(p.inflection_class, 0),
                ),
            )
        lit = (tok.proper_noun_literal or tok.concept_id.split("|", 1)[0]).strip().lower()
        if not lit:
            return None
        orth_cands = target.phonology.orthography_to_ipa_candidates(lit)
        approx_ipa = next((c for c in orth_cands if c), None) or _english_fallback_g2p(lit)
        return match_assimilated_proper_noun_paradigm(target, approx_ipa)

    def _resolve_lexeme(
        self, tok: TokenIR, features: dict[str, str], target: LanguageState
    ) -> Lexeme | None:
        if tok.forced_lexeme_id and tok.forced_lexeme_id in target.lexicon:
            return target.lexicon[tok.forced_lexeme_id]

        if tok.pos == "PROPN":
            lit = (tok.proper_noun_literal or tok.concept_id.split("|", 1)[0]).strip()
            p_cands = target.find_proper_noun_lexemes(lit)
            if not p_cands:
                return None
            return self._rank_lexeme_candidates(p_cands, self._active_register)

        if tok.pos == "PRON":
            cands = target.find_lexemes_by_concept(tok.concept_id, pos="PRON")
            if cands:
                best = sorted(
                    cands,
                    key=lambda l: sum(
                        1 for k, v in l.inherent_features.items() if features.get(k) == v
                    )
                    - sum(
                        2
                        for k, v in l.inherent_features.items()
                        if k in features and features[k] != v
                    ),
                    reverse=True,
                )
                return best[0]

        cands = target.find_lexemes_by_concept(tok.concept_id, pos=tok.pos)
        if not cands:
            cands = target.find_lexemes_by_concept(tok.concept_id)
        if not cands:
            return None
        return self._rank_lexeme_candidates(cands, self._active_register)

    def _resolve_propn_ipa(self, lit: str) -> str:
        """Resolve real pronunciation IPA for an unregistered proper noun without leaking G2P warnings."""
        words = [w for w in re.split(r"\s+", lit.strip()) if w]
        if not words:
            return lit.lower()
        word_ipas: list[str] = []
        resolver = self._active_pron_resolver
        for w in words:
            phones: list[str] | None = None
            if resolver is not None:
                phones, _ = resolver._resolve_candidate(w, pos="PROPN")
            if not phones:
                phones = _english_fallback_g2p(w)
            word_ipas.append("".join(phones))
        return " ".join(word_ipas)

    def _render_token(
        self,
        tok: TokenIR,
        features: dict[str, str],
        target: LanguageState,
        oov_mode: Literal["borrow", "flag", "synthesise"],
        donor_state: LanguageState | None,
        declarative_oov_chain: list[str] | None,
        oov_borrowings: list[str],
        oov_records: list[OOVBorrowingRecord] | None = None,
        oov_cache: dict[str, Lexeme] | None = None,
    ) -> tuple[str, str, RenderedTokenEvent]:
        lex: Lexeme | None = None
        if tok.pos == "PROPN":
            lex = self._resolve_lexeme(tok, features, target)
            if lex is None and tok.proper_noun_literal:
                lit = tok.proper_noun_literal
                propn_ipa = self._resolve_propn_ipa(lit)
                if target.phonology.capitalisation in {"sentence_only", "none"}:
                    lit_out = lit.lower()
                elif target.phonology.capitalise_after_prefix:
                    lit_out = _capitalise_word(lit, skip_prefix=True)
                else:
                    lit_out = lit

                unreg_par = self._unregistered_propn_paradigm(tok, target)
                if unreg_par is not None and any("Case" in a.features for a in unreg_par.affixes):
                    req_case = features.get("Case", "Nom")
                    req_num = features.get("Number", "Sing")
                    if not (req_case in {"Nom", "Abs"} and req_num == "Sing"):
                        dummy = Lexeme(
                            lexeme_id="_unreg_propn",
                            ipa=[],
                            pos="PROPN",
                            concepts=[tok.concept_id],
                            inflection_class=unreg_par.inflection_class,
                        )
                        prefs, _, sufs, feat_tags = unreg_par.inflect_parts(dummy, features)
                        stem_out = lit_out
                        if unreg_par.stem_strip_ipa:
                            strip_orth = target.phonology.ipa_to_orthography(unreg_par.stem_strip_ipa)
                            if (
                                strip_orth
                                and len(stem_out) > len(strip_orth)
                                and stem_out.lower().endswith(strip_orth.lower())
                            ):
                                stem_out = stem_out[: -len(strip_orth)]
                        pref_surf = target.phonology.ipa_to_orthography(prefs) if prefs else ""
                        suf_surf = target.phonology.ipa_to_orthography(sufs) if sufs else ""
                        surf = f"{pref_surf}{stem_out}{suf_surf}"
                        if pref_surf and target.phonology.capitalisation in {
                            "sentence_and_proper",
                            "all_nouns",
                            "proper_only",
                        }:
                            surf = _capitalise_word(
                                surf,
                                prefix_len=len(pref_surf),
                                skip_prefix=target.phonology.capitalise_after_prefix,
                            )
                        ipa_out = f"{''.join(prefs)}{propn_ipa}{''.join(sufs)}"
                        return surf, ipa_out, RenderedTokenEvent(
                            surface=surf,
                            ipa=ipa_out,
                            concept_id=tok.concept_id,
                            pos=tok.pos,
                            root_label=lit,
                            feature_tags=list(feat_tags),
                        )
                return lit_out, propn_ipa, RenderedTokenEvent(
                    surface=lit_out,
                    ipa=propn_ipa,
                    concept_id=tok.concept_id,
                    pos=tok.pos,
                    root_label=lit,
                )

        if lex is None and tok.features.get("NumType") == "Ord" and tok.features.get("NumValue"):
            num_str = tok.features["NumValue"]
            if target.syntax.ordinal_format:
                surf = target.syntax.ordinal_format.format(n=num_str)
                return surf, surf, RenderedTokenEvent(surface=surf, ipa=surf, concept_id=tok.concept_id, pos="NUM", root_label=num_str, feature_tags=["ORD"])

            num_par = target.get_paradigm("NUM")
            if num_par is not None:
                ord_affs = [
                    aff
                    for aff in num_par.affixes
                    if aff.features.get("NumType") == "Ord"
                    and all(
                        tok.features.get(k) == v
                        for k, v in aff.features.items()
                        if k != "NumType"
                    )
                ]
                if ord_affs:
                    ord_affs.sort(key=lambda r: (len(r.features), 1 if r.ipa else 0), reverse=True)
                    best_aff = ord_affs[0]
                    aff_surf = target.phonology.ipa_to_orthography(best_aff.ipa)
                    aff_ipa = "".join(best_aff.ipa)
                    if best_aff.position == "prefix":
                        return f"{aff_surf}{num_str}", f"{aff_ipa}{num_str}", RenderedTokenEvent(surface=f"{aff_surf}{num_str}", ipa=f"{aff_ipa}{num_str}", concept_id=tok.concept_id, pos="NUM", root_label="ORD", feature_tags=[num_str])
                    return f"{num_str}{aff_surf}", f"{num_str}{aff_ipa}", RenderedTokenEvent(surface=f"{num_str}{aff_surf}", ipa=f"{num_str}{aff_ipa}", concept_id=tok.concept_id, pos="NUM", root_label=num_str, feature_tags=["ORD"])

            # Legacy pack fallback without a NUM paradigm: evolve the English ordinal suffix IPA
            sfx_map = {"st": ["s", "t"], "nd": ["n", "d"], "rd": ["ɹ", "d"], "th": ["θ"]}
            sfx_key = tok.features.get("SourceOrdSuffix", "th").lower()
            sfx_phones = list(sfx_map.get(sfx_key, ["θ"]))
            engine = get_feature_engine()
            if declarative_oov_chain:
                for raw_rule in declarative_oov_chain:
                    for ast_r in parse_sound_rules(raw_rule):
                        if isinstance(ast_r, SoundRuleAST):
                            sfx_phones = apply_sound_rule_to_phones(
                                sfx_phones,
                                ast_r,
                                target.phonology.stress_rule,
                                phonotactics=target.phonology.phonotactics,
                            )
            target_inv = target.phonology.vowels + target.phonology.consonants
            if target_inv:
                sfx_phones = [engine.closest_in_inventory(p, target_inv) for p in sfx_phones]
            sfx_surf = target.phonology.ipa_to_orthography(sfx_phones)
            sfx_ipa = "".join(sfx_phones)
            return f"{num_str}{sfx_surf}", f"{num_str}{sfx_ipa}", RenderedTokenEvent(surface=f"{num_str}{sfx_surf}", ipa=f"{num_str}{sfx_ipa}", concept_id=tok.concept_id, pos="NUM", root_label=num_str, feature_tags=["ORD"])

        lit_raw = (tok.source_span or tok.concept_id.split("|")[0]).strip()
        if lex is None and lit_raw and any(ch.isdigit() for ch in lit_raw):
            return lit_raw, lit_raw, RenderedTokenEvent(surface=lit_raw, ipa=lit_raw, concept_id=tok.concept_id, pos=tok.pos, root_label=lit_raw)

        if lex is None:
            lex = self._resolve_lexeme(tok, features, target)

        if lex is None:
            # Handle OOV concept (checking in-memory OOV cache first)
            lemma = tok.concept_id.split("|")[0]
            if oov_mode == "flag":
                return f"[?{lemma}]", "?", RenderedTokenEvent(surface=f"[?{lemma}]", ipa="?", concept_id=tok.concept_id, pos=tok.pos, root_label=f"?{lemma}")

            if oov_cache is not None and tok.concept_id in oov_cache:
                lex = oov_cache[tok.concept_id]
            else:
                engine = get_feature_engine()
                resolver = self._active_domain_resolver or DomainResolver(
                    pin_resolved=False, allow_network=False
                )
                resolved_doms = resolver.resolve(tok.concept_id)

                eff_donor = donor_state
                eff_donor_id = donor_state.metadata.node_id if donor_state else "proto"
                was_borrowed = False
                borrow_node_id: str | None = None
                selected_route: ProbabilisticOOVRoute | None = None
                manual_matched = False

                # 1. Explicit manual domain_donors override (100% deterministic)
                if self._active_domain_donors:
                    for d in resolved_doms:
                        if d in self._active_domain_donors:
                            eff_donor_id, eff_donor, manual_apply_chain = self._active_domain_donors[d]
                            manual_matched = True
                            break

                # 2. Probabilistic historical borrowing OOV roll (in reverse chronological order)
                if not manual_matched and self._active_prob_routes:
                    for route in reversed(self._active_prob_routes):
                        if route.protect_function_words and (
                            tok.pos in {"PRON", "DET", "ADP", "AUX", "CCONJ", "SCONJ", "PART", "NUM", "PROPN", "INTJ"}
                            or "function_grammar" in resolved_doms
                        ):
                            continue
                        rate = max((route.effective_domain_weights.get(d, 0.0) for d in resolved_doms), default=0.0)
                        if rate <= 0.0:
                            continue
                        if deterministic_unit_float(route.seed, route.donor_source_label, tok.concept_id) < rate:
                            selected_route = route
                            eff_donor_id = route.donor_ref_id
                            if self._active_route_donors and route.donor_ref_id in self._active_route_donors:
                                eff_donor = self._active_route_donors[route.donor_ref_id]
                            was_borrowed = True
                            borrow_node_id = route.borrow_node_id
                            break

                def _resolve_word_ipa(
                    word_str: str,
                    d_state: LanguageState | None,
                    pos_tag: str | None = None,
                    fallback_forms: list[str] | None = None,
                ) -> tuple[list[str], str, bool]:
                    if self._active_pron_resolver is not None:
                        p_ipa, p_src = self._active_pron_resolver.lookup(
                            word_str, pos=pos_tag, fallback_forms=fallback_forms
                        )
                        if p_ipa:
                            out_p = list(p_ipa)
                            if d_state is not None:
                                d_inv = d_state.phonology.vowels + d_state.phonology.consonants
                                if d_inv:
                                    out_p = [engine.closest_in_inventory(p, d_inv) for p in out_p]
                            return out_p, p_src, False
                    else:
                        if (
                            f"offline_g2p:{word_str}" not in self._active_oov_warnings
                            and f"Used offline rule-based G2P fallback for '{word_str}'." not in self._active_oov_warnings
                        ):
                            self._active_oov_warnings.append(
                                f"Used offline rule-based G2P fallback for '{word_str}'."
                            )
                    fb = _english_fallback_g2p(word_str)
                    if d_state is not None:
                        d_inv = d_state.phonology.vowels + d_state.phonology.consonants
                        if d_inv:
                            fb = [engine.closest_in_inventory(p, d_inv) for p in fb]
                    return fb, "fallback_g2p", True

                base_ipa: list[str] | None = None
                pron_src = "donor_lexicon"
                synth_accent: str | None = None
                if eff_donor is not None:
                    d_cands = eff_donor.find_lexemes_by_concept(tok.concept_id, pos=tok.pos)
                    if not d_cands:
                        d_cands = eff_donor.find_lexemes_by_concept(tok.concept_id)
                    if d_cands:
                        base_ipa = list(d_cands[0].ipa)
                if base_ipa is None:
                    if oov_mode == "synthesise" and selected_route is None and not manual_matched:
                        synth_src = eff_donor if eff_donor is not None else target
                        base_ipa, synth_accent, _ = synthesise_proto_root(
                            tok.concept_id,
                            tok.pos,
                            synth_src.phonology,
                            lexicon=synth_src.lexicon,
                            syntax=synth_src.syntax,
                            engine=engine,
                        )
                        pron_src = "synthesised_proto"
                    else:
                        span_clean = (tok.source_span or "").strip().lower()
                        fb_forms = (
                            [span_clean]
                            if span_clean and span_clean != lemma.lower() and " " not in span_clean
                            else None
                        )
                        base_ipa, pron_src, _ = _resolve_word_ipa(
                            lemma, eff_donor, pos_tag=tok.pos, fallback_forms=fb_forms
                        )

                donor_irreg_forms: dict[str, list[str]] = {}
                evolved_irreg_forms: dict[str, list[str]] = {}
                oov_forms: dict[str, list[str]] = {}
                oov_bnds: dict[str, list[int]] = {}
                oov_plens: dict[str, int] = {}
                oov_inf_class = "default"

                target_inv = target.phonology.vowels + target.phonology.consonants
                loan_norm = target.phonology.loan_normalisation
                keep_prosody_oov = target.phonology.prosody.system in {"tone", "pitch_drop"}
                oov_prosody_accent: str | None = (
                    target.phonology.prosody.default_accent
                    if target.phonology.prosody.system == "pitch_accent"
                    else None
                )
                if selected_route is not None:
                    evolved_ipa, oov_prosody_accent = adapt_loan_word(
                        base_ipa,
                        target,
                        selected_route.adaptation_mode,
                        selected_route.adaptation_rules,
                        apply_standing=loan_norm.apply_to_runtime_oov,
                        accent_override=selected_route.loan_accent,
                    )
                    evolved_ipa = _apply_sound_chain_to_phones(
                        evolved_ipa, selected_route.post_borrow_oov_chain, target.phonology.stress_rule
                    )
                    if selected_route.adaptation_mode == "strict" and target_inv:
                        evolved_ipa = [
                            engine.closest_in_inventory(p, target_inv, preserve_prosody=keep_prosody_oov)
                            for p in evolved_ipa
                        ]
                    oov_inf_class, _ = select_productive_class_for_new_word(
                        target, tok.pos, evolved_ipa, engine
                    )
                    persist_node_id = selected_route.borrow_node_id
                    persist_ipa = list(evolved_ipa)
                    persist_register: LexicalRegister = selected_route.loan_register
                    loan_reg: LexicalRegister = selected_route.loan_register
                elif manual_matched:
                    if not manual_apply_chain and loan_norm.apply_to_runtime_oov and loan_norm.is_active():
                        evolved_ipa, oov_prosody_accent = adapt_loan_word(
                            base_ipa, target, "strict", apply_standing=True
                        )
                    else:
                        evolved_ipa = _apply_sound_chain_to_phones(
                            base_ipa,
                            declarative_oov_chain if manual_apply_chain else None,
                            target.phonology.stress_rule,
                        )
                        if target_inv:
                            evolved_ipa = [
                                engine.closest_in_inventory(p, target_inv, preserve_prosody=keep_prosody_oov)
                                for p in evolved_ipa
                            ]
                    oov_inf_class, _ = select_productive_class_for_new_word(
                        target, tok.pos, evolved_ipa, engine
                    )
                    persist_node_id = eff_donor_id
                    persist_ipa = list(base_ipa)
                    persist_register = "neutral"
                    loan_reg = "neutral"
                else:
                    is_english_root = eff_donor is not None and (
                        "english" in eff_donor.metadata.name.lower()
                        or "en_verb_default" in eff_donor.paradigms
                    )
                    if is_english_root:
                        irreg_surfs = detect_english_oov_irregulars(lemma, tok.pos)
                        for fkey, ir_surf in irreg_surfs.items():
                            ir_pos = "PAST" if fkey == "Tense=Past" else tok.pos
                            ir_base, _, _ = _resolve_word_ipa(ir_surf, eff_donor, pos_tag=ir_pos)
                            donor_irreg_forms[fkey] = list(ir_base)
                            ir_ev = _apply_sound_chain_to_phones(
                                ir_base, declarative_oov_chain, target.phonology.stress_rule
                            )
                            if target_inv:
                                ir_ev = [
                                    engine.closest_in_inventory(p, target_inv, preserve_prosody=keep_prosody_oov)
                                    for p in ir_ev
                                ]
                            evolved_irreg_forms[fkey] = ir_ev

                    evolved_ipa, oov_forms, oov_bnds, oov_plens, oov_inf_class = evolve_oov_cells_forward(
                        lemma_ipa=base_ipa,
                        pos=tok.pos,
                        donor_state=eff_donor,
                        target_state=target,
                        declarative_oov_chain=declarative_oov_chain,
                        irregular_surfs_ipa=donor_irreg_forms,
                        engine=engine,
                    )
                    if synth_accent and target.phonology.prosody.system == "pitch_accent":
                        oov_prosody_accent = synth_accent
                    is_modern_oov_loan = (
                        pron_src not in {"donor_lexicon", "synthesised_proto"}
                        and (target.metadata.source_language or "").lower() != "english"
                    )
                    if is_modern_oov_loan and loan_norm.apply_to_runtime_oov and loan_norm.is_active():
                        evolved_ipa, oov_prosody_accent = apply_word_normalisation(
                            evolved_ipa, target, loan_norm, is_loan=True, engine=engine
                        )
                        for fkey in list(oov_forms.keys()):
                            oov_forms[fkey], _ = apply_word_normalisation(
                                oov_forms[fkey],
                                target,
                                loan_norm,
                                boundaries=oov_bnds.get(fkey),
                                is_loan=True,
                                engine=engine,
                            )
                    persist_node_id = eff_donor_id
                    persist_ipa = list(base_ipa)
                    persist_register = "neutral"
                    loan_reg = "neutral"

                use_oov_hist = (
                    not was_borrowed
                    and target.phonology.orthography_mode == "latin_script"
                    and (target.metadata.source_language or "").lower() == "english"
                    and evolved_ipa == base_ipa
                )
                hist_irreg_sp: dict[str, str] = {}
                if use_oov_hist and "irreg_surfs" in locals():
                    for fkey, ir_surf in irreg_surfs.items():
                        hist_irreg_sp[fkey] = ir_surf
                lex = Lexeme(
                    lexeme_id=f"oov_{lemma}",
                    ipa=evolved_ipa,
                    pos=tok.pos,
                    concepts=[tok.concept_id],
                    inflection_class=oov_inf_class,
                    domains=resolved_doms,
                    irregular_forms=evolved_irreg_forms,
                    forms=oov_forms,
                    form_boundaries=oov_bnds,
                    form_prefix_lens=oov_plens,
                    prosody_accent=oov_prosody_accent,
                    register=loan_reg,
                    historical_spelling=lemma if use_oov_hist else None,
                    historical_irregular_spellings=hist_irreg_sp,
                    historical_base_ipa=list(base_ipa) if use_oov_hist else None,
                )
                if not lex.forms:
                    oov_par = target.get_paradigm(lex.pos, lex.inflection_class)
                    if oov_par is not None and oov_par.affixes and lex.pos != "NUM":
                        materialise_lexeme_forms(
                            lex, oov_par, overwrite=True, prosody=target.phonology.prosody
                        )
                if oov_cache is not None:
                    oov_cache[tok.concept_id] = lex
                oov_fmt_ipa = target.phonology.format_ipa(evolved_ipa, accent=oov_prosody_accent)
                oov_borrowings.append(f"{tok.concept_id} -> /{oov_fmt_ipa}/")
                if oov_records is not None:
                    oov_records.append(
                        OOVBorrowingRecord(
                            concept_id=tok.concept_id,
                            pos=tok.pos,
                            donor_ipa=list(base_ipa),
                            evolved_ipa=list(evolved_ipa),
                            surface=render_lexeme_surface(
                                target, lex, {}, evolved_ipa, accent=oov_prosody_accent
                            ),
                            donor_node_id=eff_donor_id,
                            target_node_id=target.metadata.node_id,
                            persist_node_id=persist_node_id,
                            persist_ipa=persist_ipa,
                            persist_register=persist_register,
                            was_borrowed=was_borrowed,
                            borrow_node_id=borrow_node_id,
                            donor_irregular_forms=donor_irreg_forms,
                            persist_inflection_class=oov_inf_class,
                            pronunciation_source=pron_src,
                        )
                    )

        paradigm = target.get_paradigm(lex.pos, lex.inflection_class)
        prefix_len = 0
        if paradigm is not None:
            prefs, stem_base, sufs, feat_tags = paradigm.inflect_parts(lex, features)
            inf_ipa = prefs + stem_base + sufs
            if prefs:
                prefix_len = len(target.phonology.ipa_to_orthography(prefs))
        else:
            irreg = resolve_irregular_form(lex, features)
            if irreg is not None:
                inf_ipa, feat_tags, _ = irreg
            else:
                inf_ipa, feat_tags = list(lex.ipa), []

        if target.phonology.prosody.tone_sandhi_rules:
            inf_ipa = apply_tone_sandhi(
                inf_ipa, target.phonology.prosody.tone_sandhi_rules, get_feature_engine(), domain="word"
            )
        cell_accent = resolve_cell_accent(lex, features, paradigm, target.phonology.prosody)
        surf = render_lexeme_surface(target, lex, features, inf_ipa, accent=cell_accent)
        cap_policy = target.phonology.capitalisation
        skip_pref = target.phonology.capitalise_after_prefix
        pron_cap = target.phonology.capitalise_pronouns

        if tok.pos == "NOUN" and cap_policy == "all_nouns":
            surf = _capitalise_word(surf, prefix_len=prefix_len, skip_prefix=skip_pref)
        elif tok.pos == "PROPN" and cap_policy in {"sentence_and_proper", "all_nouns", "proper_only"}:
            surf = _capitalise_word(surf, prefix_len=prefix_len, skip_prefix=skip_pref)
        elif tok.pos == "PRON" and cap_policy != "none" and pron_cap != "none":
            is_formal = features.get("Polite") == "Form" or lex.register == "formal"
            is_first_sg_nom = (
                tok.concept_id in {"i|PRON", "me|PRON"}
                and features.get("Case", "Nom") in {"Nom", "Abs"}
            ) or (
                features.get("Person") == "1"
                and features.get("Number", "Sing") == "Sing"
                and features.get("Case", "Nom") in {"Nom", "Abs"}
            )
            if (pron_cap in {"formal", "both"} and is_formal) or (
                pron_cap in {"first_person", "both"} and is_first_sg_nom
            ):
                surf = _capitalise_word(surf, prefix_len=prefix_len, skip_prefix=skip_pref)

        if prefix_len > 0 and surf:
            self._token_prefix_lens[surf] = prefix_len
        root_label = tok.concept_id.split("|")[0]
        fmt_ipa = target.phonology.format_ipa(inf_ipa, accent=cell_accent)
        return surf, fmt_ipa, RenderedTokenEvent(
            surface=surf,
            ipa=fmt_ipa,
            concept_id=tok.concept_id,
            pos=tok.pos,
            root_label=root_label,
            feature_tags=list(feat_tags),
        )

    @classmethod
    def _marks_case_morphologically(
        cls,
        state: LanguageState,
        lex: Lexeme | None,
        pos: UniversalPOS,
        features: dict[str, str],
        case_name: str,
    ) -> bool:
        if cls._paradigm_has_case(state, pos, case_name):
            return True
        if lex is not None:
            irreg = resolve_irregular_form(lex, features)
            if irreg is not None and "Case" in irreg[2]:
                return True
        return False

    @staticmethod
    def _paradigm_has_case(state: LanguageState, pos: UniversalPOS, case_name: str) -> bool:
        has_propn = False
        for p in state.paradigms.values():
            if p.pos == pos:
                if pos == "PROPN":
                    has_propn = True
                if any(a.features.get("Case") == case_name for a in p.affixes):
                    return True
        if pos == "PROPN" and not has_propn:
            for p in state.paradigms.values():
                if p.pos == "NOUN" and any(a.features.get("Case") == case_name for a in p.affixes):
                    return True
        return False

    @staticmethod
    def _paradigm_has_feature(
        state: LanguageState, pos: UniversalPOS, feat_key: str, feat_val: str
    ) -> bool:
        for p in state.paradigms.values():
            if p.pos == pos:
                if any(a.features.get(feat_key) == feat_val for a in p.affixes):
                    return True
        return False
