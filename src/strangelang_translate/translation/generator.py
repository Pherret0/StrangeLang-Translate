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
    resolve_countability,
    resolve_irregular_form,
    resolve_noun_classifier,
    resolve_poss_type,
    resolve_posture_verb,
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
from strangelang_translate.translation.numerals import compose_numeral_value, parse_english_cardinal

_SILVERSTEIN_THRESHOLDS: dict[str, int] = {
    "none": 99,
    "pronoun": 5,
    "proper": 3,
    "human": 2,
    "animate": 1,
    "definite": 0,
    "all": 0,
}
_DSM_THRESHOLDS: dict[str, int] = {
    "none": 99,
    "inanimate": 1,
    "non_human": 2,
    "non_pronoun": 4,
}
_AGENTIVE_INTRANSITIVE_LEMMAS: frozenset[str] = frozenset({
    "run", "walk", "jump", "swim", "dance", "sing", "laugh", "cry", "speak",
    "talk", "work", "play", "fight", "sleep", "cough", "sneeze", "fly", "wait",
})
_PATIENTIVE_INTRANSITIVE_LEMMAS: frozenset[str] = frozenset({
    "fall", "die", "break", "melt", "burn", "freeze", "grow", "arrive",
    "depart", "exist", "be", "appear", "vanish", "sink", "drop", "wake",
})
_STAGE_LEVEL_ADJECTIVES: frozenset[str] = frozenset({
    "tired", "sick", "ill", "happy", "sad", "angry", "hungry", "thirsty",
    "ready", "open", "closed", "wet", "dry", "hot", "cold", "warm",
    "alive", "dead", "awake", "asleep", "afraid", "busy", "free", "here", "there",
})
_NEGATIVE_INDEFINITES: frozenset[str] = frozenset({
    "nobody", "nothing", "never", "nowhere", "none", "no", "neither",
})


_REFLEXIVE_SPANS: frozenset[str] = frozenset({
    "myself", "yourself", "himself", "herself", "itself", "ourselves", "yourselves", "themselves",
})
_RECIPROCAL_SPANS: frozenset[str] = frozenset({"each other", "one another"})

_TIER2_EVIDENTIAL_ADVS: dict[str, str] = {
    "reportedly": "Rep",
    "allegedly": "Rep",
    "supposedly": "Rep",
    "apparently": "Inf",
    "evidently": "Inf",
    "clearly": "Inf",
    "seemingly": "Inf",
    "presumably": "Assum",
    "audibly": "NonVis",
}
_TIER2_MIRATIVE_ADVS: frozenset[str] = frozenset({"surprisingly", "unexpectedly"})
_TIER2_POLITE_CUES: frozenset[str] = frozenset({"please", "kindly", "sir", "madam", "majesty", "lord"})
_TIER2_WEATHER_VERBS: frozenset[str] = frozenset({
    "rain", "snow", "hail", "drizzle", "sleet", "thunder", "storm", "freeze",
})
_TIER2_WEATHER_ADJS: frozenset[str] = frozenset({
    "cold", "hot", "warm", "sunny", "cloudy", "windy", "foggy", "rainy", "snowy",
})
_APPLICATIVE_BY_ROLE: dict[str, str] = {
    "Beneficiary": "ApplBen",
    "Instrument": "ApplIns",
    "Location": "ApplLoc",
    "Comitative": "ApplCom",
    "Malefactive": "ApplMal",
}
_HIGH_POLITE_TIERS: frozenset[str] = frozenset({"Form", "Polite", "Humble", "Exalted", "Krama"})
_LOW_POLITE_TIERS: frozenset[str] = frozenset({"Infm", "Plain", "Ngoko"})
_SPEECH_THOUGHT_VERBS: frozenset[str] = frozenset({
    "say", "tell", "think", "believe", "know", "hear", "ask", "claim", "fear", "report",
})
_SPATIAL_DEIXIS_CUES: dict[str, str] = {
    "uphill": "Uphill",
    "downhill": "Downhill",
    "upriver": "Upriver",
    "downriver": "Downriver",
    "upstream": "Upriver",
    "downstream": "Downriver",
}


def _coerce_evidential_for_system(raw_ev: str, system: str) -> str:
    if system == "two_way":
        return "Dir" if raw_ev in {"Dir", "Vis", "NonVis"} else "Ind"
    if system == "three_way":
        if raw_ev in {"Dir", "Vis", "NonVis"}:
            return "Dir"
        if raw_ev == "Rep":
            return "Rep"
        return "Inf"
    if system == "four_way":
        if raw_ev == "Dir":
            return "Vis"
        if raw_ev == "Assum":
            return "Inf"
        return raw_ev
    if system == "five_way":
        return "Vis" if raw_ev == "Dir" else raw_ev
    return raw_ev


def _subjects_corefer(subj_a: TokenIR | None, subj_b: TokenIR | None) -> bool:
    if subj_a is None or subj_b is None:
        return False
    if subj_a.coref_group and subj_b.coref_group:
        return subj_a.coref_group == subj_b.coref_group
    if subj_a.pos == "PRON" and subj_b.pos == "PRON":
        return subj_a.concept_id == subj_b.concept_id
    return (
        subj_a.concept_id == subj_b.concept_id
        and subj_a.features.get("Number", "Sing") == subj_b.features.get("Number", "Sing")
    )


def _is_reflexive_token(tok: TokenIR) -> bool:
    return (
        tok.features.get("Reflex") == "Yes"
        or tok.concept_id == "self|PRON"
        or (tok.source_span or "").lower() in _REFLEXIVE_SPANS
    )


def _is_reciprocal_token(tok: TokenIR) -> bool:
    return (
        tok.features.get("Recip") == "Yes"
        or tok.concept_id == "each_other|PRON"
        or (tok.source_span or "").lower() in _RECIPROCAL_SPANS
    )


def _silverstein_rank(tok: TokenIR, lex: Lexeme | None) -> int:
    if tok.pos == "PRON":
        return 5 if tok.features.get("Person") in {"1", "2"} else 4
    if tok.pos == "PROPN":
        return 3
    inh = lex.inherent_features if lex is not None else {}
    anim = tok.features.get("Animacy") or inh.get("Animacy", "")
    if anim == "Hum":
        return 2
    if anim == "Anim":
        return 1
    if anim == "Inan":
        return 0
    lemma_l = tok.concept_id.split("|", 1)[0].lower()
    if lemma_l in {"man", "woman", "person", "child", "boy", "girl", "king", "queen", "friend", "enemy"}:
        return 2
    if lemma_l in {"dog", "cat", "horse", "bird", "wolf", "bear", "fish", "animal"}:
        return 1
    return 0


def _attach_clitic_to_item(
    item: tuple[str, str, RenderedTokenEvent],
    clitic_ipa: list[str],
    clitic_surf: str,
    clitic_gloss: str,
    *,
    before: bool,
    join: str,
    mesoclitic: bool = False,
    endoclitic: bool = False,
) -> tuple[str, str, RenderedTokenEvent]:
    surf, ipa, ev = item
    sep = "" if join == "attach" else ("'" if join == "apostrophe" else ("-" if join == "hyphen" else " "))
    c_ipa_str = "".join(clitic_ipa)
    if endoclitic and len(surf) >= 2:
        # Insert after first vowel (or after initial char) inside the host stem (Udi/Pashto style)
        vowels = set("aeiouyæɛɔɪʊəɑøœ")
        split_at = 1
        for ci, ch in enumerate(surf.lower()):
            if ch in vowels:
                split_at = min(len(surf) - 1, ci + 1)
                break
        ipa_split = max(1, min(len(ipa) - 1, split_at)) if len(ipa) >= 2 else 1
        new_surf = f"{surf[:split_at]}{sep}{clitic_surf}{sep}{surf[split_at:]}"
        new_ipa = f"{ipa[:ipa_split]}={c_ipa_str}={ipa[ipa_split:]}" if len(ipa) >= 2 else f"{ipa}={c_ipa_str}"
        new_tags = list(ev.feature_tags) + ([clitic_gloss] if clitic_gloss else [])
    elif mesoclitic and len(surf) >= 3:
        split_at = len(surf) // 2
        new_surf = f"{surf[:split_at]}{sep}{clitic_surf}{sep}{surf[split_at:]}"
        new_ipa = f"{ipa[: max(1, len(ipa) // 2)]}={c_ipa_str}={ipa[max(1, len(ipa) // 2) :]}"
        new_tags = list(ev.feature_tags) + ([clitic_gloss] if clitic_gloss else [])
    elif before:
        new_surf = f"{clitic_surf}{sep}{surf}"
        new_ipa = f"{c_ipa_str}={ipa}"
        new_tags = ([clitic_gloss] if clitic_gloss else []) + list(ev.feature_tags)
    else:
        new_surf = f"{surf}{sep}{clitic_surf}"
        new_ipa = f"{ipa}={c_ipa_str}"
        new_tags = list(ev.feature_tags) + ([clitic_gloss] if clitic_gloss else [])
    return new_surf, new_ipa, ev.model_copy(update={"surface": new_surf, "ipa": new_ipa, "feature_tags": new_tags})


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
                "active_speaker_gender": None,
                "active_kin_avoidance": False,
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
        prev_manual_tags = self._ctx().get("manual_tag_keys", set())
        prev_on_tok = self._ctx().get("on_token_rendered")
        prev_sp_gender = self._ctx().get("active_speaker_gender")
        prev_kin_avoid = self._ctx().get("active_kin_avoidance", False)
        self._active_register = register
        self._ctx()["manual_tag_keys"] = set(tags.keys())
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
            self._ctx()["on_token_rendered"] = prev_on_tok
            self._ctx()["active_speaker_gender"] = prev_sp_gender
            self._ctx()["active_kin_avoidance"] = prev_kin_avoid
            self._ctx()["manual_tag_keys"] = prev_manual_tags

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

        # Tier 3 Associated Motion promotion: "go/come (and/to) V" -> V + AssocMot (N3-3)
        am_promoted_feat: str | None = None
        orig_motion_root: TokenIR | None = None
        if target.syntax.associated_motion != "none" and root.concept_id in {"go|VERB", "come|VERB"}:
            am_child = next(
                (t for t in ir.children_of(root.token_id) if t.dep_rel in {"xcomp", "conj"} and t.pos == "VERB"),
                None,
            )
            if am_child is not None:
                orig_motion_root = root
                for lk in ir.children_of(am_child.token_id):
                    if lk.dep_rel == "mark" and lk.concept_id == "to|PART":
                        visited_ids.add(lk.token_id)
                for lk in ir.children_of(orig_motion_root.token_id):
                    if lk.dep_rel == "cc" and lk.concept_id == "and|CCONJ":
                        visited_ids.add(lk.token_id)
                am_promoted_feat = (
                    ("Prior" if target.syntax.associated_motion == "five_way" else "And")
                    if orig_motion_root.concept_id == "go|VERB"
                    else "Ven"
                )
                root = am_child
                visited_ids.add(root.token_id)

        # Resolve subject agreement features for root verb
        subj = next(
            (t for t in ir.tokens if t.head_id == root.token_id and t.dep_rel in {"nsubj", "nsubj:pass"}),
            None,
        )
        if subj is None and orig_motion_root is not None:
            subj = next(
                (t for t in ir.tokens if t.head_id == orig_motion_root.token_id and t.dep_rel in {"nsubj", "nsubj:pass"}),
                None,
            )
        obj = next(
            (t for t in ir.tokens if t.head_id == root.token_id and t.dep_rel == "obj"),
            None,
        )
        is_transitive = obj is not None

        verb_features = dict(root.features)
        if orig_motion_root is not None and am_promoted_feat is not None:
            for fk in ("Tense", "Person", "Number", "Polarity", "Mood"):
                if fk not in verb_features and fk in orig_motion_root.features:
                    verb_features[fk] = orig_motion_root.features[fk]
            verb_features.setdefault("AssocMot", am_promoted_feat)
        # Consume weather/expletive dummy subjects & 'there' (N2-8, N2-9)
        expl_tokens = [t for t in ir.tokens if t.dep_rel == "expl"]
        for ex_t in expl_tokens:
            visited_ids.add(ex_t.token_id)

        weather_synth_subj: tuple[str, str, RenderedTokenEvent] | None = None
        weather_synth_comp: tuple[str, str, RenderedTokenEvent] | None = None
        weather_root_override: TokenIR | None = None
        root_lem_low = root.concept_id.split("|", 1)[0].lower()
        is_weather_verb = root_lem_low in _TIER2_WEATHER_VERBS
        is_weather_cop = root_lem_low == "be" and any(
            t.head_id == root.token_id
            and t.dep_rel in {"acomp", "attr"}
            and t.concept_id.split("|", 1)[0].lower() in _TIER2_WEATHER_ADJS
            for t in ir.tokens
        )
        subj_is_dummy_weather = (
            subj is not None
            and (is_weather_verb or is_weather_cop)
            and (subj.features.get("Dummy") == "Yes" or subj.concept_id == "it|PRON")
        )
        if subj_is_dummy_weather and target.syntax.weather_strategy != "expletive":
            w_strat = target.syntax.weather_strategy
            visited_ids.add(subj.token_id)
            subj = None
            if w_strat == "argument" and is_weather_verb:
                w_noun_cid = f"{root_lem_low}|NOUN"
                w_noun_tok = TokenIR(token_id=-90, concept_id=w_noun_cid, pos="NOUN", features={"Number": "Sing", "Case": "Nom"})
                weather_synth_subj = self._render_token(
                    w_noun_tok,
                    {"Number": "Sing", "Case": "Abs" if target.syntax.alignment == "erg_abs" else "Nom"},
                    target, oov_mode, donor_state, declarative_oov_chain, oov_borrowings,
                    oov_records=oov_records, oov_cache=oov_cache,
                )
                w_v_ref = target.syntax.analytic_markers.get("Weather=Verb")
                w_v_lex = target.find_lexeme_by_id_or_concept(w_v_ref) if w_v_ref else None
                if w_v_lex is None:
                    for cand_v in ("fall|VERB", "come|VERB"):
                        hits_v = target.find_lexemes_by_concept(cand_v, pos="VERB")
                        if hits_v:
                            w_v_lex = hits_v[0]
                            break
                if w_v_lex is not None:
                    weather_root_override = root.model_copy(update={"forced_lexeme_id": w_v_lex.lexeme_id})
            elif w_strat == "argument_predicate":
                sky_ref = target.syntax.analytic_markers.get("Weather=Subject")
                sky_lex = target.find_lexeme_by_id_or_concept(sky_ref) if sky_ref else None
                if sky_lex is None:
                    sky_hits = target.find_lexemes_by_concept("sky|NOUN", pos="NOUN")
                    sky_lex = sky_hits[0] if sky_hits else None
                w_subj_cid = sky_lex.concepts[0] if (sky_lex and sky_lex.concepts) else f"{root_lem_low}|NOUN"
                w_subj_tok = TokenIR(
                    token_id=-91, concept_id=w_subj_cid, pos="NOUN",
                    features={"Number": "Sing", "Case": "Nom"},
                    forced_lexeme_id=sky_lex.lexeme_id if sky_lex else None,
                )
                weather_synth_subj = self._render_token(
                    w_subj_tok,
                    {"Number": "Sing", "Case": "Abs" if target.syntax.alignment == "erg_abs" else "Nom"},
                    target, oov_mode, donor_state, declarative_oov_chain, oov_borrowings,
                    oov_records=oov_records, oov_cache=oov_cache,
                )
            elif w_strat == "ambient":
                lv_ref = target.syntax.analytic_markers.get("Weather=LightVerb")
                lv_lex = target.find_lexeme_by_id_or_concept(lv_ref) if lv_ref else None
                if lv_lex is None:
                    for cand_lv in ("make|VERB", "do|VERB"):
                        hits_lv = target.find_lexemes_by_concept(cand_lv, pos="VERB")
                        if hits_lv:
                            lv_lex = hits_lv[0]
                            break
                if lv_lex is not None:
                    weather_root_override = root.model_copy(update={"forced_lexeme_id": lv_lex.lexeme_id})
                if is_weather_verb:
                    w_comp_tok = TokenIR(token_id=-92, concept_id=f"{root_lem_low}|NOUN", pos="NOUN", features={"Number": "Sing"})
                    weather_synth_comp = self._render_token(
                        w_comp_tok, {"Number": "Sing", "Case": "Acc"}, target, oov_mode, donor_state,
                        declarative_oov_chain, oov_borrowings, oov_records=oov_records, oov_cache=oov_cache,
                    )

        # Tier 2 Stassen Predicative Possession & Existential / Freeze Split (N2-9)
        stassen_poss_mode: str | None = None
        existential_freeze_loc_first = False
        exist_root_override: TokenIR | None = None
        suppress_exist_copula = False
        if (
            root_lem_low == "have"
            and subj is not None
            and obj is not None
            and target.syntax.predicative_possession != "have"
        ):
            stassen_poss_mode = target.syntax.predicative_possession
            is_neg_poss = verb_features.get("Polarity") == "Neg"
            if is_neg_poss and target.syntax.suppletive_neg_existential and "Exist=Neg" in target.syntax.analytic_markers:
                ex_neg_lex = target.find_lexeme_by_id_or_concept(target.syntax.analytic_markers["Exist=Neg"])
                if ex_neg_lex is not None:
                    exist_root_override = root.model_copy(update={"forced_lexeme_id": ex_neg_lex.lexeme_id})
                    verb_features.pop("Polarity", None)
            elif "Exist=Pos" in target.syntax.analytic_markers and stassen_poss_mode != "with":
                ex_pos_lex = target.find_lexeme_by_id_or_concept(target.syntax.analytic_markers["Exist=Pos"])
                if ex_pos_lex is not None:
                    exist_root_override = root.model_copy(update={"forced_lexeme_id": ex_pos_lex.lexeme_id})
            else:
                be_hits = target.find_lexemes_by_concept("be|VERB", pos="VERB")
                if be_hits:
                    exist_root_override = root.model_copy(update={"forced_lexeme_id": be_hits[0].lexeme_id})
                elif target.syntax.copula_strategy in {"zero_present", "zero_all"}:
                    suppress_exist_copula = True
        elif root_lem_low == "be":
            loc_ch = [
                t for t in ir.children_of(root.token_id)
                if t.dep_rel == "obl" and (t.semantic_role == "Location" or t.features.get("Prep") in {"in", "at", "on"})
            ]
            theme_ch = next(
                (t for t in ir.children_of(root.token_id) if t.dep_rel == "attr"),
                subj,
            )
            is_exist = bool(expl_tokens) or (
                target.syntax.existential_strategy == "freeze_split"
                and bool(loc_ch)
                and theme_ch is not None
                and theme_ch.features.get("Definiteness") in {None, "Ind", "Bare"}
            )
            if is_exist:
                if theme_ch is not None and verb_features.get("Polarity") != "Neg":
                    no_det = next(
                        (
                            c
                            for c in ir.children_of(theme_ch.token_id)
                            if c.dep_rel == "det" and c.concept_id.split("|", 1)[0].lower() == "no"
                        ),
                        None,
                    )
                    if (
                        no_det is not None
                        and target.syntax.suppletive_neg_existential
                        and "Exist=Neg" in target.syntax.analytic_markers
                    ):
                        visited_ids.add(no_det.token_id)
                        verb_features["Polarity"] = "Neg"
                if (
                    verb_features.get("Polarity") == "Neg"
                    and target.syntax.suppletive_neg_existential
                    and "Exist=Neg" in target.syntax.analytic_markers
                ):
                    ex_neg_lex = target.find_lexeme_by_id_or_concept(target.syntax.analytic_markers["Exist=Neg"])
                    if ex_neg_lex is not None:
                        exist_root_override = root.model_copy(update={"forced_lexeme_id": ex_neg_lex.lexeme_id})
                        verb_features.pop("Polarity", None)
                elif (
                    target.syntax.existential_strategy in {"dedicated_verb", "freeze_split"}
                    and "Exist=Pos" in target.syntax.analytic_markers
                ):
                    ex_pos_lex = target.find_lexeme_by_id_or_concept(target.syntax.analytic_markers["Exist=Pos"])
                    if ex_pos_lex is not None:
                        exist_root_override = root.model_copy(update={"forced_lexeme_id": ex_pos_lex.lexeme_id})
                if target.syntax.existential_strategy == "freeze_split" and loc_ch:
                    existential_freeze_loc_first = True

        # Tier 2 Evidentiality, Mirativity & Honorific cue extraction (N2-1, N2-6)
        explicit_tag_keys: set[str] = self._ctx().get("manual_tag_keys", set())

        def _extract_clause_pragmatics(c_tok: TokenIR, c_vf: dict[str, str], *, is_main_cl: bool) -> None:
            if target.syntax.evidentiality_system != "none":
                ev_raw = c_vf.pop("EvidentCue", None)
                ev_tag_explicit = f"tok_{c_tok.token_id}:silent:Evident" in explicit_tag_keys
                if not ev_tag_explicit:
                    for ch in ir.children_of(c_tok.token_id):
                        if ch.dep_rel == "advmod" and ch.token_id not in visited_ids:
                            lem_a = ch.concept_id.split("|", 1)[0].lower()
                            if lem_a in _TIER2_EVIDENTIAL_ADVS:
                                ev_raw = _TIER2_EVIDENTIAL_ADVS[lem_a]
                                visited_ids.add(ch.token_id)
                                break
                if ev_raw and not ev_tag_explicit:
                    c_vf["Evident"] = _coerce_evidential_for_system(ev_raw, target.syntax.evidentiality_system)
                elif is_main_cl and "Evident" not in c_vf:
                    c_vf["Evident"] = (
                        "Dir" if target.syntax.evidentiality_system in {"two_way", "three_way"} else "Vis"
                    )
            else:
                c_vf.pop("EvidentCue", None)
            if target.syntax.mirativity:
                mir_cue = c_vf.pop("MirativeCue", None)
                if "Mirative" not in c_vf:
                    for ch in ir.children_of(c_tok.token_id):
                        if ch.dep_rel == "advmod" and ch.token_id not in visited_ids:
                            lem_a = ch.concept_id.split("|", 1)[0].lower()
                            if lem_a in _TIER2_MIRATIVE_ADVS:
                                mir_cue = "Yes"
                                visited_ids.add(ch.token_id)
                                break
                if mir_cue == "Yes":
                    c_vf["Mirative"] = "Yes"
            else:
                c_vf.pop("MirativeCue", None)
            if target.syntax.honorific_system != "none":
                pol_cue = c_vf.pop("PoliteCue", None)
                pol_tag_explicit = f"tok_{c_tok.token_id}:silent:Polite" in explicit_tag_keys
                if not pol_tag_explicit:
                    has_pol_tok = pol_cue == "Form" or any(
                        t.concept_id.split("|", 1)[0].lower() in _TIER2_POLITE_CUES
                        for t in ir.tokens
                    )
                    if has_pol_tok:
                        c_vf["Polite"] = (
                            "Form" if target.syntax.honorific_system == "tv_binary"
                            else ("Polite" if target.syntax.honorific_system == "keigo" else "Krama")
                        )
                        for pt in ir.tokens:
                            if pt.concept_id.split("|", 1)[0].lower() in {"please", "kindly"}:
                                visited_ids.add(pt.token_id)
            else:
                c_vf.pop("PoliteCue", None)
            if target.syntax.discourse_particles and is_main_cl:
                for ch in ir.children_of(c_tok.token_id):
                    if ch.dep_rel == "advmod" and ch.token_id not in visited_ids:
                        lem_d = ch.concept_id.split("|", 1)[0].lower()
                        if lem_d in {"indeed", "surely", "really"} and "Discourse=Emph" in target.syntax.analytic_markers:
                            c_vf.setdefault("Discourse", "Emph")
                            visited_ids.add(ch.token_id)
                        elif lem_d in {"perhaps", "maybe"} and "Discourse=Soft" in target.syntax.analytic_markers:
                            c_vf.setdefault("Discourse", "Soft")
                            visited_ids.add(ch.token_id)

        _extract_clause_pragmatics(root, verb_features, is_main_cl=True)
        active_polite = verb_features.get("Polite")
        # Tier 3 Speaker Genderlect & Kin-Avoidance context (N3-3)
        active_speaker_gender = verb_features.get("SpeakerGender")
        if active_speaker_gender in {"Male", "Female"}:
            self._ctx()["active_speaker_gender"] = active_speaker_gender
        if verb_features.get("Register") == "Avoidance":
            self._ctx()["active_kin_avoidance"] = True

        # Tier 3 Associated Motion (N3-3): coerce 5-way values down under andative_venitive
        if target.syntax.associated_motion != "none":
            am_cur = verb_features.get("AssocMot")
            if am_cur and target.syntax.associated_motion == "andative_venitive" and am_cur in {"Prior", "Conc", "Subseq"}:
                verb_features["AssocMot"] = "And"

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

        # Detect local reflexive / reciprocal voice absorption when target marks it (C1-5, N1-2)
        def _apply_local_voice_absorb(
            c_obj: TokenIR | None,
            c_obls: list[TokenIR],
            c_vf: dict[str, str],
        ) -> set[int]:
            has_refl = (
                self._paradigm_has_feature(target, "VERB", "Voice", "Refl")
                or "Voice=Refl" in target.syntax.analytic_markers
            )
            has_recip = (
                self._paradigm_has_feature(target, "VERB", "Voice", "Recip")
                or "Voice=Recip" in target.syntax.analytic_markers
            )
            if c_obj is not None:
                if _is_reciprocal_token(c_obj) and has_recip:
                    c_vf["Voice"] = "Recip"
                    return {c_obj.token_id}
                if _is_reflexive_token(c_obj) and has_refl:
                    c_vf["Voice"] = "Refl"
                    return {c_obj.token_id}
            if has_recip and "Voice" not in c_vf:
                for ot in c_obls:
                    if _is_reciprocal_token(ot) and (
                        ot.dep_rel == "iobj" or ot.semantic_role in {"Recipient", "Comitative", None}
                    ):
                        c_vf["Voice"] = "Recip"
                        return {ot.token_id}
            return set()

        def _detect_applicative(
            c_obls: list[TokenIR],
            c_vf: dict[str, str],
        ) -> int | None:
            if "Voice" in c_vf:
                return None
            for ot in c_obls:
                if ot.token_id in visited_ids or ot.dep_rel == "vocative":
                    continue
                appl_val = _APPLICATIVE_BY_ROLE.get(ot.semantic_role or "")
                if appl_val and (
                    self._paradigm_has_feature(target, "VERB", "Voice", appl_val)
                    or f"Voice={appl_val}" in target.syntax.analytic_markers
                ):
                    c_vf["Voice"] = appl_val
                    return ot.token_id
            return None

        main_obls_all = [
            t for t in ir.children_of(root.token_id) if t.dep_rel in {"iobj", "obl", "vocative"}
        ]
        absorbed_voice_ids = _apply_local_voice_absorb(obj, main_obls_all, verb_features)
        main_applied_obl_id = _detect_applicative(
            [o for o in main_obls_all if o.token_id not in absorbed_voice_ids], verb_features
        )

        # Polypersonal object indexing (ObjPerson / ObjNumber — C1-5)
        if obj is not None and obj.token_id not in absorbed_voice_ids:
            verb_features["ObjPerson"] = obj.features.get("Person", "3")
            verb_features["ObjNumber"] = obj.features.get("Number", "Sing")
        # Tri-personal indirect object indexing (IobjPerson / IobjNumber — E3-2)
        iobj = next(
            (t for t in ir.children_of(root.token_id) if t.dep_rel == "iobj"),
            None,
        )
        if iobj is not None and iobj.token_id not in absorbed_voice_ids and (
            self._paradigm_has_feature(target, "VERB", "IobjPerson", iobj.features.get("Person", "3"))
            or self._paradigm_has_feature(target, "VERB", "IobjNumber", iobj.features.get("Number", "Sing"))
        ):
            verb_features["IobjPerson"] = iobj.features.get("Person", "3")
            verb_features["IobjNumber"] = iobj.features.get("Number", "Sing")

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

        # Interrogative mood from punctuation/sentence_type (C1-5) or verb_morphology polar Q strategy
        if (
            (
                ir.punctuation == "?"
                or getattr(ir, "sentence_type", "") == "interrogative"
                or (
                    getattr(ir, "question_type", "") == "polar"
                    and target.syntax.polar_q_strategy == "verb_morphology"
                )
            )
            and "Mood" not in verb_features
            and (
                target.syntax.polar_q_strategy == "verb_morphology"
                or self._paradigm_has_feature(target, "VERB", "Mood", "Int")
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

        def _pick_case_for_role(
            role_name: str, tok_pos: UniversalPOS, prep_lemma: str | None = None
        ) -> str:
            prep_low = (prep_lemma or "").strip().lower()
            prep_chains: dict[str, tuple[str, ...]] = {
                "in": ("Ine", "Loc"),
                "inside": ("Ine", "Loc"),
                "within": ("Ine", "Loc"),
                "into": ("Ill", "All", "Loc"),
                "out_of": ("Ela", "Abl"),
                "on": ("Sup", "Loc"),
                "upon": ("Sup", "Loc"),
                "onto": ("Subl", "All", "Loc"),
                "off": ("Del", "Abl"),
                "off_of": ("Del", "Abl"),
                "at": ("Ade", "Appr", "Loc"),
                "by": ("Ade", "Loc"),
                "near": ("Appr", "Ade", "Loc"),
                "beside": ("Appr", "Ade", "Loc"),
                "toward": ("Ori", "All", "Dat"),
                "towards": ("Ori", "All", "Dat"),
                "until": ("Term", "All", "Loc"),
                "up_to": ("Term", "All", "Loc"),
                "without": ("Abe",),
                "like": ("Equ", "Sim", "Ess"),
                "because_of": ("Caus", "Abl"),
                "against": ("Mal", "Dat"),
                "lest": ("Avrs", "Abl"),
                "avoiding": ("Avrs", "Abl"),
                "from_fear": ("Avrs", "Abl"),
            }
            if prep_low in prep_chains:
                for cand_c in prep_chains[prep_low]:
                    if self._paradigm_has_case(target, tok_pos, cand_c):
                        return cand_c
            chains: dict[str, tuple[str, ...]] = {
                "Recipient": ("Dat", "All"),
                "Beneficiary": ("Ben", "Purp", "Dat"),
                "Location": ("Loc", "Ine", "Ade", "Sup"),
                "Goal": ("All", "Ill", "Subl", "Dat", "Loc"),
                "Source": ("Abl", "Ela", "Del"),
                "Path": ("Perl", "Loc", "Abl"),
                "Instrument": ("Ins",),
                "Comitative": ("Com", "Prop", "Ins"),
                "Possessor": ("Gen",),
                "Partitive": ("Part", "Gen"),
                "Essive": ("Ess", "Equ", "Loc", "Nom"),
                "Vocative": ("Voc", "Nom"),
                "Terminative": ("Term", "All", "Loc"),
                "Abessive": ("Abe",),
                "Proprietive": ("Prop", "Com", "Ins"),
                "Translative": ("Trans", "Ess", "All"),
                "Equative": ("Equ", "Sim", "Ess"),
                "Causal": ("Caus", "Abl"),
                "Purposive": ("Purp", "Ben", "Dat"),
                "Malefactive": ("Mal", "Dat"),
            }
            candidates = chains.get(role_name, ("Abl",))
            for cand_c in candidates:
                if self._paradigm_has_case(target, tok_pos, cand_c):
                    return cand_c
            return candidates[0]

        def _pick_first_attested_case(tok_pos: UniversalPOS, choices: tuple[str, ...]) -> str:
            for cand_c in choices:
                if self._paradigm_has_case(target, tok_pos, cand_c):
                    return cand_c
            return choices[-1]

        def _resolve_clause_cases(
            c_root: TokenIR,
            c_subj: TokenIR | None,
            c_obj: TokenIR | None,
            c_subj_lex: Lexeme | None,
            c_obj_lex: Lexeme | None,
            *,
            is_main: bool,
            c_vf: dict[str, str],
        ) -> tuple[str, str, str | None]:
            al = target.syntax.alignment
            is_tr = c_obj is not None
            s_pos: UniversalPOS = c_subj.pos if c_subj is not None else "NOUN"
            o_pos: UniversalPOS = c_obj.pos if c_obj is not None else "NOUN"
            voice_ov: str | None = None

            if al == "erg_abs":
                s_c = "Erg" if is_tr else "Abs"
                o_c = "Abs"
            elif al == "split_ergative":
                axis = target.syntax.split_ergative_axis
                use_erg = False
                if axis == "tam":
                    use_erg = (
                        c_vf.get("Tense") in {"Past", "RemPast"}
                        or c_vf.get("Aspect") in {"Perf", "Prf"}
                    )
                elif axis == "animacy":
                    s_rank = _silverstein_rank(c_subj, c_subj_lex) if c_subj is not None else 0
                    use_erg = s_rank < 5
                else:  # clause_type
                    use_erg = is_main
                if use_erg:
                    s_c = "Erg" if is_tr else "Abs"
                    o_c = "Abs"
                else:
                    s_c = "Nom"
                    o_c = "Acc"
            elif al == "active_stative":
                if is_tr:
                    s_c = _pick_first_attested_case(s_pos, ("Agt", "Erg", "Nom"))
                    o_c = _pick_first_attested_case(o_pos, ("Pat", "Abs", "Acc"))
                else:
                    v_lem = c_root.concept_id.split("|", 1)[0].lower()
                    if target.syntax.active_stative_mode == "fluid_s" and c_root.features.get("Volition") == "NonVol":
                        is_pat = True
                    else:
                        is_pat = v_lem in _PATIENTIVE_INTRANSITIVE_LEMMAS and v_lem not in _AGENTIVE_INTRANSITIVE_LEMMAS
                    s_c = (
                        _pick_first_attested_case(s_pos, ("Pat", "Abs", "Acc"))
                        if is_pat
                        else _pick_first_attested_case(s_pos, ("Agt", "Erg", "Nom"))
                    )
                    o_c = _pick_first_attested_case(o_pos, ("Pat", "Abs", "Acc"))
            elif al == "tripartite":
                if is_tr:
                    s_c = "Erg"
                    o_c = "Acc"
                else:
                    s_c = _pick_first_attested_case(s_pos, ("Intr", "Abs", "Nom"))
                    o_c = "Acc"
            elif al == "direct_inverse":
                s_rank = _silverstein_rank(c_subj, c_subj_lex) if c_subj is not None else 0
                o_rank = _silverstein_rank(c_obj, c_obj_lex) if c_obj is not None else 0
                if is_tr:
                    c_vf["Direction"] = "Dir" if s_rank >= o_rank else "Inv"
                s_c = _pick_first_attested_case(s_pos, ("Nom", "Abs"))
                o_c = _pick_first_attested_case(o_pos, ("Abs", "Nom"))
            elif al == "marked_nominative":
                s_c = _pick_first_attested_case(s_pos, ("Nom", "Erg"))
                o_c = _pick_first_attested_case(o_pos, ("Abs", "Acc", "Nom"))
            elif al == "double_oblique":
                is_past_perf = (
                    c_vf.get("Tense") in {"Past", "RemPast"}
                    or c_vf.get("Aspect") in {"Perf", "Prf"}
                )
                if is_tr and is_past_perf:
                    s_c = _pick_first_attested_case(s_pos, ("Acc", "Obl", "Erg"))
                    o_c = _pick_first_attested_case(o_pos, ("Acc", "Obl"))
                else:
                    s_c = "Nom"
                    o_c = "Acc"
            elif al == "symmetrical_voice":
                obj_is_def = c_obj is not None and c_obj.features.get("Definiteness") == "Def"
                if obj_is_def or c_vf.get("Voice") in {"Pass", "PV"}:
                    voice_ov = "PV"
                    s_c = _pick_first_attested_case(s_pos, ("Gen", "Erg", "Nom"))
                    o_c = _pick_first_attested_case(o_pos, ("Nom", "Abs"))
                else:
                    voice_ov = "AV"
                    s_c = _pick_first_attested_case(s_pos, ("Nom", "Abs"))
                    o_c = _pick_first_attested_case(o_pos, ("Gen", "Acc", "Abs"))
            else:
                s_c = "Nom"
                o_c = "Acc"

            # Silverstein DOM (demote low-animacy/indefinite objects)
            dom = target.syntax.dom_threshold
            if dom != "none" and dom != "all" and c_obj is not None:
                o_rank = _silverstein_rank(c_obj, c_obj_lex)
                if dom == "definite":
                    keep_dom = c_obj.features.get("Definiteness") == "Def"
                else:
                    keep_dom = o_rank >= _SILVERSTEIN_THRESHOLDS.get(dom, 0)
                if not keep_dom:
                    o_c = _pick_first_attested_case(o_pos, ("Abs", "Nom"))

            # Silverstein DSM (demote high-animacy subjects from marked Ergative)
            dsm = target.syntax.dsm_threshold
            if dsm != "none" and c_subj is not None and s_c == "Erg":
                s_rank = _silverstein_rank(c_subj, c_subj_lex)
                if s_rank >= _DSM_THRESHOLDS.get(dsm, 99):
                    s_c = _pick_first_attested_case(s_pos, ("Abs", "Nom"))

            return s_c, o_c, voice_ov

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
            "Terminative": "Term",
            "Abessive": "Abe",
            "Proprietive": "Prop",
            "Translative": "Trans",
            "Equative": "Equ",
            "Causal": "Caus",
            "Purposive": "Purp",
            "Malefactive": "Mal",
            "Aversive": "Avrs",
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
                elif strat == "conjoined":
                    # Stassen conjoined comparative: "[X is big], Y not big"
                    items_m.extend(realize_np(cmp_std, "Nom"))
                    neg_ref = target.syntax.analytic_markers.get("Polarity=Neg", "not|PART")
                    neg_lex = target.find_lexeme_by_id_or_concept(neg_ref)
                    if neg_lex is not None:
                        neg_surf = render_lexeme_surface(target, neg_lex, {}, neg_lex.ipa)
                        items_m.append(
                            (
                                neg_surf,
                                "".join(neg_lex.ipa),
                                RenderedTokenEvent(
                                    surface=neg_surf,
                                    ipa="".join(neg_lex.ipa),
                                    concept_id="Polarity=Neg",
                                    pos=neg_lex.pos,
                                    root_label="NEG",
                                    feature_tags=[],
                                    is_analytic_marker=True,
                                ),
                            )
                        )
                    pos_feats = {k: v for k, v in m_feats.items() if k != "Degree"}
                    items_m.append(
                        self._render_token(
                            mod,
                            pos_feats,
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
            if active_polite and tok.pos == "PRON" and "Polite" not in tok_feats:
                tok_feats["Polite"] = active_polite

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
                elif self._paradigm_has_feature(target, "NOUN", "Number", "Quadral") and (
                    any(c.concept_id in {"four|NUM", "4|NUM"} for c in nummods)
                ):
                    tok_feats["Number"] = "Quadral"
                elif self._paradigm_has_feature(target, "NOUN", "Number", "GrPaucal") and (
                    any(c.concept_id.split("|", 1)[0].lower() in {"several", "many"} for c in (*mods, *explicit_dets))
                ):
                    tok_feats["Number"] = "GrPaucal"

                # Transnumeral / Mass noun number neutralisation (N2-2)
                cand_lx_cnt = self._resolve_lexeme(tok, dict(tok_feats), target)
                if (target.syntax.countability_system == "transnumeral" and nummods) or (
                    resolve_countability(cand_lx_cnt, tok.concept_id) == "Mass"
                ):
                    tok_feats["Number"] = "Sing"

                # Specificity cues ('certain'/'specific' -> Spec, 'any' -> NonSpec — N2-5)
                if target.syntax.specificity_marking:
                    kept_m_sp: list[TokenIR] = []
                    for m_sp in mods:
                        m_sp_l = m_sp.concept_id.split("|", 1)[0].lower()
                        if m_sp_l in {"certain", "specific"} and "Specificity" not in tok_feats:
                            tok_feats["Specificity"] = "Spec"
                            visited_ids.add(m_sp.token_id)
                        elif m_sp_l == "any" and "Specificity" not in tok_feats:
                            tok_feats["Specificity"] = "NonSpec"
                            visited_ids.add(m_sp.token_id)
                        else:
                            kept_m_sp.append(m_sp)
                    mods = kept_m_sp
                    kept_d_sp: list[TokenIR] = []
                    for d_sp in explicit_dets:
                        d_sp_l = d_sp.concept_id.split("|", 1)[0].lower()
                        if d_sp_l == "any" and "Specificity" not in tok_feats:
                            tok_feats["Specificity"] = "NonSpec"
                            visited_ids.add(d_sp.token_id)
                        else:
                            kept_d_sp.append(d_sp)
                    explicit_dets = kept_d_sp

                # Kiowa-Tanoan Inverse Number (E3-2)
                if self._paradigm_has_feature(target, "NOUN", "Number", "Inverse"):
                    cand_lx_inv = self._resolve_lexeme(tok, dict(tok_feats), target)
                    if cand_lx_inv is not None:
                        def_num = cand_lx_inv.inherent_features.get("DefaultNumber", "Sing")
                        req_num = tok_feats.get("Number", "Sing")
                        if req_num in {"Sing", "Plur"} and req_num != def_num:
                            tok_feats["Number"] = "Inverse"

                # Nominal Tense (NomTense=Past/Fut — E3-2)
                if mods:
                    kept_mods: list[TokenIR] = []
                    for m_tok in mods:
                        m_lem = m_tok.concept_id.split("|", 1)[0].lower()
                        if m_lem in {"former", "ex", "late"} and self._paradigm_has_feature(target, "NOUN", "NomTense", "Past"):
                            tok_feats["NomTense"] = "Past"
                            visited_ids.add(m_tok.token_id)
                        elif m_lem in {"future", "prospective"} and self._paradigm_has_feature(target, "NOUN", "NomTense", "Fut"):
                            tok_feats["NomTense"] = "Fut"
                            visited_ids.add(m_tok.token_id)
                        else:
                            kept_mods.append(m_tok)
                    mods = kept_mods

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

            # Construct state head marking (Semitic/Nilotic — N2-5)
            is_construct_head = False
            if target.syntax.construct_state and poss and tok.pos in {"NOUN", "PROPN"}:
                is_construct_head = True
                tok_feats["State"] = "Const"
                tok_feats.pop("Definiteness", None)

            # Determine possession marking locus & alienability split before rendering head noun (N1-1)
            head_mark_poss = False
            dep_mark_poss = True
            use_al_linker = False
            poss_type: str | None = None
            absorbed_poss = False
            if poss and tok.pos in {"NOUN", "PROPN"}:
                primary_poss = poss[0]
                poss_person = (
                    "3"
                    if primary_poss.pos in {"NOUN", "PROPN"}
                    else primary_poss.features.get("Person", "3")
                )
                poss_number = primary_poss.features.get("Number", "Sing")
                poss_clus = primary_poss.features.get("Clusivity")
                has_any_poss_aff = self._paradigm_has_poss_affix(target, head_lex, tok.pos)
                locus = target.syntax.possession_locus
                if is_construct_head and locus != "double":
                    head_mark_poss = False
                    dep_mark_poss = False
                    use_al_linker = False
                elif target.syntax.alienability_distinction:
                    poss_type = resolve_poss_type(head_lex, tok.concept_id)
                    if poss_type == "Inal":
                        head_mark_poss = has_any_poss_aff
                        dep_mark_poss = locus == "double"
                        use_al_linker = False
                    else:
                        if self._paradigm_has_poss_affix(target, head_lex, tok.pos, poss_type="Al"):
                            head_mark_poss = True
                            dep_mark_poss = locus == "double"
                            use_al_linker = False
                        elif "Poss=Al" in target.syntax.analytic_markers:
                            head_mark_poss = False
                            dep_mark_poss = False
                            use_al_linker = True
                        else:
                            head_mark_poss = False
                            dep_mark_poss = True
                            use_al_linker = False
                else:
                    if locus == "dependent":
                        head_mark_poss = False
                        dep_mark_poss = True
                    elif locus == "head":
                        head_mark_poss = has_any_poss_aff
                        dep_mark_poss = False
                    elif locus == "double":
                        head_mark_poss = has_any_poss_aff
                        dep_mark_poss = True
                    else:  # zero
                        head_mark_poss = False
                        dep_mark_poss = False
                if head_mark_poss:
                    tok_feats["PossPerson"] = poss_person
                    tok_feats["PossNumber"] = poss_number
                    if poss_clus:
                        tok_feats["PossClusivity"] = poss_clus
                    if poss_type:
                        tok_feats["PossType"] = poss_type

            # Populate PossPerson/PossNumber on reflexive pronoun stems that inflect possessively (e.g. kendi-m)
            if (
                _is_reflexive_token(tok)
                and head_lex is not None
                and self._paradigm_has_poss_affix(target, head_lex, head_lex.pos)
            ):
                tok_feats.setdefault("PossPerson", tok_feats.get("Person", "3"))
                tok_feats.setdefault("PossNumber", tok_feats.get("Number", "Sing"))

            # Possessive classifier (N2-2) overrides linker strategy when configured
            poss_clf_key: str | None = None
            if (
                poss
                and tok.pos in {"NOUN", "PROPN"}
                and target.syntax.classifier_system in {"possessive", "numeral_and_possessive"}
            ):
                p_clf_cls = resolve_noun_classifier(head_lex, tok.concept_id)
                for p_cand in (f"PossClf={p_clf_cls}", "PossClf=GEN"):
                    if p_cand in target.syntax.analytic_markers:
                        poss_clf_key = p_cand
                        use_al_linker = True
                        head_mark_poss = False
                        dep_mark_poss = False
                        break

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
                n_val = parse_english_cardinal(num_tok.concept_id.split("|", 1)[0])
                comp_num = None
                if n_val is not None and (
                    target.syntax.numeral_base != "decimal"
                    or self._resolve_lexeme(num_tok, {}, target) is None
                ):
                    sub_t = num_tok.features.get("NumType", "Card")
                    comp_num = compose_numeral_value(
                        n_val,
                        target.syntax.numeral_base,
                        target,
                        subtype=sub_t if sub_t in {"Card", "Ord", "Dist", "Mult"} else "Card",  # type: ignore[arg-type]
                    )
                if comp_num:
                    for n_cid, n_ipa, n_gl in comp_num:
                        n_surf = target.phonology.ipa_to_orthography(n_ipa)
                        n_fmt = target.phonology.format_ipa(n_ipa)
                        num_items.append(
                            (
                                n_surf,
                                n_fmt,
                                RenderedTokenEvent(
                                    surface=n_surf,
                                    ipa=n_fmt,
                                    concept_id=n_cid,
                                    pos="NUM",
                                    root_label=n_gl,
                                    feature_tags=[],
                                ),
                            )
                        )
                else:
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
            unmarked_poss_case = "Abs" if target.syntax.alignment == "erg_abs" else "Nom"
            for p_tok in poss:
                if head_mark_poss and not dep_mark_poss and not use_al_linker:
                    if p_tok.pos == "PRON" and p_tok.features.get("Focus") != "Contrastive":
                        visited_ids.add(p_tok.token_id)
                        absorbed_poss = True
                    else:
                        p_items, _ = realize_np_parts(p_tok, unmarked_poss_case, None)
                        inline_poss_items.extend(p_items)
                    continue
                if use_al_linker:
                    al_marker_key = poss_clf_key or "Poss=Al"
                    al_root_lbl = (
                        f"POSS.{poss_clf_key.split('=', 1)[1]}"
                        if poss_clf_key
                        else "AL.POSS"
                    )
                    al_ref = target.syntax.analytic_markers.get(al_marker_key)
                    al_lex = target.find_lexeme_by_id_or_concept(al_ref) if al_ref else None
                    if al_lex is not None:
                        al_par = target.get_paradigm(al_lex.pos, al_lex.inflection_class)
                        if al_par is not None and any("PossPerson" in a.features for a in al_par.affixes):
                            clf_feats: dict[str, str] = {
                                "PossPerson": (
                                    "3"
                                    if p_tok.pos in {"NOUN", "PROPN"}
                                    else p_tok.features.get("Person", "3")
                                ),
                                "PossNumber": p_tok.features.get("Number", "Sing"),
                            }
                            if p_tok.features.get("Clusivity"):
                                clf_feats["PossClusivity"] = p_tok.features["Clusivity"]
                            clf_ipa, clf_tags = al_par.inflect(al_lex, clf_feats, word_gen=target.phonology.word_gen)
                            clf_surf = render_lexeme_surface(target, al_lex, clf_feats, clf_ipa)
                            clf_item = (
                                clf_surf,
                                "".join(clf_ipa),
                                RenderedTokenEvent(
                                    surface=clf_surf,
                                    ipa="".join(clf_ipa),
                                    concept_id=al_marker_key,
                                    pos=al_lex.pos,
                                    root_label=al_root_lbl,
                                    feature_tags=list(clf_tags),
                                    is_analytic_marker=True,
                                ),
                            )
                            if p_tok.pos == "PRON" and p_tok.features.get("Focus") != "Contrastive":
                                visited_ids.add(p_tok.token_id)
                                absorbed_poss = True
                                inline_poss_items.append(clf_item)
                            else:
                                p_items, _ = realize_np_parts(p_tok, unmarked_poss_case, None)
                                if target.syntax.genitive_order == "possessor_possessed":
                                    inline_poss_items.extend(p_items + [clf_item])
                                else:
                                    inline_poss_items.extend([clf_item] + p_items)
                        else:
                            al_surf = render_lexeme_surface(target, al_lex, {}, al_lex.ipa)
                            al_item = (
                                al_surf,
                                "".join(al_lex.ipa),
                                RenderedTokenEvent(
                                    surface=al_surf,
                                    ipa="".join(al_lex.ipa),
                                    concept_id=al_marker_key,
                                    pos=al_lex.pos,
                                    root_label=al_root_lbl,
                                    feature_tags=[],
                                    is_analytic_marker=True,
                                ),
                            )
                            p_items, _ = realize_np_parts(p_tok, unmarked_poss_case, None)
                            if target.syntax.genitive_order == "possessor_possessed":
                                inline_poss_items.extend(p_items + [al_item])
                            else:
                                inline_poss_items.extend([al_item] + p_items)
                        continue
                if not head_mark_poss and not dep_mark_poss and not use_al_linker:
                    p_items, _ = realize_np_parts(p_tok, unmarked_poss_case, None)
                    inline_poss_items.extend(p_items)
                    continue
                p_items, p_used_prep = realize_np_parts(p_tok, "Gen", "Possessor")
                # Suffixaufnahme: stack head noun's outer Case suffix onto genitive possessor (E3-2)
                if target.syntax.suffixaufnahme and role_case not in {"", "Nom", "Abs", "Gen"} and p_items:
                    p_par = target.get_paradigm(p_tok.pos, "default")
                    if p_par is not None:
                        outer_rules = [
                            a for a in p_par.affixes
                            if a.position == "suffix" and a.features.get("Case") == role_case and a.ipa
                        ]
                        if outer_rules:
                            suf_ipa = outer_rules[0].ipa
                            suf_orth = target.phonology.ipa_to_orthography(suf_ipa)
                            last_s, last_i, last_ev = p_items[-1]
                            new_s = f"{last_s}{suf_orth}"
                            new_i = f"{last_i}{''.join(suf_ipa)}"
                            p_items[-1] = (
                                new_s,
                                new_i,
                                last_ev.model_copy(
                                    update={
                                        "surface": new_s,
                                        "ipa": new_i,
                                        "feature_tags": list(last_ev.feature_tags) + [role_case.upper()],
                                    }
                                ),
                            )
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
                    # Tier 2/3 Demonstrative / Spatial Deixis marker override (E2-5, N3-3)
                    dx_val = d_tok.features.get("Deixis")
                    if (
                        dx_val
                        and (
                            target.syntax.spatial_deixis_system != "none"
                            or target.syntax.demonstrative_system in {"three_way", "three_way_visibility"}
                        )
                        and f"Deixis={dx_val}" in target.syntax.analytic_markers
                    ):
                        dx_ref = target.syntax.analytic_markers[f"Deixis={dx_val}"]
                        dx_lex = target.find_lexeme_by_id_or_concept(dx_ref)
                        if dx_lex is not None:
                            d_tok = d_tok.model_copy(update={"forced_lexeme_id": dx_lex.lexeme_id})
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
                    (not inline_poss_items and not absorbed_poss and not is_construct_head)
                    or target.syntax.possessive_cooccurs_with_article
                )
                # Swedish-style Double Definiteness: bare Def gets bound suffix only; modified Def gets both (N2-5)
                if (
                    target.syntax.double_definiteness
                    and def_val == "Def"
                    and not mods
                    and not nummods
                    and self._paradigm_has_feature(target, "NOUN", "Definiteness", "Def")
                ):
                    allow_article_with_poss = False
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
                            d_prefs, d_stem, d_sufs, d_feat_tags = det_par.inflect_parts(det_lex, det_feats, word_gen=target.phonology.word_gen)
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

            np_order_spec = target.syntax.np_modifier_order
            if num_items:
                # Numeral classifier attachment right after numeral (N2-2)
                if (
                    tok.pos == "NOUN"
                    and target.syntax.classifier_system in {"numeral", "numeral_and_possessive"}
                ):
                    n_clf_cls = resolve_noun_classifier(head_lex, tok.concept_id)
                    clf_ref = (
                        target.syntax.analytic_markers.get(f"Clf={n_clf_cls}")
                        or target.syntax.analytic_markers.get("Clf=GEN")
                    )
                    clf_key = f"Clf={n_clf_cls}" if f"Clf={n_clf_cls}" in target.syntax.analytic_markers else "Clf=GEN"
                    clf_lex = target.find_lexeme_by_id_or_concept(clf_ref) if clf_ref else None
                    if clf_lex is not None:
                        c_surf = render_lexeme_surface(target, clf_lex, {}, clf_lex.ipa)
                        num_items = num_items + [
                            (
                                c_surf,
                                "".join(clf_lex.ipa),
                                RenderedTokenEvent(
                                    surface=c_surf,
                                    ipa="".join(clf_lex.ipa),
                                    concept_id=clf_key,
                                    pos=clf_lex.pos,
                                    root_label=f"CLF.{n_clf_cls}",
                                    feature_tags=[],
                                    is_analytic_marker=True,
                                ),
                            )
                        ]

            sp_item_opt: tuple[str, str, RenderedTokenEvent] | None = None
            spec_val = tok_feats.get("Specificity")
            if spec_val and not self._paradigm_has_feature(target, "NOUN", "Specificity", spec_val):
                sp_ref = target.syntax.analytic_markers.get(f"Specificity={spec_val}")
                sp_lex = target.find_lexeme_by_id_or_concept(sp_ref) if sp_ref else None
                if sp_lex is not None:
                    sp_surf = render_lexeme_surface(target, sp_lex, {}, sp_lex.ipa)
                    sp_item_opt = (
                        sp_surf,
                        "".join(sp_lex.ipa),
                        RenderedTokenEvent(
                            surface=sp_surf,
                            ipa="".join(sp_lex.ipa),
                            concept_id=f"Specificity={spec_val}",
                            pos=sp_lex.pos,
                            root_label=spec_val.upper(),
                            feature_tags=[],
                            is_analytic_marker=True,
                        ),
                    )

            obv_item_opt: tuple[str, str, RenderedTokenEvent] | None = None
            obv_val = tok_feats.get("Obviative")
            if (
                obv_val == "Obv"
                and target.syntax.obviation
                and not self._paradigm_has_feature(target, "NOUN", "Obviative", "Obv")
            ):
                obv_ref = target.syntax.analytic_markers.get("Obviative=Obv")
                obv_lex = target.find_lexeme_by_id_or_concept(obv_ref) if obv_ref else None
                if obv_lex is not None:
                    obv_surf = render_lexeme_surface(target, obv_lex, {}, obv_lex.ipa)
                    obv_item_opt = (
                        obv_surf,
                        "".join(obv_lex.ipa),
                        RenderedTokenEvent(
                            surface=obv_surf,
                            ipa="".join(obv_lex.ipa),
                            concept_id="Obviative=Obv",
                            pos=obv_lex.pos,
                            root_label="OBV",
                            feature_tags=[],
                            is_analytic_marker=True,
                        ),
                    )

            if np_order_spec != "auto" and set(np_order_spec.split("_")) == {"Dem", "Num", "Adj", "N"}:
                n_slot: list[tuple[str, str, RenderedTokenEvent]] = comp_items + [(head_surf, head_ipa, head_ev)]
                if inline_poss_items:
                    if target.syntax.genitive_order == "possessor_possessed":
                        n_slot = inline_poss_items + n_slot
                    else:
                        n_slot = n_slot + inline_poss_items
                dem_slot = list(det_items)
                if sp_item_opt is not None:
                    dem_slot = dem_slot + [sp_item_opt] if target.syntax.det_noun_order == "noun_det" else [sp_item_opt] + dem_slot
                if obv_item_opt is not None:
                    dem_slot = dem_slot + [obv_item_opt] if target.syntax.det_noun_order == "noun_det" else [obv_item_opt] + dem_slot
                np_slots: dict[str, list[tuple[str, str, RenderedTokenEvent]]] = {
                    "N": n_slot,
                    "Adj": adj_items,
                    "Num": num_items,
                    "Dem": dem_slot,
                }
                core_np = []
                for slot_key in np_order_spec.split("_"):
                    core_np.extend(np_slots[slot_key])
            else:
                core_np = comp_items + [(head_surf, head_ipa, head_ev)]
                if target.syntax.adj_noun_order == "adj_noun":
                    core_np = adj_items + core_np
                else:
                    core_np = core_np + adj_items

                if num_items:
                    if target.syntax.num_noun_order == "noun_num":
                        core_np = core_np + num_items
                    else:
                        core_np = num_items + core_np

                if sp_item_opt is not None:
                    core_np = core_np + [sp_item_opt] if target.syntax.det_noun_order == "noun_det" else [sp_item_opt] + core_np

                if obv_item_opt is not None:
                    core_np = core_np + [obv_item_opt] if target.syntax.det_noun_order == "noun_det" else [obv_item_opt] + core_np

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
                if target.syntax.rel_clause_order == "ihrc":
                    # Internally Headed Relative Clause: insert head noun inside the RC before final element
                    if rc_items:
                        ins_at = max(1, len(rc_items) - 1) if len(rc_items) > 1 else 0
                        core_np = rc_items[:ins_at] + core_np + rc_items[ins_at:]
                    else:
                        core_np = core_np + rc_items
                elif target.syntax.rel_clause_order == "rel_n":
                    core_np = rc_items + core_np
                elif target.syntax.rel_clause_order == "n_rel":
                    core_np = core_np + rc_items
                else:  # correlative: hoisted ahead of NP head / clause
                    core_np = rc_items + core_np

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
                    # Conjugated / inflected adposition with pronominal object (E2-5)
                    adp_par = (
                        target.get_paradigm("ADP", adp_lex.inflection_class)
                        if (target.syntax.adposition_inflection and tok.pos == "PRON")
                        else None
                    )
                    if adp_par is not None and adp_par.affixes:
                        inf_adp_feats = {
                            k: v for k, v in tok_feats.items() if k in {"Person", "Number", "Gender"}
                        }
                        a_ipa, a_tags = adp_par.inflect(adp_lex, inf_adp_feats, word_gen=target.phonology.word_gen)
                        a_surf = render_lexeme_surface(target, adp_lex, inf_adp_feats, a_ipa)
                        core_np = [
                            (
                                a_surf,
                                target.phonology.format_ipa(a_ipa),
                                RenderedTokenEvent(
                                    surface=a_surf,
                                    ipa=target.phonology.format_ipa(a_ipa),
                                    concept_id=adp_concept_key,
                                    pos="ADP",
                                    root_label=sem_role[:3].upper(),
                                    feature_tags=list(a_tags),
                                    is_analytic_marker=True,
                                ),
                            )
                        ]
                        used_preposition = True
                    elif target.syntax.adposition_order == "circumposition" or f"Role={sem_role}:post" in target.syntax.analytic_markers:
                        a_surf = render_lexeme_surface(target, adp_lex, {}, adp_lex.ipa)
                        r_lbl = prep_lemma.upper() if (prep_lemma and adp_concept_key != f"Role={sem_role}") else sem_role[:3].upper()
                        pre_item = (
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
                        post_ref = target.syntax.analytic_markers.get(f"Role={sem_role}:post")
                        post_lex = target.find_lexeme_by_id_or_concept(post_ref, pos="ADP") if post_ref else None
                        if post_lex is not None:
                            p_surf = render_lexeme_surface(target, post_lex, {}, post_lex.ipa)
                            post_item = (
                                p_surf,
                                "".join(post_lex.ipa),
                                RenderedTokenEvent(
                                    surface=p_surf,
                                    ipa="".join(post_lex.ipa),
                                    concept_id=f"Role={sem_role}:post",
                                    pos="ADP",
                                    root_label=f"{r_lbl}.POST",
                                    feature_tags=[],
                                    is_analytic_marker=True,
                                ),
                            )
                            core_np = [pre_item] + core_np + [post_item]
                        else:
                            core_np = [pre_item] + core_np
                        used_preposition = True
                    elif target.syntax.adposition_order == "relational_noun":
                        rn_ref = target.syntax.analytic_markers.get(f"Role={sem_role}:reln")
                        rn_lex = target.find_lexeme_by_id_or_concept(rn_ref) if rn_ref else adp_lex
                        if rn_lex is None:
                            rn_lex = adp_lex
                        rn_surf = render_lexeme_surface(target, rn_lex, {}, rn_lex.ipa)
                        rn_item = (
                            rn_surf,
                            "".join(rn_lex.ipa),
                            RenderedTokenEvent(
                                surface=rn_surf,
                                ipa="".join(rn_lex.ipa),
                                concept_id=f"Role={sem_role}:reln",
                                pos=rn_lex.pos,
                                root_label=sem_role[:3].upper(),
                                feature_tags=[],
                                is_analytic_marker=True,
                            ),
                        )
                        if target.syntax.genitive_order == "possessor_possessed":
                            core_np = core_np + [rn_item]
                        else:
                            core_np = [rn_item] + core_np
                    else:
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

            # Attach Topic / Focus information-structure particles (N2-7)
            info_s = tok_feats.get("InfoStruct")
            if not info_s and target.syntax.topic_focus_marking != "none":
                if tok_feats.get("Focus") == "Contrastive":
                    info_s = "Foc"
                elif tok.dep_rel == "nsubj" and tok.head_id == ir.root_id and target.syntax.topic_focus_marking in {"topic_only", "topic_and_focus"}:
                    info_s = "Top"
                elif tok.features.get("PronType") == "Int" and target.syntax.topic_focus_marking in {"focus_only", "topic_and_focus"}:
                    info_s = "Foc"
            if info_s in {"Top", "Foc"}:
                is_ref = target.syntax.analytic_markers.get(f"InfoStruct={info_s}")
                is_lex = target.find_lexeme_by_id_or_concept(is_ref) if is_ref else None
                if is_lex is not None:
                    is_surf = render_lexeme_surface(target, is_lex, {}, is_lex.ipa)
                    is_item = (
                        is_surf,
                        "".join(is_lex.ipa),
                        RenderedTokenEvent(
                            surface=is_surf,
                            ipa="".join(is_lex.ipa),
                            concept_id=f"InfoStruct={info_s}",
                            pos=is_lex.pos,
                            root_label=info_s.upper(),
                            feature_tags=[],
                            is_analytic_marker=True,
                        ),
                    )
                    if target.syntax.adposition_order == "preposition":
                        core_np = [is_item] + core_np
                    else:
                        core_np = core_np + [is_item]

            # Attach NP-scoped clitics (E2-4)
            if core_np and target.syntax.clitics:
                _verbal_cl_dims = {"Tense", "Aspect", "Mood", "Polarity", "Voice", "Evident", "Mirative", "Polite", "SwitchRef", "AssocMot"}
                for cl in target.syntax.clitics:
                    if cl.host_pos not in {"NP", "NOUN", "ANY"}:
                        continue
                    if cl.host_pos == "ANY" and (
                        cl.placement in {"wackernagel_2p", "phrase_edge_initial", "phrase_edge_final", "mesoclitic"}
                        or any(d in _verbal_cl_dims for d in cl.features)
                    ):
                        continue
                    if not cl.ipa:
                        continue
                    if cl.features and not all(tok_feats.get(fk) == fv for fk, fv in cl.features.items()):
                        continue
                    cl_surf = target.phonology.ipa_to_orthography(cl.ipa)
                    cl_gl = cl.gloss_label or "=".join(cl.features.values()).upper() or "CL"
                    if cl.placement in {"proclitic", "phrase_edge_initial"}:
                        core_np[0] = _attach_clitic_to_item(
                            core_np[0], cl.ipa, cl_surf, cl_gl, before=True, join=cl.orthography_join
                        )
                    elif cl.placement in {"enclitic", "phrase_edge_final"}:
                        core_np[-1] = _attach_clitic_to_item(
                            core_np[-1], cl.ipa, cl_surf, cl_gl, before=False, join=cl.orthography_join
                        )

            return core_np, used_preposition

        def realize_np(tok: TokenIR, role_case: str, sem_role: str | None = None) -> list[tuple[str, str, RenderedTokenEvent]]:
            items, _ = realize_np_parts(tok, role_case, sem_role)
            return items

        # Determine core case labels across all 6 alignments + Silverstein DOM/DSM (E2-5, E2-6)
        obj_lex = self._resolve_lexeme(obj, dict(obj.features), target) if obj is not None else None
        if target.syntax.classifier_system == "verbal":
            clf_target_lex = obj_lex if obj is not None else subj_lex
            clf_target_cid = obj.concept_id if obj is not None else (subj.concept_id if subj is not None else "")
            if clf_target_cid and any(
                "ObjClass" in a.features for p in target.paradigms.values() if p.pos == "VERB" for a in p.affixes
            ):
                verb_features["ObjClass"] = resolve_noun_classifier(clf_target_lex, clf_target_cid)
        subj_case, obj_case, main_voice_ov = _resolve_clause_cases(
            root, subj, obj, subj_lex, obj_lex, is_main=True, c_vf=verb_features
        )
        if main_voice_ov is not None:
            verb_features["Voice"] = main_voice_ov
        # Antipassive valency rewrite on ergative clauses with indefinite/demoted object (N2-3)
        antip_demoted_obj = False
        if (
            subj_case == "Erg"
            and obj is not None
            and obj.token_id not in absorbed_voice_ids
            and (
                self._paradigm_has_feature(target, "VERB", "Voice", "Antip")
                or "Voice=Antip" in target.syntax.analytic_markers
            )
            and (
                verb_features.get("Voice") == "Antip"
                or obj.features.get("Definiteness") in {None, "Ind", "Bare"}
            )
        ):
            verb_features["Voice"] = "Antip"
            subj_case = "Abs"
            obj_case = _pick_first_attested_case(obj.pos, ("Ins", "Dat", "Abl", "Gen", "Obl"))
            antip_demoted_obj = True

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
            matrix_subj: TokenIR | None = None,
            matrix_verb: TokenIR | None = None,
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

            eff_c_subj = c_subj or (
                matrix_subj
                if (not is_main and c_root.dep_rel in {"conj", "xcomp"} and matrix_subj is not None)
                else None
            )
            is_svc_link = (
                not is_main
                and target.syntax.clause_chaining == "svc"
                and c_root.dep_rel in {"conj", "xcomp"}
                and _subjects_corefer(matrix_subj, eff_c_subj)
            )
            is_converb_link = (
                not is_main
                and target.syntax.clause_chaining == "converb"
                and c_root.dep_rel in {"advcl", "conj"}
            )

            # Subordinator / complementiser markers (suppress for SVC / synthetic converb)
            mark_items: list[tuple[str, str, RenderedTokenEvent]] = []
            for mk in c_marks:
                visited_ids.add(mk.token_id)
                if mk.concept_id == "to|PART" and c_root.dep_rel == "xcomp":
                    continue
                if is_svc_link or (
                    is_converb_link and self._paradigm_has_feature(target, "VERB", "VerbForm", "Conv")
                ):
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
            if not is_main:
                _extract_clause_pragmatics(c_root, c_vf, is_main_cl=False)
                if target.syntax.clause_chaining == "switch_reference" and c_root.dep_rel in {"advcl", "conj", "xcomp"}:
                    c_vf["SwitchRef"] = "SS" if _subjects_corefer(matrix_subj, eff_c_subj) else "DS"
                elif is_converb_link:
                    c_vf["VerbForm"] = "Conv"
                    if not any(
                        a.features.get("VerbForm") == "Conv" and "Tense" in a.features
                        for p in target.paradigms.values() if p.pos == "VERB" for a in p.affixes
                    ):
                        c_vf.pop("Tense", None)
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
                # Tier 3 Logophoric Pronouns & Long-Distance Reflexives inside ccomp/xcomp (N3-3)
                if (
                    target.syntax.logophoric_pronouns
                    and c_root.dep_rel == "ccomp"
                    and matrix_verb is not None
                    and matrix_verb.concept_id.split("|", 1)[0].lower() in _SPEECH_THOUGHT_VERBS
                    and c_subj is not None
                    and c_subj.pos == "PRON"
                    and c_subj.features.get("Person") == "3"
                ):
                    if c_subj.features.get("Logophoric") == "Yes" or (
                        c_subj.features.get("Logophoric") != "No" and _subjects_corefer(matrix_subj, c_subj)
                    ):
                        c_subj = c_subj.model_copy(
                            update={"features": {**c_subj.features, "Logophoric": "Yes"}}
                        )
                        log_ref = target.syntax.analytic_markers.get("Logophoric=Yes")
                        log_lex = target.find_lexeme_by_id_or_concept(log_ref) if log_ref else None
                        if log_lex is not None:
                            c_subj = c_subj.model_copy(update={"forced_lexeme_id": log_lex.lexeme_id})

                if (
                    target.syntax.long_distance_reflexive
                    and c_root.dep_rel in {"ccomp", "xcomp"}
                    and c_obj is not None
                    and c_obj.pos == "PRON"
                    and (
                        c_obj.features.get("LongDistRefl") == "Yes"
                        or (
                            matrix_subj is not None
                            and (
                                _subjects_corefer(matrix_subj, c_obj)
                                or (_is_reflexive_token(c_obj) and not _subjects_corefer(c_subj, matrix_subj))
                            )
                        )
                    )
                ):
                    ldr_ref = target.syntax.analytic_markers.get("Reflex=LongDist")
                    ldr_lex = target.find_lexeme_by_id_or_concept(ldr_ref) if ldr_ref else None
                    if ldr_lex is not None:
                        c_obj = c_obj.model_copy(
                            update={"forced_lexeme_id": ldr_lex.lexeme_id, "features": {**c_obj.features, "Reflex": "LongDist"}}
                        )

                # Tier 3 Obviation (Algonquian Prox/Obv) when 2+ 3rd-person arguments co-occur (N3-3)
                if target.syntax.obviation:
                    c_subj_is_3 = c_subj is not None and (
                        c_subj.pos in {"NOUN", "PROPN"} or c_subj.features.get("Person") == "3"
                    )
                    c_obj_is_3 = c_obj is not None and (
                        c_obj.pos in {"NOUN", "PROPN"} or c_obj.features.get("Person") == "3"
                    )
                    if c_subj_is_3 and c_obj_is_3 and c_subj is not None and c_obj is not None:
                        c_subj = c_subj.model_copy(update={"features": {**c_subj.features, "Obviative": "Prox"}})
                        c_obj = c_obj.model_copy(update={"features": {**c_obj.features, "Obviative": "Obv"}})

                # Tier 3 Radical Topic-Drop on non-contrastive object pronouns in embedded clauses (N3-3)
                if (
                    target.syntax.radical_topic_drop
                    and c_obj is not None
                    and c_obj.pos == "PRON"
                    and c_obj.features.get("Focus") != "Contrastive"
                    and not _is_reflexive_token(c_obj)
                    and not _is_reciprocal_token(c_obj)
                ):
                    visited_ids.add(c_obj.token_id)
                    c_obj = None

                c_obj_lex = (
                    self._resolve_lexeme(c_obj, dict(c_obj.features), target) if c_obj is not None else None
                )
                c_absorbed_voice = _apply_local_voice_absorb(c_obj, c_obls, c_vf)
                if c_absorbed_voice:
                    visited_ids.update(c_absorbed_voice)
                    if c_obj is not None and c_obj.token_id in c_absorbed_voice:
                        c_obj = None
                    c_obls = [x for x in c_obls if x.token_id not in c_absorbed_voice]

                c_subj_case, c_obj_case, c_voice_ov = _resolve_clause_cases(
                    c_root, c_subj, c_obj, c_subj_lex, c_obj_lex, is_main=is_main, c_vf=c_vf
                )
                if c_voice_ov is not None:
                    c_vf["Voice"] = c_voice_ov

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
                    skip_p = is_svc_link or (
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
                    if target.phonology.prosody.ipa_phrase_boundaries and ccomp_items:
                        ccomp_items.append(
                            ("", "|", RenderedTokenEvent(surface="", ipa="|", concept_id="PROSODY|MINOR", pos="PUNCT", root_label="|", is_analytic_marker=True))
                        )
                    eff_mat_s = subj if is_main else (c_subj or matrix_subj)
                    ccomp_items.extend(
                        realize_clause(
                            cc_cl,
                            is_main=False,
                            matrix_subj=eff_mat_s,
                            matrix_verb=c_root,
                        )
                    )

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

            # Polar question inversion strategy (E1-6) + Tier 2 word orders (E2-6)
            order_s = target.syntax.clause_order
            if (
                is_main
                and ir.question_type == "polar"
                and target.syntax.polar_q_strategy == "inversion"
            ):
                local_items: list[tuple[str, str, RenderedTokenEvent]] = (
                    c_verb_phrase + c_subj_phrase + eff_obj
                )
                rest_obls = c_obl_phrases
                rest_advs = c_adv_items
            elif order_s == "V2":
                if is_main:
                    if c_adv_items:
                        fronted = c_adv_items[:1]
                        rest_advs = c_adv_items[1:]
                        rest_obls = c_obl_phrases
                        rest_args = c_subj_phrase + eff_obj
                    elif c_subj_phrase:
                        fronted = c_subj_phrase
                        rest_advs = c_adv_items
                        rest_obls = c_obl_phrases
                        rest_args = eff_obj
                    else:
                        fronted = eff_obj
                        rest_advs = c_adv_items
                        rest_obls = c_obl_phrases
                        rest_args = []
                    v_fin = c_verb_phrase[:1]
                    v_nonfin = c_verb_phrase[1:]
                    local_items = fronted + v_fin + rest_args + rest_obls + rest_advs + v_nonfin
                    rest_obls = []
                    rest_advs = []
                else:
                    local_items = c_subj_phrase + eff_obj + c_verb_phrase
                    rest_obls = c_obl_phrases
                    rest_advs = c_adv_items
            elif order_s == "topic_focus_verb":
                # Upgraded Topic -> Other -> Focus -> Verb ordering (N2-7)
                top_items: list[tuple[str, str, RenderedTokenEvent]] = []
                foc_items: list[tuple[str, str, RenderedTokenEvent]] = []
                mid_items: list[tuple[str, str, RenderedTokenEvent]] = []
                for bucket in (c_subj_phrase, eff_obj, c_obl_phrases):
                    if not bucket:
                        continue
                    if any(it[2].concept_id == "InfoStruct=Top" for it in bucket):
                        top_items.extend(bucket)
                    elif any(it[2].concept_id == "InfoStruct=Foc" for it in bucket):
                        foc_items.extend(bucket)
                    else:
                        mid_items.extend(bucket)
                local_items = top_items + mid_items + foc_items + c_verb_phrase + c_adv_items
                rest_obls = []
                rest_advs = []
            elif existential_freeze_loc_first and is_main:
                # Freeze Split existential order: [Location] + [Exist] + [Indefinite Theme] (N2-9)
                local_items = c_obl_phrases + c_verb_phrase + c_subj_phrase + eff_obj + c_adv_items
                rest_obls = []
                rest_advs = []
            elif order_s == "free":
                # Non-configurational free order: topic/focus/salience-first relying on case morphology (E3-3)
                local_items = c_obl_phrases + c_subj_phrase + eff_obj + c_verb_phrase + c_adv_items
                rest_obls = []
                rest_advs = []
            elif order_s == "s_aux_o_v_x":
                if len(c_verb_phrase) >= 2:
                    aux_part = c_verb_phrase[:1]
                    main_v_part = c_verb_phrase[1:]
                    local_items = c_subj_phrase + aux_part + eff_obj + main_v_part + c_obl_phrases + c_adv_items
                else:
                    local_items = c_subj_phrase + eff_obj + c_verb_phrase + c_obl_phrases + c_adv_items
                rest_obls = []
                rest_advs = []
            else:
                cmap = {"S": c_subj_phrase, "O": eff_obj, "V": c_verb_phrase}
                local_items = []
                for ch in order_s:
                    local_items.extend(cmap.get(ch, []))
                rest_obls = c_obl_phrases
                rest_advs = c_adv_items

            if (c_obj_phrase or ccomp_items) and c_comp_phrases:
                local_items.extend(c_comp_phrases)
            local_items.extend(rest_obls)
            local_items.extend(rest_advs)

            # Subordinate adverbial clauses (advcl) — SOV converbs precede finite matrix verb (N2-4)
            eff_mat_subj = subj if is_main else (c_subj or matrix_subj)
            advcl_items: list[tuple[str, str, RenderedTokenEvent]] = []
            for avcl in c_advcls:
                if avcl.token_id not in visited_ids:
                    advcl_items.extend(realize_clause(avcl, is_main=False, matrix_subj=eff_mat_subj))
            if advcl_items:
                if target.phonology.prosody.ipa_phrase_boundaries:
                    b_ev = ("", "|", RenderedTokenEvent(surface="", ipa="|", concept_id="PROSODY|MINOR", pos="PUNCT", root_label="|", is_analytic_marker=True))
                    if target.syntax.clause_chaining == "converb" and order_s == "SOV":
                        local_items = advcl_items + [b_ev] + local_items
                    else:
                        local_items = local_items + [b_ev] + advcl_items
                elif target.syntax.clause_chaining == "converb" and order_s == "SOV":
                    local_items = advcl_items + local_items
                else:
                    local_items.extend(advcl_items)

            # Clefting for focused constituents when topic_focus_marking == "cleft" (N2-7)
            if is_main and target.syntax.topic_focus_marking == "cleft":
                foc_tok = next(
                    (
                        t for t in ir.children_of(c_root.token_id)
                        if t.features.get("InfoStruct") == "Foc" or t.features.get("Focus") == "Contrastive"
                    ),
                    None,
                )
                if foc_tok is not None and c_obj_phrase and foc_tok.dep_rel == "obj":
                    cleft_ref = target.syntax.analytic_markers.get("InfoStruct=Foc")
                    cleft_lex = target.find_lexeme_by_id_or_concept(cleft_ref) if cleft_ref else None
                    if cleft_lex is not None:
                        cl_s = render_lexeme_surface(target, cleft_lex, {}, cleft_lex.ipa)
                        cl_it = (
                            cl_s, "".join(cleft_lex.ipa),
                            RenderedTokenEvent(
                                surface=cl_s, ipa="".join(cleft_lex.ipa),
                                concept_id="InfoStruct=Foc", pos=cleft_lex.pos,
                                root_label="FOC", feature_tags=[], is_analytic_marker=True,
                            ),
                        )
                        rest_no_obj = [it for it in local_items if id(it) not in {id(x) for x in c_obj_phrase}]
                        local_items = [cl_it] + c_obj_phrase + rest_no_obj

            # Sentence-final discourse / modal particles (N2-7)
            if is_main and target.syntax.discourse_particles:
                disc_val = c_root.features.get("Discourse")
                if not disc_val:
                    if ir.punctuation == "!":
                        disc_val = "Excl"
                    elif any(t.concept_id.split("|", 1)[0].lower() in {"indeed", "surely", "really"} for t in ir.tokens):
                        disc_val = "Emph"
                    elif any(t.concept_id.split("|", 1)[0].lower() in {"perhaps", "maybe"} for t in ir.tokens):
                        disc_val = "Soft"
                if disc_val:
                    dp_ref = target.syntax.analytic_markers.get(f"Discourse={disc_val}")
                    dp_lex = target.find_lexeme_by_id_or_concept(dp_ref) if dp_ref else None
                    if dp_lex is not None:
                        dp_s = render_lexeme_surface(target, dp_lex, {}, dp_lex.ipa)
                        local_items.append(
                            (
                                dp_s, "".join(dp_lex.ipa),
                                RenderedTokenEvent(
                                    surface=dp_s, ipa="".join(dp_lex.ipa),
                                    concept_id=f"Discourse={disc_val}", pos=dp_lex.pos,
                                    root_label=f"DISC.{disc_val.upper()}", feature_tags=[], is_analytic_marker=True,
                                ),
                            )
                        )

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
            if (
                is_main
                and ir.question_type == "polar"
                and target.syntax.polar_q_strategy in {"particle_initial", "particle_final"}
                and not self._paradigm_has_feature(target, "VERB", "Mood", "Int")
            ):
                strat_q = target.syntax.polar_q_strategy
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

            # Tier 3 Speaker Genderlect sentence-final particle (N3-3)
            if is_main and target.syntax.speaker_genderlect != "none":
                sg_val = c_root.features.get("SpeakerGender") or self._ctx().get("active_speaker_gender")
                if sg_val in {"Male", "Female"}:
                    sg_ref = target.syntax.analytic_markers.get(f"SpeakerGender={sg_val}")
                    sg_lex = target.find_lexeme_by_id_or_concept(sg_ref) if sg_ref else None
                    if sg_lex is not None:
                        sg_surf = render_lexeme_surface(target, sg_lex, {}, sg_lex.ipa)
                        local_items.append(
                            (
                                sg_surf,
                                "".join(sg_lex.ipa),
                                RenderedTokenEvent(
                                    surface=sg_surf,
                                    ipa="".join(sg_lex.ipa),
                                    concept_id=f"SpeakerGender={sg_val}",
                                    pos=sg_lex.pos,
                                    root_label=f"SG.{sg_val.upper()}",
                                    feature_tags=[],
                                    is_analytic_marker=True,
                                ),
                            )
                        )

            if mark_items:
                local_items = mark_items + local_items

            # Attach clause-scoped & Wackernagel 2P clitics (E2-4)
            if local_items and target.syntax.clitics:
                for cl in target.syntax.clitics:
                    if cl.host_pos not in {"CLAUSE", "VERB", "ANY"}:
                        continue
                    if not cl.ipa:
                        continue
                    if cl.features and not all(c_vf.get(fk) == fv for fk, fv in cl.features.items()):
                        continue
                    cl_surf = target.phonology.ipa_to_orthography(cl.ipa)
                    cl_gl = cl.gloss_label or "=".join(cl.features.values()).upper() or "CL"
                    if cl.placement == "wackernagel_2p":
                        local_items[0] = _attach_clitic_to_item(
                            local_items[0], cl.ipa, cl_surf, cl_gl, before=False, join=cl.orthography_join
                        )
                    elif cl.placement == "phrase_edge_initial":
                        local_items[0] = _attach_clitic_to_item(
                            local_items[0], cl.ipa, cl_surf, cl_gl, before=True, join=cl.orthography_join
                        )
                    elif cl.placement == "phrase_edge_final":
                        local_items[-1] = _attach_clitic_to_item(
                            local_items[-1], cl.ipa, cl_surf, cl_gl, before=False, join=cl.orthography_join
                        )
                    elif cl.placement in {"proclitic", "enclitic", "mesoclitic", "endoclitic"} and c_verb_phrase:
                        v_id = id(c_verb_phrase[0])
                        for li_idx, li_item in enumerate(local_items):
                            if id(li_item) == v_id:
                                local_items[li_idx] = _attach_clitic_to_item(
                                    li_item,
                                    cl.ipa,
                                    cl_surf,
                                    cl_gl,
                                    before=(cl.placement == "proclitic"),
                                    join=cl.orthography_join,
                                    mesoclitic=(cl.placement == "mesoclitic"),
                                    endoclitic=(cl.placement == "endoclitic"),
                                )
                                break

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
                        if target.phonology.prosody.ipa_phrase_boundaries:
                            local_items = local_items + [
                                ("", "|", RenderedTokenEvent(surface="", ipa="|", concept_id="PROSODY|MINOR", pos="PUNCT", root_label="|", is_analytic_marker=True))
                            ]
                        cj_subj = next(
                            (t for t in ir.children_of(cj_cl.token_id) if t.dep_rel in {"nsubj", "nsubj:pass"}),
                            None,
                        )
                        suppress_cc_svc = (
                            target.syntax.clause_chaining == "svc"
                            and (cj_subj is None or _subjects_corefer(eff_mat_subj, cj_subj))
                        )
                        if cc_cl_items and not suppress_cc_svc:
                            local_items = local_items + cc_cl_items
                        cc_cl_items = []
                        local_items = local_items + realize_clause(cj_cl, is_main=False, matrix_subj=eff_mat_subj)

            return local_items

        # Subject & object resolved in original order (with Stassen predicative possession & weather rewrites)
        subj_phrase: list[tuple[str, str, RenderedTokenEvent]] = []
        obj_phrase: list[tuple[str, str, RenderedTokenEvent]] = []
        stassen_extra_obls: list[tuple[str, str, RenderedTokenEvent]] = []
        incorporated_obj: tuple[list[str], str] | None = None

        if stassen_poss_mode is not None and subj is not None and obj is not None:
            if stassen_poss_mode == "locative":
                stassen_extra_obls = realize_np(
                    subj, _pick_case_for_role("Location", subj.pos), "Location"
                )
                subj_phrase = realize_np(obj, "Abs" if target.syntax.alignment == "erg_abs" else "Nom")
            elif stassen_poss_mode == "with":
                subj_phrase = realize_np(subj, "Abs" if target.syntax.alignment == "erg_abs" else "Nom")
                stassen_extra_obls = realize_np(
                    obj, _pick_case_for_role("Comitative", obj.pos), "Comitative"
                )
            elif stassen_poss_mode == "topic":
                top_subj = subj.model_copy(update={"features": {**subj.features, "InfoStruct": "Top"}})
                subj_phrase = realize_np(top_subj, "Abs" if target.syntax.alignment == "erg_abs" else "Nom")
                obj_phrase = realize_np(obj, "Abs" if target.syntax.alignment == "erg_abs" else "Nom")
            elif stassen_poss_mode == "genitive_topic":
                poss_clone = subj.model_copy(update={"head_id": obj.token_id, "dep_rel": "nmod:poss"})
                # Realise owned NP with possessor temporarily linked via IR clone
                orig_head, orig_dep = subj.head_id, subj.dep_rel
                subj.head_id, subj.dep_rel = obj.token_id, "nmod:poss"
                try:
                    subj_phrase = realize_np(obj, "Abs" if target.syntax.alignment == "erg_abs" else "Nom")
                finally:
                    subj.head_id, subj.dep_rel = orig_head, orig_dep
                _ = poss_clone
            visited_ids.add(subj.token_id)
            visited_ids.add(obj.token_id)
        else:
            # Tier 3 Obviation (Algonquian Prox/Obv) in main clause (N3-3)
            if target.syntax.obviation:
                m_subj_3 = subj is not None and (
                    subj.pos in {"NOUN", "PROPN"} or subj.features.get("Person") == "3"
                )
                m_obj_3 = obj is not None and (
                    obj.pos in {"NOUN", "PROPN"} or obj.features.get("Person") == "3"
                )
                if m_subj_3 and m_obj_3 and subj is not None and obj is not None:
                    subj = subj.model_copy(update={"features": {**subj.features, "Obviative": "Prox"}})
                    obj = obj.model_copy(update={"features": {**obj.features, "Obviative": "Obv"}})

            if weather_synth_subj is not None:
                subj_phrase = [weather_synth_subj]
            elif subj is not None:
                skip_pro = (
                    target.syntax.pro_drop
                    and subj.pos == "PRON"
                    and subj.features.get("Focus") != "Contrastive"
                )
                if skip_pro:
                    visited_ids.add(subj.token_id)
                else:
                    subj_phrase = realize_np(subj, subj_case)

            # Ditransitive secundative/neutral alignment override (E2-6)
            has_iobj = any(t.head_id == root.token_id and t.dep_rel == "iobj" for t in ir.tokens)
            sec_theme_case = obj_case
            if has_iobj and obj is not None:
                if target.syntax.ditransitive_alignment == "secundative":
                    sec_theme_case = _pick_first_attested_case(obj.pos, ("Ins", "Abl", "Obl", obj_case))
                elif target.syntax.ditransitive_alignment == "neutral":
                    sec_theme_case = obj_case

            # Bounded Noun Incorporation (E2-4)
            if (
                obj is not None
                and obj.token_id not in absorbed_voice_ids
                and target.syntax.noun_incorporation != "none"
                and obj.pos == "NOUN"
                and (
                    target.syntax.noun_incorporation == "obligatory_generic"
                    or obj.features.get("Definiteness") in {None, "Ind", "Bare"}
                )
                and not any(c.dep_rel in {"acl:relcl", "nmod:poss"} for c in ir.children_of(obj.token_id))
                and obj_lex is not None
            ):
                o_par = target.get_paradigm(obj_lex.pos, obj_lex.inflection_class)
                o_stem = o_par.extract_stem(obj_lex) if o_par is not None else list(obj_lex.ipa)
                if o_stem:
                    incorporated_obj = (o_stem, obj.concept_id.split("|", 1)[0])
                    visited_ids.add(obj.token_id)

            if absorbed_voice_ids:
                visited_ids.update(absorbed_voice_ids)

            # Tier 3 Radical Topic-Drop on non-contrastive object pronouns (N3-3)
            drop_obj_pro = (
                target.syntax.radical_topic_drop
                and obj is not None
                and obj.pos == "PRON"
                and obj.features.get("Focus") != "Contrastive"
                and not _is_reflexive_token(obj)
                and not _is_reciprocal_token(obj)
            )
            if obj is not None and (obj.token_id in absorbed_voice_ids or incorporated_obj is not None or drop_obj_pro):
                visited_ids.add(obj.token_id)
                obj_phrase = []
            elif obj is not None:
                obj_role = "Instrument" if antip_demoted_obj else None
                obj_phrase = realize_np(obj, sec_theme_case, obj_role)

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

        if weather_synth_comp is not None:
            comp_phrases.append(weather_synth_comp)

        # Obliques, vocatives & iobjs (honouring preposition-aware spatial/peripheral cases & ditransitive alignment)
        obl_phrases: list[tuple[str, str, RenderedTokenEvent]] = list(stassen_extra_obls)
        for t in ir.tokens:
            if t.head_id == root.token_id and t.dep_rel in {"iobj", "obl", "vocative"}:
                if t.token_id in absorbed_voice_ids:
                    continue
                if main_applied_obl_id is not None and t.token_id == main_applied_obl_id:
                    # Promoted applicative object: unmarked Acc/Abs without oblique adposition (N2-3)
                    obl_phrases.extend(realize_np(t, obj_case, None))
                    continue
                if t.dep_rel == "vocative":
                    role = "Vocative"
                else:
                    role = t.semantic_role or ("Recipient" if t.dep_rel == "iobj" else "Location")
                if t.dep_rel == "iobj" and obj is not None and target.syntax.ditransitive_alignment in {"secundative", "neutral"}:
                    c_name = obj_case
                else:
                    c_name = _pick_case_for_role(role, t.pos, prep_lemma=t.features.get("Prep"))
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

        # Negative concord evaluation (E2-6)
        neg_indef_toks = [
            t for t in ir.tokens if t.concept_id.split("|", 1)[0].lower() in _NEGATIVE_INDEFINITES
        ]
        if neg_indef_toks and target.syntax.negation_concord in {"strict", "non_strict"}:
            if target.syntax.negation_concord == "strict":
                verb_features["Polarity"] = "Neg"
            else:
                # Non-strict: keep Neg when negative indefinite is post-verbal, suppress when pre-verbal
                if any(t.token_id > root.token_id for t in neg_indef_toks):
                    verb_features["Polarity"] = "Neg"
                else:
                    verb_features.pop("Polarity", None)

        # Split copula selection (ser/estar, is/tá — E2-6) + weather/existential overrides (N2-8, N2-9)
        eff_root = exist_root_override or weather_root_override or root
        if suppress_exist_copula:
            verb_phrase: list[tuple[str, str, RenderedTokenEvent]] = []
        else:
            if eff_root is root and root.concept_id == "be|VERB" and target.syntax.copula_strategy == "split_stage_individual":
                has_loc_obl = any(
                    t.head_id == root.token_id and t.dep_rel == "obl" and (t.semantic_role == "Location" or t.features.get("Prep") in {"in", "at", "on"})
                    for t in ir.tokens
                )
                has_stage_adj = any(
                    t.head_id == root.token_id
                    and t.dep_rel in {"acomp", "attr"}
                    and t.concept_id.split("|", 1)[0].lower() in _STAGE_LEVEL_ADJECTIVES
                    for t in ir.tokens
                )
                cop_key = "Copula=Stage" if (has_loc_obl or has_stage_adj or verb_features.get("Aspect") == "Prog") else "Copula=Individual"
                cop_ref = target.syntax.analytic_markers.get(cop_key)
                if cop_ref:
                    cop_lex = target.find_lexeme_by_id_or_concept(cop_ref)
                    if cop_lex is not None:
                        eff_root = root.model_copy(update={"forced_lexeme_id": cop_lex.lexeme_id})

            # Tier 3 Posture-Verb BLC Types II/III (Ameka & Levinson — N3-3)
            if eff_root is root and root.concept_id == "be|VERB" and target.syntax.posture_blc != "none":
                has_loc_blc = any(
                    t.head_id == root.token_id
                    and t.dep_rel == "obl"
                    and (t.semantic_role == "Location" or t.features.get("Prep") in {"in", "on", "at", "under", "near", "beside"})
                    for t in ir.tokens
                )
                if has_loc_blc:
                    fig_tok = subj or next((t for t in ir.children_of(root.token_id) if t.dep_rel == "attr"), None)
                    fig_lem = fig_tok.concept_id.split("|", 1)[0].lower() if fig_tok is not None else ""
                    posture_v = resolve_posture_verb(fig_lem, target.syntax.posture_blc)
                    p_ref = target.syntax.analytic_markers.get(f"Posture={posture_v.capitalize()}")
                    p_lex = target.find_lexeme_by_id_or_concept(p_ref) if p_ref else None
                    if p_lex is None:
                        p_hits = target.find_lexemes_by_concept(f"{posture_v}|VERB", pos="VERB")
                        p_lex = p_hits[0] if p_hits else None
                    if p_lex is not None:
                        eff_root = root.model_copy(update={"forced_lexeme_id": p_lex.lexeme_id})

            verb_phrase = self._render_verb_cluster(
                eff_root,
                verb_features,
                target,
                oov_mode,
                donor_state,
                declarative_oov_chain,
                oov_borrowings,
                oov_records=oov_records,
                oov_cache=oov_cache,
                modal_auxs=modal_auxs,
                incorporated_obj=incorporated_obj,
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

        if target.phonology.prosody.ipa_phrase_boundaries and ipas:
            if target.phonology.prosody.intonation_profile == "declar_fall_q_rise" and ir.punctuation == "?":
                ipas = [*ipas, "↗", "‖"]
            else:
                ipas = [*ipas, "‖"]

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
        incorporated_obj: tuple[list[str], str] | None = None,
    ) -> list[tuple[str, str, RenderedTokenEvent]]:
        cluster: list[tuple[str, str, RenderedTokenEvent]] = []

        # Zero copula omission (E2-6)
        if root.concept_id == "be|VERB" and target.syntax.copula_strategy in {"zero_present", "zero_all"}:
            omit = target.syntax.copula_strategy == "zero_all" or (
                verb_features.get("Tense", "Pres") == "Pres"
                and verb_features.get("Polarity") != "Neg"
                and verb_features.get("Mood", "Ind") in {None, "Ind"}
            )
            if omit:
                return []

        # Negative auxiliary strategy (Finnish-style inflected neg verb + bare connegative main verb)
        neg_aux_item: tuple[str, str, RenderedTokenEvent] | None = None
        if (
            verb_features.get("Polarity") == "Neg"
            and target.syntax.negation_strategy == "negative_auxiliary"
            and not self._paradigm_has_feature(target, "VERB", "Polarity", "Neg")
        ):
            neg_ref = target.syntax.analytic_markers.get("Polarity=Neg", "not|PART")
            neg_lex = target.find_lexeme_by_id_or_concept(neg_ref)
            if neg_lex is not None:
                neg_par = target.get_paradigm(neg_lex.pos, neg_lex.inflection_class)
                n_agr = {
                    k: verb_features[k] for k in ("Person", "Number", "Tense") if k in verb_features
                }
                if neg_par is not None and neg_par.affixes:
                    n_ipa, n_tags = neg_par.inflect(neg_lex, n_agr, word_gen=target.phonology.word_gen)
                else:
                    n_ipa, n_tags = list(neg_lex.ipa), []
                n_surf = render_lexeme_surface(target, neg_lex, n_agr, n_ipa)
                neg_aux_item = (
                    n_surf,
                    target.phonology.format_ipa(n_ipa),
                    RenderedTokenEvent(
                        surface=n_surf,
                        ipa=target.phonology.format_ipa(n_ipa),
                        concept_id="Polarity=Neg",
                        pos=neg_lex.pos,
                        root_label="NEG",
                        feature_tags=list(n_tags),
                        is_analytic_marker=True,
                    ),
                )
                verb_features = {k: v for k, v in verb_features.items() if k not in {"Person", "Number", "Polarity"}}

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
                        a_ipa, a_gl = aux_p.inflect(aux_lex, aux_feats, word_gen=target.phonology.word_gen)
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
                        incorporated_obj=incorporated_obj,
                    )
                ]

        # Analytic TAMV + Tier 2 markers when not covered synthetically (C1-5, N2-1, N2-4, N2-6)
        if cluster:
            extra_particles: list[tuple[str, str, RenderedTokenEvent]] = []
            for dim_key in ("Voice", "Aspect", "Mood", "Evident", "Mirative", "Polite", "SwitchRef", "AssocMot"):
                dim_val = verb_features.get(dim_key)
                if not dim_val or (dim_key == "Mood" and dim_val == "Ind"):
                    continue
                if (
                    dim_key == "Mood"
                    and dim_val == "Int"
                    and target.syntax.polar_q_strategy in {"particle_initial", "particle_final", "verb_morphology"}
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

        # Negation particle if Polarity=Neg (including bipartite Jespersen ne...pas & negative auxiliary)
        if neg_aux_item is not None:
            cluster.insert(0, neg_aux_item)
        elif (
            verb_features.get("Polarity") == "Neg"
            and target.syntax.negation_strategy == "bipartite"
            and self._paradigm_has_feature(target, "VERB", "Polarity", "Neg")
        ):
            # Bound ne-/v_neg affix already on verb; still append post-verbal bipartite particle
            post_ref = target.syntax.analytic_markers.get("Polarity=Neg:post")
            post_lex = target.find_lexeme_by_id_or_concept(post_ref) if post_ref else None
            if post_lex is not None:
                p_surf = render_lexeme_surface(target, post_lex, {}, post_lex.ipa)
                cluster.append(
                    (
                        p_surf,
                        "".join(post_lex.ipa),
                        RenderedTokenEvent(
                            surface=p_surf,
                            ipa="".join(post_lex.ipa),
                            concept_id="Polarity=Neg:post",
                            pos=post_lex.pos,
                            root_label="NEG",
                            feature_tags=[],
                            is_analytic_marker=True,
                        ),
                    )
                )
        elif verb_features.get("Polarity") == "Neg" and not self._paradigm_has_feature(
            target, "VERB", "Polarity", "Neg"
        ):
            neg_ref = target.syntax.analytic_markers.get("Polarity=Neg:pre") or target.syntax.analytic_markers.get("Polarity=Neg", "not|PART")
            neg_lex = target.find_lexeme_by_id_or_concept(neg_ref, pos="PART") or target.find_lexeme_by_id_or_concept(neg_ref)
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
                        pos=neg_lex.pos,
                        root_label="NEG",
                        feature_tags=[],
                        is_analytic_marker=True,
                    ),
                )
                if target.syntax.negation_strategy == "bipartite":
                    cluster.insert(0, neg_item)
                    post_ref = target.syntax.analytic_markers.get("Polarity=Neg:post")
                    post_lex = target.find_lexeme_by_id_or_concept(post_ref) if post_ref else neg_lex
                    if post_lex is not None:
                        p_surf = render_lexeme_surface(target, post_lex, {}, post_lex.ipa)
                        cluster.append(
                            (
                                p_surf,
                                "".join(post_lex.ipa),
                                RenderedTokenEvent(
                                    surface=p_surf,
                                    ipa="".join(post_lex.ipa),
                                    concept_id="Polarity=Neg:post",
                                    pos=post_lex.pos,
                                    root_label="NEG",
                                    feature_tags=[],
                                    is_analytic_marker=True,
                                ),
                            )
                        )
                elif target.syntax.negation_strategy == "post_verbal_particle":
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
            if not cands and (tok.concept_id == "self|PRON" or features.get("Reflex") in {"Yes", "LongDist"}):
                cands = target.find_lexemes_by_concept("self|PRON", pos="PRON")
                if not cands:
                    cands = [
                        l for l in target.lexicon.values()
                        if l.pos == "PRON" and l.inherent_features.get("Reflex") in {"Yes", "LongDist"}
                    ]
            if cands:
                sp_gen = self._ctx().get("active_speaker_gender")
                scored_feats = dict(features)
                if sp_gen in {"Male", "Female"} and "SpeakerGender" not in scored_feats:
                    scored_feats["SpeakerGender"] = sp_gen
                best = sorted(
                    cands,
                    key=lambda l: sum(
                        1 for k, v in l.inherent_features.items() if scored_feats.get(k) == v
                    )
                    - sum(
                        2
                        for k, v in l.inherent_features.items()
                        if k in scored_feats and scored_feats[k] != v
                    ),
                    reverse=True,
                )
                return best[0]

        cands = target.find_lexemes_by_concept(tok.concept_id, pos=tok.pos)
        if not cands:
            cands = target.find_lexemes_by_concept(tok.concept_id)
        if not cands:
            return None
        # Tier 3 Kin-Avoidance Register (Dyalŋuy) lexical doublet selection (N3-3)
        if self._ctx().get("active_kin_avoidance") and len(cands) > 1:
            avoid_c = [l for l in cands if l.inherent_features.get("Register") == "Avoidance"]
            if avoid_c:
                cands = avoid_c
        elif len(cands) > 1:
            non_avoid = [l for l in cands if l.inherent_features.get("Register") != "Avoidance"]
            if non_avoid:
                cands = non_avoid
        polite_req = features.get("Polite")
        if polite_req and len(cands) > 1:
            exact_p = [l for l in cands if l.inherent_features.get("Polite") == polite_req]
            if exact_p:
                cands = exact_p
            elif polite_req in _HIGH_POLITE_TIERS:
                formal_c = [l for l in cands if l.register == "formal"]
                if formal_c:
                    cands = formal_c
            elif polite_req in _LOW_POLITE_TIERS:
                low_c = [l for l in cands if l.register in {"colloquial", "neutral"}]
                if low_c:
                    cands = low_c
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
        incorporated_obj: tuple[list[str], str] | None = None,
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
                        prefs, _, sufs, feat_tags = unreg_par.inflect_parts(dummy, features, word_gen=target.phonology.word_gen)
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
            prefs, stem_base, sufs, feat_tags = paradigm.inflect_parts(lex, features, word_gen=target.phonology.word_gen)
            if incorporated_obj is not None:
                inc_ipa, inc_label = incorporated_obj
                stem_base = list(inc_ipa) + list(stem_base)
                feat_tags = [inc_label.upper()] + list(feat_tags)
            inf_ipa = prefs + stem_base + sufs
            if prefs:
                prefix_len = len(target.phonology.ipa_to_orthography(prefs))
        else:
            irreg = resolve_irregular_form(lex, features)
            if irreg is not None:
                inf_ipa, feat_tags, _ = irreg
            else:
                inf_ipa, feat_tags = list(lex.ipa), []
            if incorporated_obj is not None:
                inc_ipa, inc_label = incorporated_obj
                inf_ipa = list(inc_ipa) + list(inf_ipa)
                feat_tags = [inc_label.upper()] + list(feat_tags)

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
    def _paradigm_has_poss_affix(
        state: LanguageState,
        lex: Lexeme | None,
        pos: UniversalPOS,
        *,
        poss_type: str | None = None,
    ) -> bool:
        def _matches(par: MorphParadigm) -> bool:
            for aff in par.affixes:
                if "PossPerson" not in aff.features:
                    continue
                if poss_type is not None and aff.features.get("PossType") != poss_type:
                    continue
                return True
            return False

        if lex is not None:
            par = state.get_paradigm(lex.pos, lex.inflection_class)
            if par is not None and _matches(par):
                return True
        par_def = state.get_paradigm(pos, "default")
        if par_def is not None and _matches(par_def):
            return True
        for p in state.paradigms.values():
            if p.pos == pos and _matches(p):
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
