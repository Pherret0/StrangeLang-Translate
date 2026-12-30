"""Morphological paradigm and clause/phrase syntax profile models."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from strangelang_translate.models.lexicon import Lexeme, UniversalPOS, parse_feature_key, serialise_feature_key
from strangelang_translate.models.segment import parse_segment
from strangelang_translate.models.stem_mutations import StemMutationRule, apply_stem_mutation

if TYPE_CHECKING:
    from strangelang_translate.models.phonology import FeatureEngine, ProsodyConfig


INALIENABLE_NOUN_LEMMAS: frozenset[str] = frozenset(
    {
        # Body parts
        "arm", "back", "beard", "belly", "blood", "body", "bone", "brain", "breath",
        "cheek", "chest", "chin", "ear", "elbow", "eye", "face", "finger", "flesh",
        "foot", "forehead", "hair", "hand", "head", "heart", "heel", "hip", "horn",
        "jaw", "knee", "leg", "lip", "liver", "lung", "mouth", "nail", "neck", "nose",
        "rib", "shoulder", "skin", "skull", "soul", "tail", "thigh", "throat", "thumb",
        "toe", "tongue", "tooth", "wing", "wrist",
        # Kinship
        "aunt", "brother", "child", "cousin", "daughter", "family", "father",
        "grandfather", "grandmother", "grandson", "granddaughter", "husband", "kin",
        "mother", "nephew", "niece", "parent", "relative", "sibling", "sister", "son",
        "uncle", "wife",
        # Intimate / relational
        "name", "shadow", "spirit", "voice", "home",
    }
)


def resolve_poss_type(lexeme: Lexeme | None, concept_id: str) -> Literal["Inal", "Al"]:
    """Resolve whether a noun is inalienable (``Inal``) or alienable (``Al``)."""
    if lexeme is not None:
        explicit = lexeme.inherent_features.get("PossType")
        if explicit in {"Inal", "Al"}:
            return explicit  # type: ignore[return-value]
    candidates: list[str] = [concept_id]
    if lexeme is not None:
        candidates.extend(lexeme.concepts)
    for cid in candidates:
        lemma = cid.split("|", 1)[0].lower().replace("_", " ").strip()
        if lemma in INALIENABLE_NOUN_LEMMAS:
            return "Inal"
    return "Al"


MASS_NOUN_LEMMAS: frozenset[str] = frozenset(
    {
        "water", "blood", "fire", "snow", "rain", "wind", "sand", "gold", "silver",
        "iron", "wood", "meat", "milk", "food", "air", "salt", "dust", "mud", "ash",
        "smoke", "ice", "grass", "oil", "honey", "wine", "bread", "stone", "flesh",
    }
)

CLASSIFIER_BY_LEMMA: dict[str, str] = {
    # Human
    "man": "HUM", "woman": "HUM", "person": "HUM", "child": "HUM", "boy": "HUM", "girl": "HUM",
    "king": "HUM", "queen": "HUM", "mother": "HUM", "father": "HUM", "brother": "HUM",
    "sister": "HUM", "son": "HUM", "daughter": "HUM", "friend": "HUM", "warrior": "HUM",
    "teacher": "HUM", "doctor": "HUM", "hunter": "HUM", "husband": "HUM", "wife": "HUM",
    # Animate non-human
    "dog": "ANIM", "cat": "ANIM", "horse": "ANIM", "wolf": "ANIM", "bird": "ANIM",
    "fish": "ANIM", "bear": "ANIM", "deer": "ANIM", "fox": "ANIM", "snake": "ANIM",
    "cow": "ANIM", "bull": "ANIM", "sheep": "ANIM", "goat": "ANIM", "pig": "ANIM",
    # Long / rigid
    "sword": "LONG", "spear": "LONG", "tree": "LONG", "stick": "LONG", "road": "LONG",
    "river": "LONG", "bone": "LONG", "arrow": "LONG", "knife": "LONG", "staff": "LONG",
    # Flat
    "leaf": "FLAT", "book": "FLAT", "cloth": "FLAT", "skin": "FLAT", "shield": "FLAT",
    "table": "FLAT", "door": "FLAT", "map": "FLAT", "letter": "FLAT",
    # Round
    "stone": "ROUND", "apple": "ROUND", "star": "ROUND", "sun": "ROUND", "moon": "ROUND",
    "eye": "ROUND", "head": "ROUND", "egg": "ROUND", "ball": "ROUND", "ring": "ROUND",
    "fruit": "ROUND", "seed": "ROUND",
}


def resolve_countability(lexeme: Lexeme | None, concept_id: str) -> Literal["Count", "Mass"]:
    """Resolve whether a noun behaves as ``Count`` or ``Mass``."""
    if lexeme is not None:
        explicit = lexeme.inherent_features.get("Countability")
        if explicit in {"Count", "Mass"}:
            return explicit  # type: ignore[return-value]
    candidates = [concept_id]
    if lexeme is not None:
        candidates.extend(lexeme.concepts)
    for cid in candidates:
        lemma = cid.split("|", 1)[0].lower().replace("_", " ").strip()
        if lemma in MASS_NOUN_LEMMAS:
            return "Mass"
    return "Count"


def resolve_noun_classifier(lexeme: Lexeme | None, concept_id: str) -> str:
    """Resolve sortal/mensural classifier tag for a noun (e.g. ``HUM``, ``ANIM``, ``LONG``, ``MEAS``, ``GEN``)."""
    if lexeme is not None:
        explicit = lexeme.inherent_features.get("Classifier")
        if explicit:
            return explicit.upper()
    candidates = [concept_id]
    if lexeme is not None:
        candidates.extend(lexeme.concepts)
    for cid in candidates:
        lemma = cid.split("|", 1)[0].lower().replace("_", " ").strip()
        if lemma in CLASSIFIER_BY_LEMMA:
            return CLASSIFIER_BY_LEMMA[lemma]
    if resolve_countability(lexeme, concept_id) == "Mass":
        return "MEAS"
    return "GEN"


_POSTURE_STAND_LEMMAS: frozenset[str] = frozenset({
    "tree", "house", "man", "woman", "person", "mountain", "tower", "wall", "door",
    "horse", "dog", "table", "chair", "bottle", "soldier", "king", "queen", "pillar",
    "building", "forest",
})
_POSTURE_LIE_LEMMAS: frozenset[str] = frozenset({
    "water", "river", "road", "book", "knife", "stone", "rock", "mat", "rug", "bed",
    "snake", "fish", "bread", "cloth", "snow", "field", "lake", "sea", "sword",
    "stick", "letter", "paper", "blanket",
})
_POSTURE_HANG_LEMMAS: frozenset[str] = frozenset({
    "leaf", "coat", "picture", "clock", "bell", "cloud", "lamp", "spider", "fruit",
    "lantern", "curtain",
})


def resolve_posture_verb(lemma: str, mode: str) -> str:
    """Resolve canonical posture/positional verb for Ameka & Levinson BLC Types II/III (N3-3)."""
    lem = lemma.split("|", 1)[0].strip().lower()
    if mode == "type_3_positional" and lem in _POSTURE_HANG_LEMMAS:
        return "hang"
    if lem in _POSTURE_STAND_LEMMAS:
        return "stand"
    if lem in _POSTURE_LIE_LEMMAS:
        return "lie"
    return "sit"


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
    position: Literal[
        "prefix", "suffix", "infix", "circumfix", "reduplication", "suprafix", "template",
        "disfix", "metathesis",
    ] = "suffix"
    slot: int = 1
    infix_anchor: Literal[
        "after_onset", "before_coda", "after_first_vowel", "before_stressed_vowel"
    ] | None = None
    ipa: list[str] = Field(default_factory=list)
    circumfix_suffix_ipa: list[str] = Field(default_factory=list)
    redup_mode: Literal[
        "full", "cv_prefix", "cvc_prefix", "cv_suffix", "cvc_suffix", "triplication"
    ] | None = None
    redup_linker_ipa: list[str] = Field(default_factory=list)
    suprafix_tone: str | None = None
    suprafix_stress: Literal["", "initial", "penultimate", "ultimate"] = ""
    suprafix_target: Literal[
        "first_vowel", "last_vowel", "all_vowels", "stressed_vowel"
    ] = "first_vowel"
    template_pattern: str | None = None
    disfix_count: int = 1
    disfix_edge: Literal["final", "initial", "final_coda", "final_rhyme"] = "final"
    metathesis_edge: Literal["final_cv", "initial_cv", "last_two"] = "final_cv"
    features: dict[str, str] = Field(default_factory=dict)
    conditioning_env: str | None = None
    source_lexeme_id: str | None = None
    gloss_label: str | None = None
    accent_effect: str | None = None

    @field_validator("ipa", "circumfix_suffix_ipa", "redup_linker_ipa", mode="before")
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


def _parse_conditioning_feature_dict(inner: str, engine: FeatureEngine) -> dict[str, bool]:
    feats: dict[str, bool] = {}
    for part in inner.split(","):
        p = part.strip()
        if p and p[0] in {"+", "-"}:
            feats[engine.normalise_feature_name(p[1:].strip())] = p[0] == "+"
    return feats


def affix_conditioning_matches(
    cond: str | None,
    stem_ipa: list[str] | None,
    engine: FeatureEngine | None = None,
    *,
    word_gen: Any = None,
) -> bool:
    """Evaluate conjunctive ``;``-separated ``AffixRule.conditioning_env`` clauses against *stem_ipa*."""
    if not cond or not cond.strip() or not stem_ipa:
        return True
    if engine is None:
        from strangelang_translate.models.phonology import get_feature_engine

        engine = get_feature_engine()

    default_dir = getattr(word_gen, "harmony_direction", "progressive") if word_gen is not None else "progressive"
    default_ctrl = getattr(word_gen, "harmony_control", "root_controlled") if word_gen is not None else "root_controlled"
    default_neut = getattr(word_gen, "harmony_neutral_behavior", "transparent") if word_gen is not None else "transparent"

    vowels = [p for p in stem_ipa if engine.matches(p, {"syl": True})]
    consonants = [p for p in stem_ipa if not engine.matches(p, {"syl": True})]

    def _parse_harmony_qualifiers(raw_clause: str) -> tuple[str, str, str, str]:
        parts = [p.strip().lower() for p in raw_clause.split(":")]
        base_key = ":".join(parts[:2])
        direction = default_dir
        control = default_ctrl
        neutral_beh = default_neut
        for q in parts[2:]:
            if q in {"progressive", "regressive", "bidirectional"}:
                direction = q
            elif q in {"dominant", "dominant_recessive"}:
                control = "dominant_recessive"
            elif q == "root_controlled":
                control = "root_controlled"
            elif q in {"opaque", "transparent"}:
                neutral_beh = q
        return base_key, direction, control, neutral_beh

    def _vowel_harmony_class(v: str, axis: str) -> str | None:
        f = engine.get_features(v)
        b, _, _ = engine.split_phone(v)
        if axis == "front_back":
            if b in {"i", "e"} and f.get("front") and not f.get("round"):
                return "neutral_front"
            if b in {"a", "ɑ"} or f.get("back") or (f.get("lo") and b != "æ" and not f.get("front")):
                return "back"
            if f.get("front"):
                return "front"
            return "neutral"
        if axis == "rounding":
            return "round" if f.get("round") else "unround"
        if axis == "atr":
            if f.get("atr"):
                return "atr"
            if f.get("rtr") or b in {"ɪ", "ʊ", "ɛ", "ɔ", "ʏ", "œ", "ʌ", "æ", "ɑ"}:
                return "rtr"
            if b in {"a", "ə", "ɐ"}:
                return "neutral_rtr"
            if b in {"i", "u", "e", "o", "y", "ø", "ɤ", "ɯ"}:
                return "atr"
            return "neutral"
        if axis == "height":
            if f.get("hi") or f.get("near_high"):
                return "high"
            if b == "a":
                return "neutral_low"
            if f.get("mid") or f.get("lo") or f.get("near_low"):
                return "low"
            return "neutral"
        if axis == "nasal":
            return "nasal" if f.get("nasalised") else "oral"
        if axis == "pharyngeal":
            if b == "ə":
                return "neutral_plain"
            if f.get("pharyngealised") or f.get("rtr") or f.get("pharyngeal") or b in {"ɑ", "ɒ", "ɔ", "ʌ"}:
                return "pharyngeal"
            return "plain"
        return None

    def _scan_vowel_trigger(axis: str, direction: str, control: str, neutral_beh: str) -> str | None:
        if not vowels:
            return None
        dominant_map = {
            "atr": "atr",
            "nasal": "nasal",
            "pharyngeal": "pharyngeal",
            "height": "high",
            "rounding": "round",
            "front_back": "front",
        }
        if control == "dominant_recessive" or direction == "bidirectional":
            dom = dominant_map.get(axis)
            if dom and any(_vowel_harmony_class(v, axis) == dom for v in vowels):
                return dom
        seq = list(reversed(vowels)) if direction == "progressive" else list(vowels)
        for v in seq:
            cls = _vowel_harmony_class(v, axis)
            if cls is None:
                continue
            if cls.startswith("neutral"):
                if neutral_beh == "opaque":
                    # Opaque neutral vowel blocks earlier triggers and imposes its own surface class
                    if cls == "neutral_front":
                        return "front"
                    if cls == "neutral_rtr":
                        return "rtr"
                    if cls == "neutral_low":
                        return "low"
                    if cls == "neutral_plain":
                        return "plain"
                    return None
                continue
            return cls
        # Fallback if all vowels were neutral
        for v in seq:
            cls = _vowel_harmony_class(v, axis)
            if cls == "neutral_front":
                return "front"
            if cls == "neutral_rtr":
                return "rtr"
            if cls == "neutral_low":
                return "low"
            if cls == "neutral_plain":
                return "plain"
        return None

    def _scan_consonant_trigger(axis: str, direction: str) -> str | None:
        seq = list(reversed(consonants)) if direction == "progressive" else list(consonants)
        for c in seq:
            f = engine.get_features(c)
            if axis == "sibilant":
                if f.get("strid") and (f.get("fricative") or f.get("affricate")):
                    return "sibilant_ant" if (f.get("ant") or f.get("alveolar") or f.get("dental")) else "sibilant_post"
            elif axis == "laryngeal":
                if f.get("stop") or f.get("affricate"):
                    return "laryngeal_marked" if (f.get("ejective") or f.get("sg") or f.get("breathy") or f.get("creaky")) else "laryngeal_plain"
            elif axis == "nasal":
                if f.get("nas"):
                    return "nasal_c"
                if f.get("voi") and (f.get("stop") or f.get("liquid")):
                    return "oral_c"
            elif axis == "liquid":
                if f.get("lat") and not f.get("fricative"):
                    return "lateral"
                if f.get("rhotic") or f.get("trill") or f.get("tap"):
                    return "rhotic"
            elif axis == "dorsal":
                if f.get("uvular"):
                    return "uvular"
                if f.get("velar"):
                    return "velar"
        return None

    for raw_clause in cond.split(";"):
        clause = raw_clause.strip()
        if not clause:
            continue
        low = clause.lower()
        if low == "after_vowel":
            if not engine.matches(stem_ipa[-1], {"syl": True}):
                return False
        elif low == "after_consonant":
            if engine.matches(stem_ipa[-1], {"syl": True}):
                return False
        elif low == "before_vowel":
            if not engine.matches(stem_ipa[0], {"syl": True}):
                return False
        elif low == "before_consonant":
            if engine.matches(stem_ipa[0], {"syl": True}):
                return False
        elif low.startswith("harmony:"):
            base_key, direction, control, neutral_beh = _parse_harmony_qualifiers(low)
            h_val = base_key.split(":", 1)[1] if ":" in base_key else ""
            if h_val in {"front", "back"}:
                trig = _scan_vowel_trigger("front_back", direction, control, neutral_beh)
                if trig is not None and trig != h_val:
                    return False
            elif h_val in {"round", "unround"}:
                trig = _scan_vowel_trigger("rounding", direction, control, neutral_beh)
                if trig is not None and trig != h_val:
                    return False
            elif h_val in {"atr", "rtr"}:
                trig = _scan_vowel_trigger("atr", direction, control, neutral_beh)
                if trig is not None and trig != h_val:
                    return False
            elif h_val in {"high", "low", "mid_low"}:
                expected = "low" if h_val == "mid_low" else h_val
                trig = _scan_vowel_trigger("height", direction, control, neutral_beh)
                if trig is not None and trig != expected:
                    return False
            elif h_val in {"nasal", "oral"}:
                trig = _scan_vowel_trigger("nasal", direction, control, neutral_beh)
                if trig is not None and trig != h_val:
                    return False
            elif h_val in {"pharyngeal", "plain"}:
                trig = _scan_vowel_trigger("pharyngeal", direction, control, neutral_beh)
                if trig is not None and trig != h_val:
                    return False
            elif h_val in {"sibilant_ant", "sibilant_post"}:
                trig = _scan_consonant_trigger("sibilant", direction)
                if trig is not None and trig != h_val:
                    return False
            elif h_val in {"laryngeal_marked", "laryngeal_plain"}:
                trig = _scan_consonant_trigger("laryngeal", direction)
                if trig is not None and trig != h_val:
                    return False
            elif h_val in {"nasal_c", "oral_c"}:
                trig = _scan_consonant_trigger("nasal", direction)
                if trig is not None and trig != h_val:
                    return False
            elif h_val in {"lateral", "rhotic"}:
                trig = _scan_consonant_trigger("liquid", direction)
                if trig is not None and trig != h_val:
                    return False
            elif h_val in {"velar", "uvular"}:
                trig = _scan_consonant_trigger("dorsal", direction)
                if trig is not None and trig != h_val:
                    return False
        elif low.startswith("final_phone:"):
            target_p = clause.split(":", 1)[1].strip()
            if stem_ipa[-1] != target_p and engine.strip_prosody(stem_ipa[-1]) != target_p:
                return False
        elif low.startswith("initial_phone:"):
            target_p = clause.split(":", 1)[1].strip()
            if stem_ipa[0] != target_p and engine.strip_prosody(stem_ipa[0]) != target_p:
                return False
        elif low.startswith("final:[") and clause.endswith("]"):
            req = _parse_conditioning_feature_dict(clause[7:-1], engine)
            if not all(engine.matches(stem_ipa[-1], {k: v}) for k, v in req.items()):
                return False
        elif low.startswith("initial:[") and clause.endswith("]"):
            req = _parse_conditioning_feature_dict(clause[9:-1], engine)
            if not all(engine.matches(stem_ipa[0], {k: v}) for k, v in req.items()):
                return False
    return True


def apply_reduplication_to_stem(
    stem_ipa: list[str],
    mode: str | None,
    engine: FeatureEngine | None = None,
    linker_ipa: list[str] | None = None,
) -> tuple[list[str], list[str], list[str]]:
    """Apply full or partial reduplication to *stem_ipa*, returning ``(prefix_part, stem_part, suffix_part)``."""
    if not stem_ipa or not mode:
        return [], list(stem_ipa), []
    eng = engine
    if eng is None:
        from strangelang_translate.models.phonology import get_feature_engine

        eng = get_feature_engine()
    linker = list(linker_ipa or [])
    if mode == "full":
        return [], list(stem_ipa), linker + list(stem_ipa)
    if mode == "triplication":
        return [], list(stem_ipa), linker + list(stem_ipa) + linker + list(stem_ipa)

    v_idxs = [i for i, p in enumerate(stem_ipa) if eng.matches(p, {"syl": True})]
    if not v_idxs:
        return [], list(stem_ipa), linker + list(stem_ipa)

    if mode == "cv_prefix":
        first_v = v_idxs[0]
        copy_seg = list(stem_ipa[: first_v + 1])
        return copy_seg + linker, list(stem_ipa), []
    if mode == "cvc_prefix":
        first_v = v_idxs[0]
        end = first_v + 1
        if end < len(stem_ipa) and not eng.matches(stem_ipa[end], {"syl": True}):
            end += 1
        copy_seg = list(stem_ipa[:end])
        return copy_seg + linker, list(stem_ipa), []
    if mode == "cv_suffix":
        last_v = v_idxs[-1]
        start = last_v
        if start > 0 and not eng.matches(stem_ipa[start - 1], {"syl": True}):
            start -= 1
        copy_seg = list(stem_ipa[start : last_v + 1])
        return [], list(stem_ipa), linker + copy_seg
    if mode == "cvc_suffix":
        last_v = v_idxs[-1]
        start = last_v
        if start > 0 and not eng.matches(stem_ipa[start - 1], {"syl": True}):
            start -= 1
        end = last_v + 1
        if end < len(stem_ipa) and not eng.matches(stem_ipa[end], {"syl": True}):
            end += 1
        copy_seg = list(stem_ipa[start:end])
        return [], list(stem_ipa), linker + copy_seg
    return [], list(stem_ipa), linker + list(stem_ipa)


def apply_suprafix_to_stem(
    stem_ipa: list[str],
    tone: str | None = None,
    stress: str = "",
    target: str = "first_vowel",
    engine: FeatureEngine | None = None,
) -> list[str]:
    """Mutate tone and/or primary stress on *stem_ipa* vowels without adding segments."""
    if not stem_ipa or (not tone and not stress):
        return list(stem_ipa)
    eng = engine
    if eng is None:
        from strangelang_translate.models.phonology import get_feature_engine

        eng = get_feature_engine()
    from strangelang_translate.models.segment import TONE_TO_FEATURE

    out = list(stem_ipa)
    v_idxs = [i for i, p in enumerate(out) if eng.matches(p, {"syl": True})]
    if not v_idxs:
        return out

    if stress:
        for i in range(len(out)):
            if out[i].startswith("\u02c8"):
                base, flags, _ = eng.split_phone(out[i])
                flags["stress"] = False
                out[i] = eng.compose_phone(base, flags, "")
        if stress == "initial":
            st_i = v_idxs[0]
        elif stress == "ultimate":
            st_i = v_idxs[-1]
        else:
            st_i = v_idxs[-2] if len(v_idxs) >= 2 else v_idxs[0]
        base, flags, _ = eng.split_phone(out[st_i])
        flags["stress"] = True
        out[st_i] = eng.compose_phone(base, flags, "\u02c8")

    if tone and tone in TONE_TO_FEATURE:
        t_feat = TONE_TO_FEATURE[tone]
        if target == "all_vowels":
            t_idxs = v_idxs
        elif target == "last_vowel":
            t_idxs = [v_idxs[-1]]
        elif target == "stressed_vowel":
            st_hit = [i for i in v_idxs if out[i].startswith("\u02c8")]
            t_idxs = [st_hit[0]] if st_hit else [v_idxs[0]]
        else:
            t_idxs = [v_idxs[0]]
        for ti in t_idxs:
            out[ti] = eng.apply_features(out[ti], {t_feat: True})
    return out


def apply_disfix_to_stem(
    stem_ipa: list[str],
    count: int = 1,
    edge: Literal["final", "initial", "final_coda", "final_rhyme"] = "final",
    engine: FeatureEngine | None = None,
) -> list[str]:
    """Apply subtractive morphology (disfixation) by removing segments from *stem_ipa*."""
    if not stem_ipa or count <= 0:
        return list(stem_ipa)
    eng = engine
    if eng is None:
        from strangelang_translate.models.phonology import get_feature_engine

        eng = get_feature_engine()
    out = list(stem_ipa)
    if edge == "initial":
        keep = out[count:]
        return keep if keep else out[-1:]
    if edge == "final_coda":
        removed = 0
        while out and len(out) > 1 and not eng.matches(out[-1], {"syl": True}) and removed < max(1, count):
            out.pop()
            removed += 1
        return out
    if edge == "final_rhyme":
        v_idxs = [i for i, p in enumerate(out) if eng.matches(p, {"syl": True})]
        if v_idxs and v_idxs[-1] > 0:
            return out[: v_idxs[-1]]
        return out[:-count] if len(out) > count else out[:1]
    keep = out[:-count]
    return keep if keep else out[:1]


def apply_morph_metathesis_to_stem(
    stem_ipa: list[str],
    edge: Literal["final_cv", "initial_cv", "last_two"] = "final_cv",
    engine: FeatureEngine | None = None,
) -> list[str]:
    """Apply morphological stem metathesis (e.g. Clallam/Rotuman)."""
    if len(stem_ipa) < 2:
        return list(stem_ipa)
    eng = engine
    if eng is None:
        from strangelang_translate.models.phonology import get_feature_engine

        eng = get_feature_engine()
    out = list(stem_ipa)
    if edge == "last_two":
        out[-2], out[-1] = out[-1], out[-2]
        return out
    if edge == "initial_cv":
        if not eng.matches(out[0], {"syl": True}) and eng.matches(out[1], {"syl": True}):
            out[0], out[1] = out[1], out[0]
        return out
    # final_cv (default): swap final C and preceding V (e.g. CV -> VC, as in Rotuman incomplete phase)
    if len(out) >= 2 and eng.matches(out[-2], {"syl": True}) and not eng.matches(out[-1], {"syl": True}):
        out[-2], out[-1] = out[-1], out[-2]
    elif len(out) >= 2 and not eng.matches(out[-2], {"syl": True}) and eng.matches(out[-1], {"syl": True}):
        out[-2], out[-1] = out[-1], out[-2]
    return out


def extract_consonantal_root(
    ipa: list[str],
    engine: FeatureEngine | None = None,
) -> list[str]:
    """Extract ordered non-syllabic consonants from *ipa* for templatic root-and-pattern morphology."""
    eng = engine
    if eng is None:
        from strangelang_translate.models.phonology import get_feature_engine

        eng = get_feature_engine()
    return [eng.strip_prosody(p) for p in ipa if p and not eng.matches(p, {"syl": True})]


def apply_templatic_pattern(
    stem_ipa: list[str],
    pattern: str,
    engine: FeatureEngine | None = None,
) -> list[str]:
    """Interleave consonantal root of *stem_ipa* into a Semitic-style template like ``C1aC2aC3``."""
    import re

    if not stem_ipa or not pattern:
        return list(stem_ipa)
    from strangelang_translate.models.phonology import IPASegmenter

    root_cs = extract_consonantal_root(stem_ipa, engine=engine)
    if not root_cs:
        return list(stem_ipa)
    out: list[str] = []
    pos = 0
    for m in re.finditer(r"C(\d)", pattern):
        if m.start() > pos:
            lit_chunk = pattern[pos : m.start()]
            out.extend(IPASegmenter.segment(lit_chunk))
        c_idx = int(m.group(1)) - 1
        if 0 <= c_idx < len(root_cs):
            out.append(root_cs[c_idx])
        else:
            out.append(root_cs[-1])
        pos = m.end()
    if pos < len(pattern):
        out.extend(IPASegmenter.segment(pattern[pos:]))
    return out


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
        stem_ipa = paradigm.extract_stem(lexeme)
        pref_rules, infix_rules, suf_rules = paradigm._select_affix_rules(
            effective, only_uncovered=False, stem_ipa=stem_ipa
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
    stem_mutations: list[StemMutationRule] = Field(default_factory=list)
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
        for pos_kind in (
            "prefix",
            "suffix",
            "infix",
            "circumfix",
            "reduplication",
            "suprafix",
            "template",
            "disfix",
            "metathesis",
        ):
            unique_slots = sorted({r.slot for r in self.affixes if r.position == pos_kind})
            for new_idx, old_slot in enumerate(unique_slots, start=1):
                mapping[(pos_kind, old_slot)] = new_idx
        for rule in self.affixes:
            rule.slot = mapping.get((rule.position, rule.slot), 1)
        return mapping

    def _select_stem_mutations(
        self,
        target_features: dict[str, str],
        only_uncovered: bool = False,
        stem_ipa: list[str] | None = None,
        *,
        word_gen: Any = None,
    ) -> list[StemMutationRule]:
        if not self.stem_mutations:
            return []
        effective_features = _effective_case_features(target_features, self.affixes)
        selected: list[StemMutationRule] = []
        for sm in self.stem_mutations:
            if not sm.features:
                continue
            if only_uncovered and not any(k in effective_features for k in sm.features):
                continue
            if not sm.matches(effective_features):
                continue
            if stem_ipa and sm.conditioning_env and not affix_conditioning_matches(
                sm.conditioning_env, stem_ipa, word_gen=word_gen
            ):
                continue
            selected.append(sm)
        return selected

    def _apply_affix_bundle_to_stem(
        self,
        stem_ipa: list[str],
        pref_rules: list[AffixRule],
        infix_rules: list[AffixRule],
        suf_rules: list[AffixRule],
        circ_rules: list[AffixRule],
        redup_rules: list[AffixRule],
        suprafix_rules: list[AffixRule] | tuple[AffixRule, ...] = (),
        template_rules: list[AffixRule] | tuple[AffixRule, ...] = (),
        disfix_rules: list[AffixRule] | tuple[AffixRule, ...] = (),
        metathesis_rules: list[AffixRule] | tuple[AffixRule, ...] = (),
        stem_mut_rules: list[StemMutationRule] | tuple[StemMutationRule, ...] = (),
    ) -> tuple[list[str], list[str], list[str], list[str]]:
        stem_out = list(stem_ipa)
        sm_gloss: list[str] = []
        for sm_rule in stem_mut_rules:
            stem_out, did_mut = apply_stem_mutation(stem_out, sm_rule)
            if did_mut:
                sm_gloss.append(sm_rule.format_gloss())
        for trule in template_rules:
            if trule.template_pattern:
                stem_out = apply_templatic_pattern(stem_out, trule.template_pattern)
        for drule in disfix_rules:
            stem_out = apply_disfix_to_stem(stem_out, count=drule.disfix_count, edge=drule.disfix_edge)
        for mrule in metathesis_rules:
            stem_out = apply_morph_metathesis_to_stem(stem_out, edge=mrule.metathesis_edge)
        for irule in infix_rules:
            stem_out, _ = apply_infix_to_stem(stem_out, irule.ipa, irule.infix_anchor)
        red_prefs: list[str] = []
        red_sufs: list[str] = []
        for rrule in redup_rules:
            rp, stem_out, rs = apply_reduplication_to_stem(
                stem_out, rrule.redup_mode, linker_ipa=rrule.redup_linker_ipa
            )
            red_prefs = rp + red_prefs
            red_sufs = red_sufs + rs
        for srule in suprafix_rules:
            stem_out = apply_suprafix_to_stem(
                stem_out,
                tone=srule.suprafix_tone,
                stress=srule.suprafix_stress,
                target=srule.suprafix_target,
            )
        circ_prefs: list[str] = []
        circ_sufs: list[str] = []
        for crule in reversed(circ_rules):
            circ_prefs.extend(crule.ipa)
        for crule in circ_rules:
            circ_sufs.extend(crule.circumfix_suffix_ipa)
        prefixes = [p for r in pref_rules for p in r.ipa] + circ_prefs + red_prefs
        suffixes = red_sufs + circ_sufs + [p for r in suf_rules for p in r.ipa]
        gloss = sm_gloss + [
            r.format_gloss()
            for r in (
                list(template_rules)
                + list(disfix_rules)
                + list(metathesis_rules)
                + pref_rules
                + circ_rules
                + redup_rules
                + infix_rules
                + list(suprafix_rules)
                + suf_rules
            )
        ]
        return prefixes, stem_out, suffixes, gloss

    def _select_disfix_and_metathesis(
        self,
        target_features: dict[str, str],
        only_uncovered: bool = False,
        stem_ipa: list[str] | None = None,
        *,
        word_gen: Any = None,
    ) -> tuple[list[AffixRule], list[AffixRule]]:
        effective_features = _effective_case_features(target_features, self.affixes)
        slot_cands: dict[tuple[str, int], list[AffixRule]] = {}
        for rule in self.affixes:
            if rule.position not in {"disfix", "metathesis"} or not rule.features:
                continue
            if only_uncovered and not any(k in effective_features for k in rule.features):
                continue
            if not rule.matches(effective_features):
                continue
            if stem_ipa and rule.conditioning_env and not affix_conditioning_matches(
                rule.conditioning_env, stem_ipa, word_gen=word_gen
            ):
                continue
            slot_cands.setdefault((rule.position, rule.slot), []).append(rule)
        disf: list[AffixRule] = []
        meta: list[AffixRule] = []
        for (pos_k, _), rules in sorted(slot_cands.items(), key=lambda kv: kv[0]):
            rules.sort(
                key=lambda r: (len(r.features), 1 if r.conditioning_env else 0),
                reverse=True,
            )
            winner = rules[0]
            if pos_k == "disfix":
                disf.append(winner)
            else:
                meta.append(winner)
        disf.sort(key=lambda r: r.slot)
        meta.sort(key=lambda r: r.slot)
        return disf, meta

    def inflect_parts(
        self,
        lexeme: Lexeme,
        target_features: dict[str, str],
        *,
        word_gen: Any = None,
    ) -> tuple[list[str], list[str], list[str], list[str]]:
        """Inflect a lexeme, returning (prefixes, stem_or_base, suffixes, gloss_parts)."""
        merged_features = {**lexeme.inherent_features, **target_features}

        resolved = resolve_irregular_form(lexeme, target_features)
        if resolved is not None:
            base_ipa, gloss, covered = resolved
            if covered == set(merged_features.keys()):
                return [], base_ipa, [], [v.upper() for _, v in sorted(target_features.items())]
            extra_feats = {k: v for k, v in merged_features.items() if k not in covered}
            pref_x, inf_x, suf_x, circ_x, red_x, sup_x, tmp_x = self._select_full_affix_rules(
                extra_feats, only_uncovered=True, stem_ipa=base_ipa, word_gen=word_gen
            )
            dis_x, met_x = self._select_disfix_and_metathesis(
                extra_feats, only_uncovered=True, stem_ipa=base_ipa, word_gen=word_gen
            )
            sm_x = self._select_stem_mutations(
                extra_feats, only_uncovered=True, stem_ipa=base_ipa, word_gen=word_gen
            )
            prefixes, stem_out, suffixes, extra_gloss = self._apply_affix_bundle_to_stem(
                base_ipa, pref_x, inf_x, suf_x, circ_x, red_x, sup_x, tmp_x, dis_x, met_x, sm_x
            )
            return prefixes, stem_out, suffixes, gloss + extra_gloss

        if lexeme.forms:
            mat = resolve_materialised_form(lexeme, target_features, self)
            if mat is not None:
                form_ipa, p_len, mat_gloss, covered_keys = mat
                extra_feats = {k: v for k, v in merged_features.items() if k not in covered_keys}
                pref_x, inf_x, suf_x, circ_x, red_x, sup_x, tmp_x = self._select_full_affix_rules(
                    extra_feats, only_uncovered=True, stem_ipa=form_ipa, word_gen=word_gen
                )
                dis_x, met_x = self._select_disfix_and_metathesis(
                    extra_feats, only_uncovered=True, stem_ipa=form_ipa, word_gen=word_gen
                )
                prefs = form_ipa[:p_len] if 0 < p_len <= len(form_ipa) else []
                body = form_ipa[p_len:] if 0 < p_len <= len(form_ipa) else list(form_ipa)
                sm_x = self._select_stem_mutations(
                    extra_feats, only_uncovered=True, stem_ipa=body, word_gen=word_gen
                )
                prefixes_x, body_out, suffixes_x, extra_gloss = self._apply_affix_bundle_to_stem(
                    body, pref_x, inf_x, suf_x, circ_x, red_x, sup_x, tmp_x, dis_x, met_x, sm_x
                )
                if prefixes_x or inf_x or suffixes_x or circ_x or red_x or sup_x or tmp_x or dis_x or met_x or sm_x:
                    return prefixes_x + prefs, body_out, suffixes_x, mat_gloss + extra_gloss
                return prefs, body, [], mat_gloss

        stem = self.extract_stem(lexeme)
        pref_r, inf_r, suf_r, circ_r, red_r, sup_r, tmp_r = self._select_full_affix_rules(
            merged_features, only_uncovered=False, stem_ipa=stem, word_gen=word_gen
        )
        dis_r, met_r = self._select_disfix_and_metathesis(
            merged_features, only_uncovered=False, stem_ipa=stem, word_gen=word_gen
        )
        sm_r = self._select_stem_mutations(
            merged_features, only_uncovered=False, stem_ipa=stem, word_gen=word_gen
        )
        return self._apply_affix_bundle_to_stem(
            stem, pref_r, inf_r, suf_r, circ_r, red_r, sup_r, tmp_r, dis_r, met_r, sm_r
        )

    def inflect(
        self,
        lexeme: Lexeme,
        target_features: dict[str, str],
        *,
        word_gen: Any = None,
    ) -> tuple[list[str], list[str]]:
        """Inflect a lexeme according to target_features, returning (ipa_phones, gloss_parts)."""
        prefixes, stem, suffixes, gloss = self.inflect_parts(lexeme, target_features, word_gen=word_gen)
        return prefixes + stem + suffixes, gloss

    def _select_full_affix_rules(
        self,
        target_features: dict[str, str],
        only_uncovered: bool = False,
        stem_ipa: list[str] | None = None,
        *,
        word_gen: Any = None,
    ) -> tuple[
        list[AffixRule],
        list[AffixRule],
        list[AffixRule],
        list[AffixRule],
        list[AffixRule],
        list[AffixRule],
        list[AffixRule],
    ]:
        effective_features = _effective_case_features(target_features, self.affixes)

        slot_candidates: dict[tuple[str, int], list[AffixRule]] = {}
        for rule in self.affixes:
            if not rule.features:
                continue
            if only_uncovered and not any(k in effective_features for k in rule.features):
                continue
            if not rule.matches(effective_features):
                continue
            if stem_ipa and rule.conditioning_env and not affix_conditioning_matches(
                rule.conditioning_env, stem_ipa, word_gen=word_gen
            ):
                continue
            slot_candidates.setdefault((rule.position, rule.slot), []).append(rule)

        selected: list[AffixRule] = []
        for (_, _), rules in sorted(slot_candidates.items(), key=lambda item: item[0]):
            rules.sort(
                key=lambda r: (
                    len(r.features),
                    1 if r.conditioning_env else 0,
                    1
                    if (
                        r.ipa
                        or r.circumfix_suffix_ipa
                        or r.redup_mode
                        or r.suprafix_tone
                        or r.suprafix_stress
                        or r.template_pattern
                    )
                    else 0,
                ),
                reverse=True,
            )
            selected.append(rules[0])

        prefixes = sorted((r for r in selected if r.position == "prefix"), key=lambda r: r.slot, reverse=True)
        infixes = sorted((r for r in selected if r.position == "infix"), key=lambda r: r.slot)
        suffixes = sorted((r for r in selected if r.position == "suffix"), key=lambda r: r.slot)
        circumfixes = sorted((r for r in selected if r.position == "circumfix"), key=lambda r: r.slot)
        reduplications = sorted((r for r in selected if r.position == "reduplication"), key=lambda r: r.slot)
        suprafixes = sorted((r for r in selected if r.position == "suprafix"), key=lambda r: r.slot)
        templates = sorted((r for r in selected if r.position == "template"), key=lambda r: r.slot)
        return prefixes, infixes, suffixes, circumfixes, reduplications, suprafixes, templates

    def _select_all_affix_rules(
        self,
        target_features: dict[str, str],
        only_uncovered: bool = False,
        stem_ipa: list[str] | None = None,
    ) -> tuple[list[AffixRule], list[AffixRule], list[AffixRule], list[AffixRule], list[AffixRule]]:
        prefixes, infixes, suffixes, circumfixes, reduplications, _, _ = self._select_full_affix_rules(
            target_features, only_uncovered=only_uncovered, stem_ipa=stem_ipa
        )
        return prefixes, infixes, suffixes, circumfixes, reduplications

    def _select_affix_rules(
        self,
        target_features: dict[str, str],
        only_uncovered: bool = False,
        stem_ipa: list[str] | None = None,
    ) -> tuple[list[AffixRule], list[AffixRule], list[AffixRule]]:
        prefixes, infixes, suffixes, _, _ = self._select_all_affix_rules(
            target_features, only_uncovered=only_uncovered, stem_ipa=stem_ipa
        )
        return prefixes, infixes, suffixes

    def _select_affixes(
        self,
        target_features: dict[str, str],
        only_uncovered: bool = False,
        stem_ipa: list[str] | None = None,
    ) -> tuple[list[str], list[str], list[str]]:
        pref_rules, infix_rules, suf_rules = self._select_affix_rules(
            target_features, only_uncovered=only_uncovered, stem_ipa=stem_ipa
        )
        prefixes = [p for r in pref_rules for p in r.ipa]
        suffixes = [p for r in suf_rules for p in r.ipa]
        gloss = [r.format_gloss() for r in (pref_rules + infix_rules + suf_rules)]
        return prefixes, suffixes, gloss

    def estimated_cell_count(self) -> int:
        """Compute reachable distinct feature-bundle count without allocating the full grid."""
        if not self.affixes and not self.stem_mutations:
            return 1
        slots: dict[tuple[str, int], set[str]] = {}
        oblig = set(self.obligatory_dimensions)
        slot_has_oblig: dict[tuple[str, int], bool] = {}
        for rule in self.affixes:
            sk = (rule.position, rule.slot)
            slots.setdefault(sk, set()).add(serialise_feature_key(rule.features))
            if any(d in oblig for d in rule.features):
                slot_has_oblig[sk] = True
        for sm in self.stem_mutations:
            if sm.features:
                slots.setdefault(("stem_mutation", 0), set()).add(serialise_feature_key(sm.features))
        total = 1
        for sk, feat_keys in slots.items():
            # Optional slots contribute (k + 1) including zero/omitted option; obligatory contribute k.
            k = len(feat_keys)
            factor = k if (slot_has_oblig.get(sk) and k > 0) else (k + 1)
            total *= max(1, factor)
            if total > 1_000_000:
                return total
        return total

    def required_dimensions(self) -> dict[str, set[str]]:
        """Return feature dimensions and observed values required by this paradigm."""
        dims: dict[str, set[str]] = {}
        for rule in self.affixes:
            for k, v in rule.features.items():
                dims.setdefault(k, set()).add(v)
        for dim in self.obligatory_dimensions:
            dims.setdefault(dim, set())
        return {k: v for k, v in dims.items() if len(v) > 1 or k in self.obligatory_dimensions}

    def enumerate_cell_bundles(
        self, lexeme: Lexeme, max_cells: int | None = None
    ) -> list[dict[str, str]]:
        """Return deduplicated reachable feature bundles across paradigm slots (no hidden 48-cell cap)."""
        slots: dict[tuple[str, int], list[AffixRule]] = {}
        for rule in self.affixes:
            slots.setdefault((rule.position, rule.slot), []).append(rule)

        bundles: list[dict[str, str]] = [dict(lexeme.inherent_features)]
        for (_, _), rules in sorted(slots.items(), key=lambda x: x[0]):
            # Deduplicate identical feature bundles within the slot (e.g. conditioned allomorphs)
            unique_feat_rules: list[AffixRule] = []
            seen_fk: set[str] = set()
            for r in rules:
                fk = serialise_feature_key(r.features)
                if fk not in seen_fk:
                    seen_fk.add(fk)
                    unique_feat_rules.append(r)

            new_bundles: list[dict[str, str]] = []
            iter_bundles = bundles[:max_cells] if max_cells is not None else bundles
            for b in iter_bundles:
                new_bundles.append(b)
                for r in unique_feat_rules:
                    conflict = any(k in b and b[k] != v for k, v in r.features.items())
                    if not conflict:
                        new_bundles.append({**b, **r.features})
            if new_bundles:
                dedup: dict[str, dict[str, str]] = {}
                for nb in new_bundles:
                    dedup[serialise_feature_key(nb)] = nb
                bundles = list(dedup.values())

        if self.stem_mutations:
            sm_seen = {serialise_feature_key(b) for b in bundles}
            extra_sm: list[dict[str, str]] = []
            for sm in self.stem_mutations:
                if not sm.features:
                    continue
                for b in bundles[: (max_cells if max_cells is not None else len(bundles))]:
                    if any(k in b and b[k] != v for k, v in sm.features.items()):
                        continue
                    nb = {**b, **sm.features}
                    nk = serialise_feature_key(nb)
                    if nk not in sm_seen:
                        sm_seen.add(nk)
                        extra_sm.append(nb)
            bundles.extend(extra_sm)

        if self.obligatory_dimensions:
            complete = [
                b for b in bundles if all(dim in b for dim in self.obligatory_dimensions)
            ]
            if complete:
                bundles = complete
        if max_cells is not None and len(bundles) > max_cells:
            bundles = bundles[:max_cells]
        return bundles or [dict(lexeme.inherent_features)]

    def enumerate_forms(
        self,
        lexeme: Lexeme,
        *,
        word_gen: Any = None,
    ) -> list[tuple[dict[str, str], list[str]]]:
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
            ipa, _ = self.inflect(lexeme, b, word_gen=word_gen)
            seen_keys.add(s_key)
            results.append((b, ipa))
        if not results:
            results.append((dict(lexeme.inherent_features), list(lexeme.ipa)))
        return results


class CliticRule(BaseModel):
    """Declarative clitic placement rule attached at word, NP, 2P Wackernagel, or clause level."""

    clitic_id: str
    ipa: list[str] = Field(default_factory=list)
    placement: Literal[
        "proclitic",
        "enclitic",
        "wackernagel_2p",
        "phrase_edge_initial",
        "phrase_edge_final",
        "mesoclitic",
        "endoclitic",
    ] = "enclitic"
    host_pos: Literal["ANY", "CLAUSE", "NP", "VERB", "NOUN", "ADJ", "PRON"] = "ANY"
    features: dict[str, str] = Field(default_factory=dict)
    orthography_join: Literal["attach", "apostrophe", "hyphen", "space"] = "attach"
    gloss_label: str | None = None

    @field_validator("ipa", mode="before")
    @classmethod
    def _normalise_clitic_ipa(cls, value: Any) -> Any:
        if isinstance(value, list):
            return [
                parse_segment(p).canonical_str(include_prosody=True)
                if isinstance(p, str) and p
                else p
                for p in value
            ]
        return value


NPModifierOrder = Literal[
    "auto",
    # 14 attested Dryer (2018) / Cinque (2005) permutations
    "Dem_Num_Adj_N",
    "N_Adj_Num_Dem",
    "Dem_Num_N_Adj",
    "Dem_N_Adj_Num",
    "N_Dem_Num_Adj",
    "N_Adj_Dem_Num",
    "Num_N_Adj_Dem",
    "Dem_N_Num_Adj",
    "Dem_Adj_N_Num",
    "N_Num_Adj_Dem",
    "Adj_N_Num_Dem",
    "N_Dem_Adj_Num",
    "Num_Adj_N_Dem",
    "Adj_N_Dem_Num",
    # 2 unattested-but-logical postnominal/split permutations (B2)
    "Num_N_Dem_Adj",
    "N_Num_Dem_Adj",
    # 8 prenominal Greenberg U20 inversions (B1)
    "Adj_Num_Dem_N",
    "Adj_Dem_Num_N",
    "Num_Dem_Adj_N",
    "Num_Adj_Dem_N",
    "Dem_Adj_Num_N",
    "Adj_Dem_N_Num",
    "Adj_Num_N_Dem",
    "Num_Dem_N_Adj",
]


def derive_binary_np_orders(
    order: str,
) -> tuple[
    Literal["det_noun", "noun_det"],
    Literal["num_noun", "noun_num"],
    Literal["adj_noun", "noun_adj"],
] | None:
    """Derive ``(det_noun_order, num_noun_order, adj_noun_order)`` from a 4-slot NP order string."""
    if not order or order == "auto":
        return None
    parts = order.split("_")
    if len(parts) != 4 or set(parts) != {"Dem", "Num", "Adj", "N"}:
        return None
    n_idx = parts.index("N")
    det_o: Literal["det_noun", "noun_det"] = "det_noun" if parts.index("Dem") < n_idx else "noun_det"
    num_o: Literal["num_noun", "noun_num"] = "num_noun" if parts.index("Num") < n_idx else "noun_num"
    adj_o: Literal["adj_noun", "noun_adj"] = "adj_noun" if parts.index("Adj") < n_idx else "noun_adj"
    return det_o, num_o, adj_o


class SyntaxProfile(BaseModel):
    """Clause and phrase-level morphosyntactic configuration."""

    alignment: Literal[
        "nom_acc",
        "erg_abs",
        "split_ergative",
        "active_stative",
        "tripartite",
        "symmetrical_voice",
        "direct_inverse",
        "marked_nominative",
        "double_oblique",
    ] = "nom_acc"
    split_ergative_axis: Literal["tam", "animacy", "clause_type"] = "tam"
    active_stative_mode: Literal["split_s", "fluid_s"] = "split_s"
    ditransitive_alignment: Literal["indirective", "secundative", "neutral"] = "indirective"
    clause_order: Literal[
        "SVO",
        "SOV",
        "VSO",
        "VOS",
        "OVS",
        "OSV",
        "V2",
        "topic_focus_verb",
        "s_aux_o_v_x",
        "free",
    ] = "SVO"
    pro_drop: bool = False
    adposition_order: Literal[
        "preposition", "postposition", "circumposition", "relational_noun"
    ] = "preposition"
    adposition_inflection: bool = False
    adj_noun_order: Literal["adj_noun", "noun_adj"] = "adj_noun"
    genitive_order: Literal["possessor_possessed", "possessed_possessor"] = "possessed_possessor"
    det_noun_order: Literal["det_noun", "noun_det"] = "det_noun"
    num_noun_order: Literal["num_noun", "noun_num"] = "num_noun"
    np_modifier_order: NPModifierOrder = "auto"
    aux_verb_order: Literal["aux_verb", "verb_aux"] = "aux_verb"
    comparison_strategy: Literal["particle", "locative", "ablative", "exceed", "conjoined"] = "particle"
    rel_clause_order: Literal["rel_n", "n_rel", "correlative", "ihrc"] = "n_rel"
    resumptive_cutoff: Literal["none", "oblique", "direct_object", "all"] = "none"
    polar_q_strategy: Literal[
        "particle_final", "particle_initial", "inversion", "intonation", "verb_morphology"
    ] = "intonation"

    @model_validator(mode="after")
    def _sync_binary_np_orders(self) -> "SyntaxProfile":
        derived = derive_binary_np_orders(self.np_modifier_order)
        if derived is not None:
            self.det_noun_order, self.num_noun_order, self.adj_noun_order = derived
        return self
    wh_strategy: Literal["fronting", "in_situ"] = "fronting"
    prohibitive_strategy: Literal["same_as_neg", "dedicated_particle", "dedicated_affix"] = "same_as_neg"
    negation_strategy: Literal[
        "pre_verbal_particle",
        "post_verbal_particle",
        "bound_affix",
        "bipartite",
        "negative_auxiliary",
    ] = "pre_verbal_particle"
    negation_concord: Literal["none", "strict", "non_strict"] = "none"
    copula_strategy: Literal[
        "overt", "zero_present", "zero_all", "split_stage_individual"
    ] = "overt"
    dom_threshold: Literal[
        "none", "pronoun", "proper", "human", "animate", "definite", "all"
    ] = "none"
    dsm_threshold: Literal[
        "none", "inanimate", "non_human", "non_pronoun"
    ] = "none"
    demonstrative_system: Literal[
        "two_way", "three_way", "three_way_visibility"
    ] = "two_way"
    numeral_base: Literal[
        "decimal",
        "vigesimal",
        "quinary",
        "quinary_vigesimal",
        "duodecimal",
        "senary",
        "restricted_1_2_many",
        "body_part_tally",
    ] = "decimal"
    noun_incorporation: Literal[
        "none", "optional_indefinite", "obligatory_generic"
    ] = "none"
    suffixaufnahme: bool = False
    clitics: list[CliticRule] = Field(default_factory=list)
    possessive_cooccurs_with_article: bool = False
    possession_locus: Literal["dependent", "head", "double", "zero"] = "dependent"
    alienability_distinction: bool = False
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
    evidentiality_system: Literal["none", "two_way", "three_way", "four_way", "five_way"] = "none"
    mirativity: bool = False
    classifier_system: Literal["none", "numeral", "possessive", "verbal", "numeral_and_possessive"] = "none"
    countability_system: Literal["count_mass", "transnumeral"] = "count_mass"
    clause_chaining: Literal["none", "switch_reference", "converb", "svc"] = "none"
    specificity_marking: bool = False
    double_definiteness: bool = False
    construct_state: bool = False
    honorific_system: Literal["none", "tv_binary", "keigo", "javanese"] = "none"
    topic_focus_marking: Literal["none", "topic_only", "focus_only", "topic_and_focus", "cleft"] = "none"
    discourse_particles: bool = False
    weather_strategy: Literal["expletive", "avalent", "argument", "argument_predicate", "ambient"] = "expletive"
    predicative_possession: Literal["have", "locative", "with", "topic", "genitive_topic"] = "have"
    existential_strategy: Literal["copula", "dedicated_verb", "freeze_split"] = "copula"
    suppletive_neg_existential: bool = False
    motion_typology: Literal["satellite_framed", "verb_framed", "equipollently_framed"] = "satellite_framed"
    # Phase 4 Tier 3 rare & experimental typological features (N3-3)
    associated_motion: Literal["none", "andative_venitive", "five_way"] = "none"
    obviation: bool = False
    logophoric_pronouns: bool = False
    minimal_augmented_pronouns: bool = False
    spatial_deixis_system: Literal["none", "elevation", "riverine", "visibility_elevation"] = "none"
    spatial_for: Literal["relative", "intrinsic", "absolute"] = "relative"
    posture_blc: Literal["none", "type_2_three_posture", "type_3_positional"] = "none"
    long_distance_reflexive: bool = False
    radical_topic_drop: bool = False
    speaker_genderlect: Literal["none", "lexical_and_particle"] = "none"
    kin_avoidance_register: bool = False
    obligatory_categories: list[str] = Field(default_factory=list)
    analytic_markers: dict[str, str] = Field(default_factory=dict)
