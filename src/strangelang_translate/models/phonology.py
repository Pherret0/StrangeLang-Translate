"""Phonology models, IPA segmentation, and SPE/Hayes distinctive-feature engine."""

from __future__ import annotations

import json
import unicodedata
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, Field, PrivateAttr, field_validator

from strangelang_translate.models.extipa_voqs import validate_inventory_symbol_not_voqs
from strangelang_translate.models.segment import (
    CANONICAL_TONES,
    CHAO_CHARS as _CHAO_CHARS,
    CHAO_TO_TONE,
    DIACRITIC_TO_TONE,
    DOUBLE_BAR_CHAR as _DOUBLE_BAR_CHAR,
    DOWNSTEP_CHAR as _DOWNSTEP_CHAR,
    EXTENDED_DIACRITIC_TO_TONE,
    EXTENDED_TONE_TO_DIACRITIC,
    FEATURE_TO_TONE,
    GLOBAL_FALL_CHAR as _GLOBAL_FALL_CHAR,
    GLOBAL_RISE_CHAR as _GLOBAL_RISE_CHAR,
    PRE_GESTURE_CHARS as _PRE_GESTURE_CHARS,
    RELEASE_MOD_CHARS as _RELEASE_MOD_CHARS,
    SEGMENTAL_MODIFIER_NAMES as _SEGMENTAL_MODIFIER_NAMES,
    SPACING_MOD_TO_NAME as _SPACING_MOD_TO_NAME,
    STRESS_MARKS as _STRESS_MARKS,
    SUPERSCRIPT_ACCENT_CHARS as _SUPERSCRIPT_CHARS,
    SUPERSCRIPT_ACCENT_DIGITS as _SUPERSCRIPT_ACCENT_DIGITS,
    TIE_BARS as _TIE_BARS_SET,
    TONE_DIACRITIC_CHARS as _TONE_DIACRITIC_CHARS,
    TONE_FEATURE_KEYS as _TONE_FEATURE_KEYS,
    TONE_TO_CHAO,
    TONE_TO_DIACRITIC,
    TONE_TO_FEATURE,
    UPSTEP_CHAR as _UPSTEP_CHAR,
    Segment,
    flags_to_segment,
    normalise_ipa_symbol,
    parse_segment,
    segment_to_flags,
)

if TYPE_CHECKING:
    from strangelang_translate.orthography.adaptive import ResolvedOrthography

_DATA_DIR = Path(__file__).resolve().parent.parent / "data"
_TIE_BARS = ("\u0361", "\u035c")
_MODIFIER_CHARS = {
    "\u02d0": "long",       # ː
    "\u0303": "nasalised",  # combining tilde
    "\u02b0": "sg",         # ʰ
    "\u02b2": "palatalised",  # ʲ
    "\u02b7": "labialised",   # ʷ
    "\u02bc": "ejective",     # ʼ
    "\u0325": "devoiced",     # combining ring below
}
_TOP_PROSODY_CONFLICTS = frozenset({
    "\u0301", "\u0300", "\u0302", "\u0304", "\u030c", "\u030b", "\u030f", "\u1dc8", "\u1dc9",
})
_ACCENT_DIACRITIC_ORDER: tuple[str, ...] = ("\u0301", "\u0300", "\u0302", "\u030c")
_LATIN_VOWEL_BASES = frozenset("aeiouyæøœAEIOUYÆØŒ")

_FEATURE_ALIASES: dict[str, str] = {
    "syl": "syl",
    "syllabic": "syl",
    "vowel": "syl",
    "son": "son",
    "sonorant": "son",
    "cons": "cons",
    "consonantal": "cons",
    "consonant": "cons",
    "cont": "cont",
    "continuant": "cont",
    "delrel": "delrel",
    "stop": "stop",
    "plosive": "stop",
    "fricative": "fricative",
    "fric": "fricative",
    "affricate": "affricate",
    "nas": "nas",
    "nasal": "nas",
    "lat": "lat",
    "lateral": "lat",
    "rhotic": "rhotic",
    "liquid": "liquid",
    "voi": "voi",
    "voice": "voi",
    "voiced": "voi",
    "sg": "sg",
    "aspirated": "sg",
    "lab": "lab",
    "labial": "lab",
    "bilabial": "bilabial",
    "labiodental": "labiodental",
    "cor": "cor",
    "coronal": "cor",
    "ant": "ant",
    "anterior": "ant",
    "dental": "dental",
    "alveolar": "alveolar",
    "strid": "strid",
    "strident": "strid",
    "sibilant": "strid",
    "palatal": "palatal",
    "postalveolar": "postalveolar",
    "velar": "velar",
    "glottal": "glottal",
    "dorsal": "dorsal",
    "epiglottal": "epiglottal",
    "linguolabial": "linguolabial",
    "hi": "hi",
    "high": "hi",
    "near_high": "near_high",
    "near_close": "near_high",
    "mid": "mid",
    "near_low": "near_low",
    "near_open": "near_low",
    "lo": "lo",
    "low": "lo",
    "front": "front",
    "central": "central",
    "back": "back",
    "round": "round",
    "rounded": "round",
    "tense": "tense",
    "atr": "atr",
    "rtr": "rtr",
    "diphthong": "diphthong",
    "long": "long",
    "overlong": "overlong",
    "extra_long": "overlong",
    "half_long": "half_long",
    "extra_short": "extra_short",
    "nasalised": "nasalised",
    "nasalized": "nasalised",
    "palatalised": "palatalised",
    "palatalized": "palatalised",
    "labialised": "labialised",
    "labialized": "labialised",
    "velarised": "velarised",
    "velarized": "velarised",
    "pharyngealised": "pharyngealised",
    "pharyngealized": "pharyngealised",
    "rhoticised": "rhoticised",
    "rhoticized": "rhoticised",
    "advanced": "advanced",
    "retracted": "retracted",
    "centralised": "centralised",
    "centralized": "centralised",
    "mid_centralised": "mid_centralised",
    "mid_centralized": "mid_centralised",
    "more_rounded": "more_rounded",
    "less_rounded": "less_rounded",
    "raised": "raised",
    "lowered": "lowered",
    "unreleased": "unreleased",
    "dentolabial": "dentolabial",
    "alveolar_ext": "alveolar_ext",
    "fortis": "fortis",
    "lenis": "lenis",
    "denasal": "denasal",
    "nasal_escape": "nasal_escape",
    "velopharyngeal_friction": "velopharyngeal_friction",
    "labial_spreading": "labial_spreading",
    "whistled": "whistled",
    "derhoticised": "derhoticised",
    "lateral_offset_left": "lateral_offset_left",
    "lateral_offset_right": "lateral_offset_right",
    "pre_voiced": "pre_voiced",
    "unaspirated": "unaspirated",
    "ingressive": "ingressive",
    "egressive": "egressive",
    "partial_voicing_init": "partial_voicing_init",
    "partial_voicing_final": "partial_voicing_final",
    "partial_devoicing_init": "partial_devoicing_init",
    "partial_devoicing_final": "partial_devoicing_final",
    "apical": "apical",
    "laminal": "laminal",
    "ejective": "ejective",
    "devoiced": "devoiced",
    "breathy": "breathy",
    "creaky": "creaky",
    "non_syllabic": "non_syllabic",
    "implosive": "implosive",
    "click": "click",
    "retroflex": "retroflex",
    "uvular": "uvular",
    "pharyngeal": "pharyngeal",
    "trill": "trill",
    "tap": "tap",
    "stress": "stress",
    "stressed": "stress",
    "secondary_stress": "secondary_stress",
    "sec_stress": "secondary_stress",
    "tone": "tone",
    "tonal": "tone",
    "high_tone": "high_tone",
    "h_tone": "high_tone",
    "tone_h": "high_tone",
    "htone": "high_tone",
    "high_mid_tone": "high_mid_tone",
    "hm_tone": "high_mid_tone",
    "tone_hm": "high_mid_tone",
    "mid_high_tone": "high_mid_tone",
    "mid_tone": "mid_tone",
    "m_tone": "mid_tone",
    "tone_m": "mid_tone",
    "mtone": "mid_tone",
    "low_mid_tone": "low_mid_tone",
    "lm_tone": "low_mid_tone",
    "tone_lm": "low_mid_tone",
    "mid_low_tone": "low_mid_tone",
    "low_tone": "low_tone",
    "l_tone": "low_tone",
    "tone_l": "low_tone",
    "ltone": "low_tone",
    "rising_tone": "rising_tone",
    "rising": "rising_tone",
    "lh_tone": "rising_tone",
    "tone_lh": "rising_tone",
    "falling_tone": "falling_tone",
    "falling": "falling_tone",
    "hl_tone": "falling_tone",
    "tone_hl": "falling_tone",
    "dipping_tone": "dipping_tone",
    "dipping": "dipping_tone",
    "hlh_tone": "dipping_tone",
    "tone_hlh": "dipping_tone",
    "peaking_tone": "peaking_tone",
    "peaking": "peaking_tone",
    "lhl_tone": "peaking_tone",
    "tone_lhl": "peaking_tone",
    "downstep": "downstep",
    "pitch_drop": "downstep",
    "upstep": "upstep",
    "onset": "onset",
    "coda": "coda",
    "nucleus": "nucleus",
    "nuc": "nucleus",
    "open": "open",
    "open_syllable": "open",
    "closed": "closed",
    "closed_syllable": "closed",
}

_DEFAULT_IPA_TO_ORTHO: dict[str, str] = {
    "t͡ʃ": "ch",
    "d͡ʒ": "j",
    "t͡s": "ts",
    "d͡z": "dz",
    "t͡ɕ": "ch",
    "d͡ʑ": "j",
    "p͡f": "pf",
    "ʃ": "sh",
    "ʒ": "zh",
    "θ": "th",
    "ð": "dh",
    "ŋ": "ng",
    "ɲ": "ny",
    "ʎ": "ly",
    "ç": "ch",
    "x": "kh",
    "ɣ": "gh",
    "ɸ": "ph",
    "β": "bh",
    "j": "y",
    "ɾ": "r",
    "ɹ": "r",
    "ɡ": "g",
    "ʔ": "'",
    "æ": "ae",
    "ø": "oe",
    "œ": "oe",
    "y": "ü",
    "ɛ": "e",
    "ɔ": "o",
    "ɪ": "i",
    "ʊ": "u",
    "ʌ": "u",
    "ɑ": "a",
    "ə": "e",
    "ɜ": "e",
    "ɒ": "o",
    "ɐ": "u",
    "ɯ": "u",
    "ɨ": "i",
    "ʡ": "q",
    "ʜ": "h",
    "ʢ": "c",
    "ɺ": "l",
    "ɫ": "l",
    "ᶑ": "d",
    "‼": "q",
    "k͡p": "kp",
    "ɡ͡b": "gb",
    "ŋ͡m": "nm",
    "ɧ": "sj",
    # ExtIPA & Para-IPA romanisation fallbacks (N3-1, N3-2)
    "č": "ch",
    "š": "sh",
    "ž": "zh",
    "ł": "lh",
    "ƛ": "tl",
    "ȶ": "ty",
    "ȡ": "dy",
    "ȵ": "ny",
    "ȴ": "ly",
    "ɿ": "i",
    "ʅ": "i",
    "ʮ": "u",
    "ʯ": "u",
    "ɷ": "u",
    "ɩ": "i",
    "ƞ": "n",
    "ƥ": "p",
    "ƭ": "t",
    "ƈ": "c",
    "ƙ": "k",
    "ʠ": "q",
    "ɼ": "r",
    "ꞎ": "lh",
    "𝼆": "lh",
    "𝼄": "lh",
    "𝼅": "l",
    "𝼈": "l",
    "ʪ": "ls",
    "ʫ": "lz",
    "ʩ": "fn",
    "𝼀": "fn",
    "𝼃": "k",
    "𝼁": "g",
    "𝼇": "ng",
    "ꞯ": "q",
    "𝼂": "g",
    "ʬ": "p",
    "ʭ": "t",
    "¡": "q",
    "𝼋": "q",
    "𝼌": "q",
    "𝼍": "c",
    "𝼎": "c",
    "𝼏": "x",
}

_DEFAULT_ORTHO_TO_IPA: list[tuple[str, str]] = [
    ("ch", "t͡ʃ"),
    ("sh", "ʃ"),
    ("zh", "ʒ"),
    ("th", "θ"),
    ("dh", "ð"),
    ("ng", "ŋ"),
    ("ny", "ɲ"),
    ("ly", "ʎ"),
    ("kh", "x"),
    ("gh", "ɣ"),
    ("ph", "f"),
    ("ts", "t͡s"),
    ("dz", "d͡z"),
    ("ae", "æ"),
    ("oe", "ø"),
    ("y", "j"),
    ("c", "k"),
    ("qu", "kw"),
    ("q", "k"),
    ("ü", "y"),
]


OrthographyMode = Literal["romanisation", "latin_script"]
OrthographyStyle = Literal["readable", "diacritic_compact", "ascii_only"]
StressRule = Literal[
    "initial",
    "penultimate",
    "ultimate",
    "antepenultimate",
    "weight_sensitive",
    "lexical",
    "none",
]
ProsodySystem = Literal["stress", "pitch_accent", "pitch_drop", "tone"]
IPAToneStyle = Literal["chao", "diacritics"]
IPAAccentStyle = Literal["superscript", "accent_mark"]
ProsodyOrthographyMarking = Literal["auto", "diacritics", "unmarked", "numbers", "custom"]
NormalisationDownstep = Literal[
    "inherit", "initial", "penultimate", "ultimate", "antepenultimate", "seam", "none"
]
NormalisationStress = Literal[
    "inherit", "initial", "penultimate", "ultimate", "antepenultimate", "none"
]
CapitalisationPolicy = Literal[
    "sentence_and_proper",
    "all_nouns",
    "proper_only",
    "sentence_only",
    "none",
]
PronounCapitalisation = Literal["none", "formal", "first_person", "both"]


class ToneSandhiRule(BaseModel):
    """Declarative word- or phrase-domain tone sandhi rule."""

    target_tone: str
    replacement_tone: str
    left_tone: str | None = None
    right_tone: str | None = None
    domain: Literal["word", "phrase"] = "word"


class RegisterComplex(BaseModel):
    """Voice-quality + pitch + vowel-height register bundle (e.g. Khmer / Mon / Chong)."""

    name: str
    phonation: Literal["modal", "breathy", "creaky", "stiff", "slack"] = "modal"
    pitch: str | None = None
    vowel_shift: Literal["none", "raised", "lowered", "atr", "rtr"] = "none"


TONE_LEVEL_ALIASES: dict[str, str] = {
    "5": "H",
    "4": "HM",
    "3": "M",
    "2": "LM",
    "1": "L",
}

CLICK_PLACES: tuple[tuple[str, str], ...] = (
    ("ʘ", "Bilabial"),
    ("ǀ", "Dental"),
    ("ǃ", "Alveolar"),
    ("ǂ", "Palatoalveolar"),
    ("ǁ", "Lateral"),
)

CLICK_ACCOMPANIMENTS: tuple[tuple[str, str, str, str], ...] = (
    ("plain", "Plain Voiceless", "", ""),
    ("voiced", "Voiced", "ɡ͡", ""),
    ("nasal", "Nasalised", "ŋ͡", ""),
    ("aspirated", "Aspirated", "", "ʰ"),
    ("glottalised", "Glottalised", "", "ˀ"),
    ("ejective", "Ejective", "", "ʼ"),
    ("breathy", "Breathy Voiced", "ɡ͡", "ʱ"),
    ("uvular_vl", "Uvular Voiceless", "q͡", ""),
    ("uvular_vd", "Uvular Voiced", "ɢ͡", ""),
    ("affricated", "Affricated /k͜x/", "", "\u0361x"),
)


def compose_click_segment(place: str, accompaniment: str = "plain") -> str:
    """Compose a canonical click + accompaniment segment string (E3-1 !Xóõ matrix)."""
    pre, post = "", ""
    for acc_id, _, p_pre, p_post in CLICK_ACCOMPANIMENTS:
        if acc_id == accompaniment:
            pre, post = p_pre, p_post
            break
    raw = f"{pre}{place}{post}"
    if pre:
        return raw
    return parse_segment(raw).canonical_str(include_prosody=True)


class ProsodyConfig(BaseModel):
    """Language-level prosody configuration covering stress, pitch accent, downstep, and tone."""

    system: ProsodySystem = "stress"
    tones: list[str] = Field(default_factory=list)
    tbu: Literal["syllable", "mora"] = "syllable"
    tone_sandhi_rules: list[ToneSandhiRule] = Field(default_factory=list)
    register_complexes: list[RegisterComplex] = Field(default_factory=list)
    accent_classes: list[str] = Field(default_factory=lambda: ["1", "2"])
    default_accent: str = "1"
    affix_accent_interaction: bool = True
    ipa_tone_style: IPAToneStyle = "chao"
    ipa_accent_style: IPAAccentStyle = "superscript"
    orthography_marking: ProsodyOrthographyMarking = "auto"
    orthography_markers: dict[str, str] = Field(default_factory=dict)
    # Tier 3 sentence-level intonation / ToBI reference-grammar metadata (N3-3)
    intonation_profile: Literal["none", "declar_fall_q_rise", "plateau_q", "tobi_custom"] = "none"
    tobi_declarative: str = ""
    tobi_polar_question: str = ""
    tobi_wh_question: str = ""
    ipa_phrase_boundaries: bool = False

    @field_validator("tones", mode="before")
    @classmethod
    def _normalise_tone_list(cls, value: Any) -> Any:
        if isinstance(value, list):
            return [
                TONE_LEVEL_ALIASES.get(str(t).strip(), str(t).strip())
                for t in value
                if str(t).strip()
            ]
        return value

    def uses_extended_tone_levels(self) -> bool:
        """Return True when the active tone inventory uses 4/5-level tones (HM/LM or 4+ levels)."""
        level_tones = {"H", "HM", "M", "LM", "L"} & set(self.tones)
        return bool({"HM", "LM"} & level_tones) or len(level_tones) >= 4

    def effective_orthography_marking(self) -> Literal["unmarked", "diacritics", "numbers", "custom"]:
        """Resolve ``'auto'`` to the default marking policy for the active prosodic system."""
        if self.orthography_marking == "auto":
            return "unmarked" if self.system == "stress" else "diacritics"
        return self.orthography_marking

    def cache_key(self) -> tuple[Any, ...]:
        return (
            self.system,
            tuple(self.tones),
            self.tbu,
            tuple(
                (r.target_tone, r.replacement_tone, r.left_tone, r.right_tone, r.domain)
                for r in self.tone_sandhi_rules
            ),
            tuple(
                (r.name, r.phonation, r.pitch, r.vowel_shift)
                for r in self.register_complexes
            ),
            tuple(self.accent_classes),
            self.default_accent,
            self.affix_accent_interaction,
            self.ipa_tone_style,
            self.ipa_accent_style,
            self.orthography_marking,
            tuple(sorted(self.orthography_markers.items())),
            self.intonation_profile,
            self.tobi_declarative,
            self.tobi_polar_question,
            self.tobi_wh_question,
            self.ipa_phrase_boundaries,
        )


class WordNormalisationConfig(BaseModel):
    """Standing language-level phonological and prosodic rules applied to loans or compounds."""

    sound_rules: list[str] = Field(default_factory=list)
    prosody_accent: str | None = None
    downstep_position: NormalisationDownstep | None = None
    default_tone: str | None = None
    stress_override: NormalisationStress | None = None
    strip_donor_prosody: bool = True
    apply_to_runtime_oov: bool = True

    def is_active(self) -> bool:
        return bool(
            self.sound_rules
            or self.prosody_accent
            or (self.downstep_position is not None and self.downstep_position != "inherit")
            or self.default_tone
            or (self.stress_override is not None and self.stress_override != "inherit")
        )


class OrthographyRule(BaseModel):
    """Maps an IPA sequence (optionally conditioned) to an orthographic grapheme."""

    ipa_pattern: list[str]
    grapheme: str
    left_env: list[str] | None = None
    right_env: list[str] | None = None


class PhonotacticsProfile(BaseModel):
    """Language-level syllable and cluster constraints used for collision detection."""

    max_onset: int | None = None
    max_coda: int | None = None
    allowed_onsets: list[str] = Field(default_factory=list)
    disallowed_onsets: list[str] = Field(default_factory=list)
    allowed_codas: list[str] = Field(default_factory=list)
    disallowed_codas: list[str] = Field(default_factory=list)
    allowed_onset_clusters: list[list[str]] = Field(default_factory=list)
    allowed_coda_clusters: list[list[str]] = Field(default_factory=list)
    forbidden_onset_clusters: list[list[str]] = Field(default_factory=list)
    forbidden_coda_clusters: list[list[str]] = Field(default_factory=list)
    forbidden_clusters: list[list[str]] = Field(default_factory=list)
    allow_vowel_hiatus: bool | None = None
    allow_s_clusters: bool = False
    allow_harmonic_clusters: bool = False
    allow_obstruent_nuclei: bool = False
    onset_weight: Literal["none", "voiceless_heavy", "voiced_heavy", "cluster_heavy"] = "none"

    @field_validator("allowed_onsets", "disallowed_onsets", "allowed_codas", "disallowed_codas", mode="before")
    @classmethod
    def _normalise_pt_single_list(cls, value: Any) -> Any:
        if isinstance(value, list):
            return [normalise_ipa_symbol(p) if isinstance(p, str) else p for p in value]
        return value

    @field_validator(
        "allowed_onset_clusters",
        "allowed_coda_clusters",
        "forbidden_onset_clusters",
        "forbidden_coda_clusters",
        "forbidden_clusters",
        mode="before",
    )
    @classmethod
    def _normalise_pt_pair_list(cls, value: Any) -> Any:
        if isinstance(value, list):
            return [
                [normalise_ipa_symbol(p) if isinstance(p, str) else p for p in pair]
                if isinstance(pair, list)
                else pair
                for pair in value
            ]
        return value

    def can_be_onset(self, base_phone: str) -> bool:
        """Return True if base_phone may appear in syllable onset."""
        if self.max_onset is not None and self.max_onset <= 0:
            return False
        if base_phone in self.disallowed_onsets:
            return False
        if self.allowed_onsets and base_phone not in self.allowed_onsets:
            return False
        return True

    def can_be_coda(self, base_phone: str) -> bool:
        """Return True if base_phone may appear in syllable coda."""
        if self.max_coda is not None and self.max_coda <= 0:
            return False
        if base_phone in self.disallowed_codas:
            return False
        if self.allowed_codas and base_phone not in self.allowed_codas:
            return False
        return True

    def can_sequence_occur(self, p1: str, p2: str, engine: FeatureEngine) -> bool:
        """Return True if adjacent sequence /p1/ + /p2/ can occur within or across syllables."""
        b1, _, _ = engine.split_phone(p1)
        b2, _, _ = engine.split_phone(p2)
        b1_clean = b1.rstrip("\u02b0")
        b2_clean = b2.rstrip("\u02b0")

        if [b1_clean, b2_clean] in self.forbidden_clusters or [p1, p2] in self.forbidden_clusters:
            return False

        f1 = engine.get_features(p1)
        f2 = engine.get_features(p2)
        syl1 = bool(f1.get("syl"))
        syl2 = bool(f2.get("syl"))

        if syl1 and syl2:
            return self.allow_vowel_hiatus is not False
        if syl1 and not syl2:
            return self.can_be_coda(b2_clean) or self.can_be_onset(b2_clean)
        if not syl1 and syl2:
            return self.can_be_onset(b1_clean) or self.can_be_coda(b1_clean)

        # Two adjacent consonants: check cross-syllable coda.onset, onset cluster, or coda cluster
        if self.can_be_coda(b1_clean) and self.can_be_onset(b2_clean):
            return True
        if (
            ((self.max_onset is not None and self.max_onset >= 2) or bool(self.allowed_onset_clusters))
            and self.can_be_onset(b1_clean)
            and self.can_be_onset(b2_clean)
            and (not self.allowed_onset_clusters or [b1_clean, b2_clean] in self.allowed_onset_clusters)
            and [b1_clean, b2_clean] not in self.forbidden_onset_clusters
        ):
            return True
        if (
            ((self.max_coda is not None and self.max_coda >= 2) or bool(self.allowed_coda_clusters))
            and self.can_be_coda(b1_clean)
            and self.can_be_coda(b2_clean)
            and (not self.allowed_coda_clusters or [b1_clean, b2_clean] in self.allowed_coda_clusters)
            and [b1_clean, b2_clean] not in self.forbidden_coda_clusters
        ):
            return True
        return False

    def cache_key(self) -> tuple[Any, ...]:
        """Return a deterministic hashable key for caching resolved orthographies."""
        return (
            self.max_onset,
            self.max_coda,
            tuple(self.allowed_onsets),
            tuple(self.disallowed_onsets),
            tuple(self.allowed_codas),
            tuple(self.disallowed_codas),
            tuple(tuple(x) for x in self.allowed_onset_clusters),
            tuple(tuple(x) for x in self.allowed_coda_clusters),
            tuple(tuple(x) for x in self.forbidden_onset_clusters),
            tuple(tuple(x) for x in self.forbidden_coda_clusters),
            tuple(tuple(x) for x in self.forbidden_clusters),
            self.allow_vowel_hiatus,
            self.allow_s_clusters,
            self.allow_harmonic_clusters,
            self.allow_obstruent_nuclei,
            self.onset_weight,
        )

    def has_constraints(self) -> bool:
        """Return True if any syllable, segment-position, or cluster constraint is active."""
        return any(
            [
                self.max_onset is not None,
                self.max_coda is not None,
                bool(self.allowed_onsets),
                bool(self.disallowed_onsets),
                bool(self.allowed_codas),
                bool(self.disallowed_codas),
                bool(self.allowed_onset_clusters),
                bool(self.allowed_coda_clusters),
                bool(self.forbidden_onset_clusters),
                bool(self.forbidden_coda_clusters),
                bool(self.forbidden_clusters),
                self.allow_vowel_hiatus is False,
                self.allow_s_clusters,
                self.allow_harmonic_clusters,
                self.allow_obstruent_nuclei,
                self.onset_weight != "none",
            ]
        )

    def _coda_ok(self, run: list[str], engine: FeatureEngine) -> bool:
        if self.max_coda is not None and len(run) > self.max_coda:
            return False
        cleaned = [engine.split_phone(p)[0].rstrip("\u02b0") for p in run]
        if any(not self.can_be_coda(c) for c in cleaned):
            return False
        if len(cleaned) >= 2 and self.allowed_coda_clusters:
            for k in range(len(cleaned) - 1):
                if [cleaned[k], cleaned[k + 1]] not in self.allowed_coda_clusters:
                    return False
        if len(cleaned) >= 2 and self.forbidden_coda_clusters:
            for k in range(len(cleaned) - 1):
                if (
                    [cleaned[k], cleaned[k + 1]] in self.forbidden_coda_clusters
                    or [run[k], run[k + 1]] in self.forbidden_coda_clusters
                ):
                    return False
        return True

    def _onset_ok(self, run: list[str], engine: FeatureEngine) -> bool:
        if self.max_onset is not None and len(run) > self.max_onset:
            return False
        cleaned = [engine.split_phone(p)[0].rstrip("\u02b0") for p in run]
        if any(not self.can_be_onset(c) for c in cleaned):
            return False
        if len(cleaned) >= 2 and self.allowed_onset_clusters:
            for k in range(len(cleaned) - 1):
                if [cleaned[k], cleaned[k + 1]] not in self.allowed_onset_clusters:
                    return False
        if len(cleaned) >= 2 and self.forbidden_onset_clusters:
            for k in range(len(cleaned) - 1):
                if (
                    [cleaned[k], cleaned[k + 1]] in self.forbidden_onset_clusters
                    or [run[k], run[k + 1]] in self.forbidden_onset_clusters
                ):
                    return False
        return True

    def find_violations(self, phones: list[str], engine: FeatureEngine) -> list[str]:
        """Return human-readable phonotactic constraint violations for `phones`."""
        if not phones or not self.has_constraints():
            return []
        violations: list[str] = []
        is_syl = [bool(engine.get_features(p).get("syl")) for p in phones]
        cleaned = [engine.split_phone(p)[0].rstrip("\u02b0") for p in phones]

        for i in range(len(phones) - 1):
            if [cleaned[i], cleaned[i + 1]] in self.forbidden_clusters or [
                phones[i],
                phones[i + 1],
            ] in self.forbidden_clusters:
                violations.append(f"forbidden cluster /{phones[i]}{phones[i + 1]}/")
            if is_syl[i] and is_syl[i + 1] and self.allow_vowel_hiatus is False:
                violations.append(f"disallowed vowel hiatus /{phones[i]}{phones[i + 1]}/")

        vowel_idxs = [i for i, s in enumerate(is_syl) if s]
        if not vowel_idxs:
            if not self._onset_ok(phones, engine):
                violations.append(f"consonant-only form /{''.join(phones)}/ violates onset limits")
            return violations

        first_v = vowel_idxs[0]
        last_v = vowel_idxs[-1]
        if first_v > 0 and not self._onset_ok(phones[:first_v], engine):
            violations.append(f"onset /{''.join(phones[:first_v])}/ violates onset constraints")
        if last_v + 1 < len(phones) and not self._coda_ok(phones[last_v + 1 :], engine):
            violations.append(f"coda /{''.join(phones[last_v + 1 :])}/ violates coda constraints")

        for k in range(len(vowel_idxs) - 1):
            c_start = vowel_idxs[k] + 1
            c_end = vowel_idxs[k + 1]
            run = phones[c_start:c_end]
            if not run:
                continue
            valid_split = any(
                self._coda_ok(run[:s], engine) and self._onset_ok(run[s:], engine)
                for s in range(len(run) + 1)
            )
            if not valid_split:
                violations.append(f"medial cluster /{''.join(run)}/ violates syllable structure")
        return violations

    def repair_phones(
        self,
        phones: list[str],
        vowels: list[str],
        engine: FeatureEngine,
        epenthetic_vowel: str | None = None,
    ) -> list[str]:
        """Minimal epenthesis/deletion repair so `phones` obeys this PhonotacticsProfile."""
        if not phones or not self.has_constraints():
            return list(phones)
        ep = epenthetic_vowel or next(
            (v for v in ("ə", "i", "u", "e", "a") if v in vowels),
            vowels[0] if vowels else "a",
        )
        cur = list(phones)
        for _ in range(8):
            if not self.find_violations(cur, engine):
                break
            changed = False

            # 1. Break forbidden clusters or disallowed vowel hiatus
            new_cur: list[str] = []
            i = 0
            while i < len(cur):
                if i + 1 < len(cur):
                    b1 = engine.split_phone(cur[i])[0].rstrip("\u02b0")
                    b2 = engine.split_phone(cur[i + 1])[0].rstrip("\u02b0")
                    if [b1, b2] in self.forbidden_clusters or [cur[i], cur[i + 1]] in self.forbidden_clusters:
                        new_cur.extend([cur[i], ep])
                        i += 1
                        changed = True
                        continue
                    if (
                        self.allow_vowel_hiatus is False
                        and engine.get_features(cur[i]).get("syl")
                        and engine.get_features(cur[i + 1]).get("syl")
                    ):
                        new_cur.append(cur[i])
                        i += 2
                        changed = True
                        continue
                new_cur.append(cur[i])
                i += 1
            cur = new_cur

            is_syl = [bool(engine.get_features(p).get("syl")) for p in cur]
            vowel_idxs = [idx for idx, s in enumerate(is_syl) if s]
            if not vowel_idxs:
                if len(cur) >= 2 and not self._onset_ok(cur, engine):
                    cur = [cur[0], ep] + cur[1:]
                    changed = True
                if not changed:
                    break
                continue

            # 2. Repair initial onset
            first_v = vowel_idxs[0]
            if first_v > 0 and not self._onset_ok(cur[:first_v], engine):
                onset = cur[:first_v]
                if len(onset) == 1:
                    b0 = engine.split_phone(onset[0])[0].rstrip("\u02b0")
                    if self.can_be_coda(b0) and (self.max_onset is None or self.max_onset > 0):
                        cur = [ep] + cur
                    else:
                        cur = cur[1:]
                else:
                    cur = [onset[0], ep] + onset[1:] + cur[first_v:]
                changed = True
                continue

            # 3. Repair medial clusters
            fixed_medial = False
            for k in range(len(vowel_idxs) - 1):
                c_start = vowel_idxs[k] + 1
                c_end = vowel_idxs[k + 1]
                run = cur[c_start:c_end]
                if not run:
                    continue
                if not any(
                    self._coda_ok(run[:s], engine) and self._onset_ok(run[s:], engine)
                    for s in range(len(run) + 1)
                ):
                    if len(run) == 1:
                        # Drop consonant if it can be neither onset nor coda
                        cur = cur[:c_start] + cur[c_end:]
                    else:
                        # Split cluster by inserting epenthetic vowel before final onset portion
                        split_at = c_start + 1
                        cur = cur[:split_at] + [ep] + cur[split_at:]
                    fixed_medial = True
                    changed = True
                    break
            if fixed_medial:
                continue

            # 4. Repair final coda
            last_v = vowel_idxs[-1]
            coda = cur[last_v + 1 :]
            if coda and not self._coda_ok(coda, engine):
                if len(coda) >= 2:
                    cur = cur[: last_v + 2] + [ep] + coda[1:]
                else:
                    b_last = engine.split_phone(coda[0])[0].rstrip("\u02b0")
                    if self.can_be_onset(b_last):
                        cur = cur + [ep]
                    else:
                        cur = cur[: last_v + 1]
                changed = True
            if not changed:
                break
        return cur

    def relax_for_phones(
        self, forms: list[list[str]], engine: FeatureEngine
    ) -> tuple[PhonotacticsProfile, str]:
        """Return (relaxed_profile, dsl_line) minimally accommodating all `forms`."""
        rel = self.model_copy(deep=True)
        for phones in forms:
            if not phones:
                continue
            is_syl = [bool(engine.get_features(p).get("syl")) for p in phones]
            cleaned = [engine.split_phone(p)[0].rstrip("\u02b0") for p in phones]
            for i in range(len(phones) - 1):
                pair = [cleaned[i], cleaned[i + 1]]
                if pair in rel.forbidden_clusters:
                    rel.forbidden_clusters = [x for x in rel.forbidden_clusters if x != pair]
                if is_syl[i] and is_syl[i + 1] and rel.allow_vowel_hiatus is False:
                    rel.allow_vowel_hiatus = True

            v_idxs = [i for i, s in enumerate(is_syl) if s]
            if not v_idxs:
                for c in cleaned:
                    if c in rel.disallowed_onsets:
                        rel.disallowed_onsets.remove(c)
                    if rel.allowed_onsets and c not in rel.allowed_onsets:
                        rel.allowed_onsets.append(c)
                if rel.max_onset is not None and len(cleaned) > rel.max_onset:
                    rel.max_onset = len(cleaned)
                continue

            onset = cleaned[: v_idxs[0]]
            for c in onset:
                if c in rel.disallowed_onsets:
                    rel.disallowed_onsets.remove(c)
                if rel.allowed_onsets and c not in rel.allowed_onsets:
                    rel.allowed_onsets.append(c)
            if rel.max_onset is not None and len(onset) > rel.max_onset:
                rel.max_onset = len(onset)
            if len(onset) == 2 and rel.allowed_onset_clusters and onset not in rel.allowed_onset_clusters:
                rel.allowed_onset_clusters.append(onset)
            if len(onset) >= 2 and rel.forbidden_onset_clusters:
                bad_onsets = {[onset[j], onset[j + 1]][0] + "\0" + onset[j + 1] for j in range(len(onset) - 1)}
                rel.forbidden_onset_clusters = [
                    x for x in rel.forbidden_onset_clusters if f"{x[0]}\0{x[1]}" not in bad_onsets
                ]

            coda = cleaned[v_idxs[-1] + 1 :]
            for c in coda:
                if c in rel.disallowed_codas:
                    rel.disallowed_codas.remove(c)
                if rel.allowed_codas and c not in rel.allowed_codas:
                    rel.allowed_codas.append(c)
            if rel.max_coda is not None and len(coda) > rel.max_coda:
                rel.max_coda = len(coda)
            if len(coda) == 2 and rel.allowed_coda_clusters and coda not in rel.allowed_coda_clusters:
                rel.allowed_coda_clusters.append(coda)
            if len(coda) >= 2 and rel.forbidden_coda_clusters:
                bad_codas = {f"{coda[j]}\0{coda[j + 1]}" for j in range(len(coda) - 1)}
                rel.forbidden_coda_clusters = [
                    x for x in rel.forbidden_coda_clusters if f"{x[0]}\0{x[1]}" not in bad_codas
                ]

            for k in range(len(v_idxs) - 1):
                run_raw = phones[v_idxs[k] + 1 : v_idxs[k + 1]]
                run = cleaned[v_idxs[k] + 1 : v_idxs[k + 1]]
                if not run:
                    continue
                if any(rel._coda_ok(run_raw[:s], engine) and rel._onset_ok(run_raw[s:], engine) for s in range(len(run_raw) + 1)):
                    continue
                if len(run) == 1:
                    if run[0] in rel.disallowed_onsets:
                        rel.disallowed_onsets.remove(run[0])
                    if rel.allowed_onsets and run[0] not in rel.allowed_onsets:
                        rel.allowed_onsets.append(run[0])
                    if rel.max_onset is not None and rel.max_onset < 1:
                        rel.max_onset = 1
                else:
                    # Prefer allowing coda=1 or bumping onset/coda length to split the cluster cleanly
                    if rel.max_coda is not None and rel.max_coda == 0:
                        rel.max_coda = 1
                    elif rel.max_onset is not None and len(run) > rel.max_onset:
                        rel.max_onset = max(rel.max_onset, len(run) - (rel.max_coda or 0))
                    for c in run[:-1]:
                        if c in rel.disallowed_codas:
                            rel.disallowed_codas.remove(c)
                        if rel.allowed_codas and c not in rel.allowed_codas:
                            rel.allowed_codas.append(c)
                    for c in run[-1:]:
                        if c in rel.disallowed_onsets:
                            rel.disallowed_onsets.remove(c)
                        if rel.allowed_onsets and c not in rel.allowed_onsets:
                            rel.allowed_onsets.append(c)
                    if rel.max_coda is not None and not any(
                        rel._coda_ok(run_raw[:s], engine) and rel._onset_ok(run_raw[s:], engine)
                        for s in range(len(run_raw) + 1)
                    ):
                        rel.max_coda = max(rel.max_coda, len(run) - 1)

        parts: list[str] = []
        if rel.max_onset != self.max_onset and rel.max_onset is not None:
            parts.append(f"max_onset={rel.max_onset}")
        if rel.max_coda != self.max_coda and rel.max_coda is not None:
            parts.append(f"max_coda={rel.max_coda}")
        if rel.allow_vowel_hiatus != self.allow_vowel_hiatus and rel.allow_vowel_hiatus is not None:
            parts.append(f"allow_hiatus={'true' if rel.allow_vowel_hiatus else 'false'}")
        if rel.disallowed_onsets != self.disallowed_onsets:
            parts.append(f"disallow_onset=[{', '.join(rel.disallowed_onsets)}]")
        if rel.allowed_onsets != self.allowed_onsets:
            parts.append(f"allow_onset=[{', '.join(rel.allowed_onsets)}]")
        if rel.disallowed_codas != self.disallowed_codas:
            parts.append(f"disallow_coda=[{', '.join(rel.disallowed_codas)}]")
        if rel.allowed_codas != self.allowed_codas:
            parts.append(f"allow_coda=[{', '.join(rel.allowed_codas)}]")
        if rel.forbidden_onset_clusters != self.forbidden_onset_clusters:
            fo_str = ", ".join(f"{a}+{b}" for a, b in rel.forbidden_onset_clusters)
            parts.append(f"forbid_onset=[{fo_str}]")
        if rel.forbidden_coda_clusters != self.forbidden_coda_clusters:
            fc_str = ", ".join(f"{a}+{b}" for a, b in rel.forbidden_coda_clusters)
            parts.append(f"forbid_coda=[{fc_str}]")
        if rel.forbidden_clusters != self.forbidden_clusters:
            f_str = ", ".join(f"{a}+{b}" for a, b in rel.forbidden_clusters)
            parts.append(f"forbid=[{f_str}]")
        dsl_line = ("phonotactics " + " ".join(parts)) if parts else ""
        return rel, dsl_line


class IPASegmenter:
    """Deterministic IPA grapheme-cluster segmenter."""

    @staticmethod
    def segment(ipa_text: str, diphthongs: list[str] | tuple[str, ...] | set[str] | None = None) -> list[str]:
        """Split a space-delimited or contiguous IPA string into discrete phone tokens."""
        cleaned = ipa_text.strip().strip("/")
        if not cleaned:
            return []
        if " " in cleaned:
            tokens: list[str] = []
            for chunk in cleaned.split():
                tokens.extend(IPASegmenter._segment_contiguous(chunk))
        else:
            tokens = IPASegmenter._segment_contiguous(cleaned)
        if diphthongs and len(tokens) >= 2:
            pair_set: set[tuple[str, str]] = set()
            for dp in diphthongs:
                ds = parse_segment(dp)
                if ds.offglide and ds.parts:
                    pair_set.add((ds.parts[0], ds.offglide[0]))
                elif len(ds.parts) >= 2:
                    pair_set.add((ds.parts[0], ds.parts[1]))
            if pair_set:
                merged: list[str] = []
                idx = 0
                while idx < len(tokens):
                    if idx + 1 < len(tokens):
                        s1 = parse_segment(tokens[idx])
                        s2 = parse_segment(tokens[idx + 1])
                        if (
                            len(s1.parts) == 1
                            and len(s2.parts) == 1
                            and not s1.offglide
                            and not s2.offglide
                            and (s1.parts[0], s2.parts[0]) in pair_set
                        ):
                            merged.append(
                                s1.with_updates(
                                    offglide=s2.parts[0] + "\u032f",
                                    length=s2.length or s1.length,
                                    tone=s2.tone if s2.tone is not None else s1.tone,
                                    downstep=s1.downstep or s2.downstep,
                                ).canonical_str(include_prosody=True)
                            )
                            idx += 2
                            continue
                    merged.append(tokens[idx])
                    idx += 1
                return merged
        return tokens

    @staticmethod
    def _segment_contiguous(text: str) -> list[str]:
        norm = normalise_ipa_symbol(unicodedata.normalize("NFD", text).replace("c\u0327", "\u00e7"))
        phones: list[str] = []
        i = 0
        pending_stress = ""
        n = len(norm)
        vowel_bases = _load_vowel_bases()

        def _is_trailing(ch: str) -> bool:
            return (
                ch in _MODIFIER_CHARS
                or ch in _SPACING_MOD_TO_NAME
                or ch in _CHAO_CHARS
                or ch == _DOWNSTEP_CHAR
                or ch == _UPSTEP_CHAR
                or ch in _RELEASE_MOD_CHARS
                or ch in _TONE_DIACRITIC_CHARS
                or ch in {"\u02d1", "\u02de", "\u02e0", "\u02e4"}
                or (unicodedata.combining(ch) > 0 and ch not in _TIE_BARS_SET)
            )

        while i < n:
            ch = norm[i]
            if ch in _STRESS_MARKS:
                pending_stress = ch
                i += 1
                continue
            if ch in _SUPERSCRIPT_CHARS:
                i += 1
                continue
            if ch in {".", " ", "|", _DOUBLE_BAR_CHAR, _GLOBAL_RISE_CHAR, _GLOBAL_FALL_CHAR}:
                i += 1
                continue

            token = pending_stress + ch
            pending_stress = ""
            i += 1

            # Leading pre-gesture superscript (e.g. ⁿd, ᵐb, ᵖm)
            if (
                ch in _PRE_GESTURE_CHARS
                and i < n
                and norm[i] not in _STRESS_MARKS
                and norm[i] not in {".", " ", "|"}
                and norm[i] not in _TIE_BARS_SET
                and not _is_trailing(norm[i])
            ):
                token += norm[i]
                i += 1

            # Consume combining marks attached to part1 BEFORE checking tie bar (fixes t̪͡s̪!)
            while i < n and unicodedata.combining(norm[i]) > 0 and norm[i] not in _TIE_BARS_SET:
                token += norm[i]
                i += 1

            # Consume tie-bar + following segment + its combining marks (affricates / co-articulations / diphthongs)
            while i < n and norm[i] in _TIE_BARS_SET and i + 1 < n:
                token += norm[i] + norm[i + 1]
                i += 2
                while i < n and unicodedata.combining(norm[i]) > 0 and norm[i] not in _TIE_BARS_SET:
                    token += norm[i]
                    i += 1

            # Consume trailing modifiers/combining marks/releases/length/Chao tone letters/downstep
            while i < n and _is_trailing(norm[i]):
                token += norm[i]
                i += 1

            # If this segment is a vowel and immediately followed by V + non-syllabic diacritic (aɪ̯),
            # fold into a single diphthong token.
            seg_base = token.lstrip("\u02c8\u02cc")
            if (
                seg_base
                and seg_base[0] in vowel_bases
                and i + 1 < n
                and norm[i] in vowel_bases
                and norm[i + 1] in {"\u032f", "\u0311"}
            ):
                token += norm[i] + norm[i + 1]
                i += 2
                while i < n and _is_trailing(norm[i]):
                    token += norm[i]
                    i += 1

            phones.append(token)
        return phones


@lru_cache(maxsize=1)
def _load_ipa_table() -> dict[str, dict[str, bool | int]]:
    path = _DATA_DIR / "ipa_features.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    return data["segments"]


@lru_cache(maxsize=1)
def _load_vowel_bases() -> frozenset[str]:
    table = _load_ipa_table()
    bases = {seg for seg, data in table.items() if bool(data.get("syl"))}
    bases.update(("a", "e", "i", "o", "u", "y"))
    return frozenset(bases)


_IGNORE_SOFT_BASE: frozenset[str] = frozenset(
    set(_SEGMENTAL_MODIFIER_NAMES)
    | {
        "stress",
        "secondary_stress",
        "tone",
        "downstep",
        "upstep",
        "liquid",
        "half_long",
        "extra_short",
        "diphthong",
        "rtr",
        "atr",
        "near_high",
        "near_low",
    }
    | _TONE_FEATURE_KEYS
)


class FeatureEngine:
    """SPE/Hayes distinctive-feature matcher and mutator for IPA phones."""

    def __init__(self) -> None:
        self._table = _load_ipa_table()
        self._all_feature_keys = (
            {k for seg in self._table.values() for k in seg if k != "rank"}
            | set(_SEGMENTAL_MODIFIER_NAMES)
            | {
                "stress",
                "secondary_stress",
                "tone",
                "downstep",
                "upstep",
                "liquid",
                "half_long",
                "extra_short",
                "diphthong",
                "rtr",
            }
            | set(_TONE_FEATURE_KEYS)
        )
        self._features_lru = lru_cache(maxsize=8192)(self._compute_features_proxy)
        self._apply_lru = lru_cache(maxsize=8192)(self._apply_features_tuple)

    @staticmethod
    def normalise_feature_name(name: str) -> str:
        key = name.strip().lower()
        return _FEATURE_ALIASES.get(key, key)

    @staticmethod
    def split_phone(phone: str) -> tuple[str, dict[str, bool], str]:
        """Decompose a phone token into (base_segment, suprasegmental_flags, stress_prefix)."""
        return segment_to_flags(parse_segment(phone))

    @staticmethod
    def extract_tone(phone: str) -> str | None:
        """Return canonical tone code (``H``, ``M``, ``L``, ``LH``, ``HL``, ``LHL``, ``HLH``) or None."""
        return parse_segment(phone).tone

    @staticmethod
    def strip_prosody(phone: str) -> str:
        """Strip stress marks, tone marks, and downstep while retaining segmental modifiers."""
        return parse_segment(phone).canonical_str(include_prosody=False)

    @staticmethod
    def format_phone_ipa(
        phone: str,
        ipa_tone_style: IPAToneStyle = "chao",
        extended_tone_levels: bool = False,
    ) -> str:
        """Format a single phone token using Chao tone letters or combining tone diacritics."""
        seg = parse_segment(phone)
        return seg.canonical_str(
            ipa_tone_style=ipa_tone_style,
            include_prosody=True,
            extended_tone_levels=extended_tone_levels,
        )

    @staticmethod
    def compose_phone(base: str, flags: dict[str, bool], stress: str = "") -> str:
        """Reassemble base IPA symbol + modifiers/suprasegmentals in canonical order."""
        return flags_to_segment(base, flags, stress).canonical_str(
            ipa_tone_style="chao", include_prosody=True
        )

    def get_rank(self, symbol: str) -> int:
        """Return cross-linguistic rarity rank from ipa_features.json (default 1)."""
        base = self.split_phone(symbol)[0]
        entry = self._table.get(base)
        if not entry:
            seg = parse_segment(symbol)
            entry = self._table.get(seg.feature_lookup_key)
        if not entry:
            return 1
        return int(entry.get("rank", 1))

    def _get_features_cached(self, phone: str) -> MappingProxyType[str, bool]:
        return self._features_lru(phone)

    def _compute_features_proxy(self, phone: str) -> MappingProxyType[str, bool]:
        seg = parse_segment(phone)
        lookup_key = seg.feature_lookup_key
        base_entry = self._table.get(lookup_key)
        click_overlay: dict[str, bool] = {}
        if base_entry is None and len(seg.parts) == 2:
            e0 = self._table.get(normalise_ipa_symbol(seg.parts[0]))
            e1 = self._table.get(normalise_ipa_symbol(seg.parts[1]))
            if e1 is not None and bool(e1.get("click")):
                base_entry = e1
                if e0 is not None:
                    for ck in ("voi", "nas", "uvular", "dorsal", "velar", "sg", "breathy"):
                        if e0.get(ck):
                            click_overlay[ck] = True
            elif e0 is not None and bool(e0.get("click")):
                base_entry = e0
                click_overlay["affricate"] = True
                click_overlay["delrel"] = True
                if e1 is not None:
                    for ck in ("dorsal", "velar", "uvular"):
                        if e1.get(ck):
                            click_overlay[ck] = True
        if base_entry is None and len(seg.parts) == 1:
            base_entry = self._table.get(normalise_ipa_symbol(seg.parts[0]))
        if base_entry is None and seg.parts:
            # Try first base part when compound diacritics or unindexed tie pairs appear
            p0_clean = normalise_ipa_symbol(seg.parts[0])
            base_entry = self._table.get(p0_clean)

        if base_entry is None:
            feats = {k: False for k in self._all_feature_keys}
        else:
            feats = {k: bool(v) for k, v in base_entry.items() if k != "rank"}
        if click_overlay:
            feats.update(click_overlay)

        # Ensure extended keys always exist
        for k in self._all_feature_keys:
            feats.setdefault(k, False)

        mods = seg.modifiers
        for m in mods:
            if m in feats:
                feats[m] = True
        feats["long"] = seg.length in {"long", "overlong"}
        feats["overlong"] = seg.length == "overlong"
        feats["half_long"] = seg.length == "half_long"
        feats["extra_short"] = seg.length == "extra_short"
        feats["nasalised"] = "nasalised" in mods
        feats["palatalised"] = "palatalised" in mods
        feats["labialised"] = "labialised" in mods
        feats["velarised"] = "velarised" in mods or "velar_pharyngeal_overlay" in mods
        feats["pharyngealised"] = "pharyngealised" in mods
        feats["ejective"] = "ejective" in mods or bool(feats.get("ejective"))
        feats["devoiced"] = "devoiced" in mods
        feats["breathy"] = "breathy" in mods
        feats["creaky"] = "creaky" in mods
        feats["rhoticised"] = "rhoticised" in mods
        feats["stress"] = seg.stress == "primary"
        feats["secondary_stress"] = seg.stress == "secondary"
        feats["tone"] = seg.tone is not None
        feats["downstep"] = seg.downstep
        feats["upstep"] = seg.upstep
        for tk in _TONE_FEATURE_KEYS:
            feats[tk] = False
        if seg.tone is not None:
            feats[TONE_TO_FEATURE[seg.tone]] = True

        # Overlay all Official IPA 2020 diacritic feature semantics without zeroing base features
        if "sg" in mods or "breathy" in mods:
            feats["sg"] = True
        if "devoiced" in mods:
            feats["voi"] = False
        if "voiced" in mods:
            feats["voi"] = True
        if "syllabic" in mods:
            feats["syl"] = True
        if "non_syllabic" in mods:
            feats["syl"] = False
            feats["non_syllabic"] = True
        if "dental" in mods:
            feats["dental"] = True
        if "apical" in mods:
            feats["apical"] = True
        if "laminal" in mods:
            feats["laminal"] = True
        if "linguolabial" in mods:
            feats["linguolabial"] = True
            feats["cor"] = True
            feats["lab"] = True
        if "atr" in mods:
            feats["atr"] = True
            feats["rtr"] = False
        if "rtr" in mods:
            feats["atr"] = False
            feats["rtr"] = True
        if "rhoticised" in mods:
            feats["rhotic"] = True
        if seg.is_diphthong:
            feats["diphthong"] = True
            feats["syl"] = True
        feats["liquid"] = bool(
            feats.get("son") and feats.get("cons") and not feats.get("nas") and not feats.get("syl")
        )
        return MappingProxyType(feats)

    def get_features(self, phone: str) -> dict[str, bool]:
        """Return full boolean feature vector for an IPA phone."""
        return dict(self._get_features_cached(phone))

    def matches(self, phone: str, specs: dict[str, bool]) -> bool:
        """Return True if phone satisfies all [+feat]/[-feat] specifications."""
        feats = self._get_features_cached(phone)
        for raw_key, expected in specs.items():
            key = self.normalise_feature_name(raw_key)
            if feats.get(key, False) != expected:
                return False
        return True

    def apply_features(self, phone: str, mutations: dict[str, bool]) -> str:
        """Apply feature mutations to a phone, returning the closest canonical IPA phone."""
        norm_muts = tuple(sorted((self.normalise_feature_name(k), v) for k, v in mutations.items()))
        return self._apply_lru(phone, norm_muts)

    def _apply_features_tuple(self, phone: str, norm_muts_tuple: tuple[tuple[str, bool], ...]) -> str:
        return self._apply_features_uncached(phone, dict(norm_muts_tuple))

    def _apply_features_uncached(self, phone: str, norm_muts: dict[str, bool]) -> str:
        seg = parse_segment(phone)
        current = self._get_features_cached(phone)

        target_mods = set(seg.modifiers)
        target_length = seg.length
        target_tone = seg.tone
        target_downstep = seg.downstep
        target_upstep = seg.upstep
        target_stress = seg.stress

        # Segmental modifier / suprasegmental mutations handled directly on the Segment AST
        _direct_mods = (
            "nasalised",
            "palatalised",
            "labialised",
            "velarised",
            "pharyngealised",
            "ejective",
            "breathy",
            "creaky",
            "devoiced",
            "dental",
            "linguolabial",
            "atr",
            "rhoticised",
            "unreleased",
            "syllabic",
            "non_syllabic",
            "apical",
            "laminal",
            "raised",
            "lowered",
            "advanced",
            "retracted",
            "centralised",
            "mid_centralised",
            "more_rounded",
            "less_rounded",
            "dentolabial",
            "alveolar_ext",
            "fortis",
            "lenis",
            "denasal",
            "nasal_escape",
            "velopharyngeal_friction",
            "labial_spreading",
            "whistled",
            "derhoticised",
            "lateral_offset_left",
            "lateral_offset_right",
            "pre_voiced",
            "unaspirated",
            "ingressive",
            "egressive",
            "partial_voicing_init",
            "partial_voicing_final",
            "partial_devoicing_init",
            "partial_devoicing_final",
        )
        for mod_key in _direct_mods:
            if mod_key in norm_muts:
                if mod_key == "atr":
                    if norm_muts[mod_key]:
                        target_mods.add("atr")
                        target_mods.discard("rtr")
                    else:
                        target_mods.discard("atr")
                        target_mods.add("rtr")
                elif norm_muts[mod_key]:
                    target_mods.add(mod_key)
                else:
                    target_mods.discard(mod_key)
        if "rtr" in norm_muts:
            if norm_muts["rtr"]:
                target_mods.add("rtr")
                target_mods.discard("atr")
            else:
                target_mods.discard("rtr")

        if "long" in norm_muts:
            if norm_muts["long"]:
                target_length = "long"
            elif target_length in {"long", "overlong"}:
                target_length = ""
        if "overlong" in norm_muts:
            if norm_muts["overlong"]:
                target_length = "overlong"
            elif target_length == "overlong":
                target_length = ""
        if "half_long" in norm_muts:
            target_length = "half_long" if norm_muts["half_long"] else ("" if target_length == "half_long" else target_length)
        if "extra_short" in norm_muts:
            target_length = "extra_short" if norm_muts["extra_short"] else ("" if target_length == "extra_short" else target_length)

        if "stress" in norm_muts:
            target_stress = "primary" if norm_muts["stress"] else ""
        if "secondary_stress" in norm_muts:
            target_stress = "secondary" if norm_muts["secondary_stress"] else ("" if target_stress == "secondary" else target_stress)
        if "downstep" in norm_muts:
            target_downstep = bool(norm_muts["downstep"])
        if "upstep" in norm_muts:
            target_upstep = bool(norm_muts["upstep"])

        if "tone" in norm_muts and not norm_muts["tone"]:
            target_tone = None
        for code in CANONICAL_TONES:
            tk = TONE_TO_FEATURE[code]
            if tk in norm_muts:
                if norm_muts[tk]:
                    target_tone = code
                elif target_tone == code:
                    target_tone = None

        # Fix B1-5: [+voi] clears devoiced ring (U+0325 / U+030A) directly
        base_is_voiced: bool | None = None
        lookup_entry = self._table.get(seg.feature_lookup_key)
        if lookup_entry is not None:
            base_is_voiced = bool(lookup_entry.get("voi", False))
        if norm_muts.get("voi") is True and "devoiced" in target_mods:
            target_mods.discard("devoiced")
            # If the underlying base segment is already voiced (e.g. n̥ -> n), we don't need base lookup
            if base_is_voiced is True and set(norm_muts.keys()) <= {"voi", "devoiced"}:
                return seg.with_updates(
                    modifiers=frozenset(target_mods),
                    length=target_length,
                    tone=target_tone,
                    downstep=target_downstep,
                    upstep=target_upstep,
                    stress=target_stress,
                ).canonical_str(ipa_tone_style="chao", include_prosody=True)

        # Fix B1-1: [+aspirated]/[+sg] attaches ʰ rather than turning stops into /h/!
        is_glottal_fric = len(seg.parts) == 1 and seg.parts[0] in {"h", "ɦ"}
        if "sg" in norm_muts and not is_glottal_fric:
            if norm_muts["sg"]:
                target_mods.add("sg")
            else:
                target_mods.discard("sg")

        # Positional / modifier-only features handled without base-segment table replacement
        _supra_and_pos = (
            set(_direct_mods)
            | {
                "long",
                "overlong",
                "half_long",
                "extra_short",
                "rtr",
                "stress",
                "secondary_stress",
                "tone",
                "downstep",
                "upstep",
                "sg",
                "onset",
                "coda",
                "nucleus",
                "open",
                "closed",
            }
            | _TONE_FEATURE_KEYS
        )
        non_supra = {k: v for k, v in norm_muts.items() if k not in _supra_and_pos}
        if not non_supra:
            return seg.with_updates(
                modifiers=frozenset(target_mods),
                length=target_length,
                tone=target_tone,
                downstep=target_downstep,
                upstep=target_upstep,
                stress=target_stress,
            ).canonical_str(ipa_tone_style="chao", include_prosody=True)

        desired = dict(current)
        desired.update(non_supra)

        # Manner consistency rules so [+fricative] clears stop/affricate and [+stop] clears fric/cont
        if non_supra.get("fricative") is True:
            desired["cont"] = True
            desired["stop"] = False
            desired["affricate"] = False
            desired["delrel"] = True
        elif non_supra.get("cont") is True and current.get("stop"):
            desired["fricative"] = True
            desired["stop"] = False
            desired["delrel"] = True
        elif non_supra.get("stop") is True:
            desired["cont"] = False
            desired["fricative"] = False
            desired["affricate"] = False
            desired["delrel"] = False
        elif non_supra.get("affricate") is True:
            desired["cont"] = False
            desired["stop"] = False
            desired["delrel"] = True

        if non_supra.get("front") is True and current.get("syl"):
            desired["back"] = False
            desired["central"] = False
            desired["lab"] = desired.get("round", False)
        elif non_supra.get("back") is True and current.get("syl"):
            desired["front"] = False
            desired["central"] = False
        if non_supra.get("hi") is True and current.get("syl"):
            desired["mid"] = False
            desired["lo"] = False
        elif non_supra.get("mid") is True and current.get("syl"):
            desired["hi"] = False
            desired["lo"] = False
        elif non_supra.get("lo") is True and current.get("syl"):
            desired["hi"] = False
            desired["mid"] = False

        best_seg = seg.feature_lookup_key or seg.base_str
        best_score: tuple[int, int, int] = (10_000, 10_000, 10_000)

        ignore_soft = _IGNORE_SOFT_BASE
        if any(k in non_supra for k in ("fricative", "cont", "stop", "affricate")):
            ignore_soft = ignore_soft | {"strid"}
        non_supra_items = tuple(non_supra.items())
        soft_items = tuple((fk, fv) for fk, fv in desired.items() if fk not in ignore_soft)
        target_syl = bool(current.get("syl"))
        check_syl = "syl" not in non_supra

        for cand_seg, seg_data in self._table.items():
            if check_syl and bool(seg_data["syl"]) != target_syl:
                continue
            hard_mismatches = 0
            for fk, fv in non_supra_items:
                if bool(seg_data.get(fk, False)) != fv:
                    hard_mismatches += 1
            if hard_mismatches > best_score[0]:
                continue
            soft_mismatches = 0
            for fk, fv in soft_items:
                if bool(seg_data.get(fk, False)) != fv:
                    soft_mismatches += 1
            rank = int(seg_data.get("rank", 5))
            score = (hard_mismatches, soft_mismatches, rank)
            if score < best_score:
                best_score = score
                best_seg = cand_seg

        # Clear devoiced if the chosen segment already matches target voicing
        if norm_muts.get("voi") is True:
            target_mods.discard("devoiced")

        new_base = parse_segment(best_seg)
        if new_base.parts and new_base.parts[0] in {"h", "ɦ"} and len(new_base.parts) == 1:
            target_mods.discard("sg")
        return new_base.with_updates(
            pre_gesture=seg.pre_gesture if not new_base.pre_gesture else new_base.pre_gesture,
            modifiers=frozenset(target_mods),
            release_mods=seg.release_mods,
            length=target_length,
            tone=target_tone,
            downstep=target_downstep,
            upstep=target_upstep,
            stress=target_stress,
        ).canonical_str(ipa_tone_style="chao", include_prosody=True)

    def closest_in_inventory(
        self,
        phone: str,
        inventory: list[str],
        *,
        preserve_prosody: bool = False,
    ) -> str:
        """Map a foreign phone to the phonetically closest phone in recipient inventory."""
        if not inventory:
            return phone
        orig_base, orig_flags, orig_stress = self.split_phone(phone)
        has_prosody = bool(orig_flags.get("tone") or orig_flags.get("downstep") or orig_flags.get("stress") or orig_stress)
        clean = self.strip_prosody(phone) if has_prosody else phone
        matched: str | None = None
        if phone in inventory:
            matched = phone
        elif clean in inventory:
            matched = clean
        elif orig_base in inventory:
            matched = orig_base
        else:
            src_feats = self._get_features_cached(clean)
            best = inventory[0]
            best_dist = 10_000
            _dist_ignore = {
                "liquid",
                "atr",
                "rtr",
                "near_high",
                "near_low",
                "bilabial",
                "labiodental",
                "dental",
                "alveolar",
                "postalveolar",
                "epiglottal",
                "diphthong",
            }
            for cand in inventory:
                c_feats = self._get_features_cached(cand)
                if c_feats["syl"] != src_feats["syl"]:
                    continue
                dist = sum(
                    1
                    for k, v in src_feats.items()
                    if k not in _dist_ignore and c_feats.get(k, False) != v
                )
                if dist < best_dist:
                    best_dist = dist
                    best = cand
            matched = best

        if preserve_prosody and has_prosody and matched is not None:
            m_base, m_flags, m_stress = self.split_phone(matched)
            m_has_h = "\u02b0" in matched
            for tk in _TONE_FEATURE_KEYS:
                if orig_flags.get(tk):
                    m_flags[tk] = True
            if orig_flags.get("tone"):
                m_flags["tone"] = True
            if orig_flags.get("downstep"):
                m_flags["downstep"] = True
            if orig_flags.get("stress"):
                m_flags["stress"] = True
            out = self.compose_phone(m_base.rstrip("\u02b0"), m_flags, orig_stress or m_stress)
            if m_has_h and m_base.rstrip("\u02b0") not in {"h", "ɦ"}:
                out = out.replace(m_base.rstrip("\u02b0"), m_base.rstrip("\u02b0") + "\u02b0", 1)
            return out
        return matched


_ENGINE = FeatureEngine()


def get_feature_engine() -> FeatureEngine:
    """Return shared FeatureEngine singleton."""
    return _ENGINE


class WordGenConfig(BaseModel):
    """Deterministic phonological word-generation settings for proto & runtime OOV synthesis."""

    seed: int = 42
    root_id: str = "proto"
    require_onset: bool = False
    allow_hiatus: bool = False
    vowel_harmony: Literal[
        "none", "front_back", "rounding", "atr", "height", "nasal", "pharyngeal"
    ] = "none"
    harmony_direction: Literal["progressive", "regressive", "bidirectional"] = "progressive"
    harmony_control: Literal["root_controlled", "dominant_recessive"] = "root_controlled"
    harmony_neutral_behavior: Literal["transparent", "opaque"] = "transparent"
    consonant_harmony: Literal[
        "none", "sibilant", "laryngeal", "nasal", "liquid", "dorsal"
    ] = "none"
    min_syllables: int = 1
    max_syllables: int = 3
    phoneme_weights: dict[str, float] = Field(default_factory=dict)
    phoneme_weight_mode: Literal["multiplier", "override"] = "multiplier"
    morph_type: Literal[
        "isolating", "agglutinative", "fusional", "polysynthetic", "templatic"
    ] = "agglutinative"
    compound_synthesis: Literal["auto", "suggest_only", "off"] = "auto"
    sound_symbolism: bool = True
    kinship_universals: bool = True


class PhonologyConfig(BaseModel):
    """Phonological inventory, stress rule, phonotactics, and adaptive orthography mapping."""

    vowels: list[str] = Field(default_factory=lambda: ["a", "e", "i", "o", "u"])
    diphthongs: list[str] = Field(default_factory=list)
    consonants: list[str] = Field(
        default_factory=lambda: ["p", "b", "t", "d", "k", "ɡ", "m", "n", "s", "r", "l", "w", "j", "h"]
    )

    @field_validator("vowels", "diphthongs", "consonants", mode="before")
    @classmethod
    def _normalise_inv_phones(cls, value: Any) -> Any:
        if isinstance(value, list):
            out: list[Any] = []
            for p in value:
                if isinstance(p, str) and p:
                    validate_inventory_symbol_not_voqs(p)
                    out.append(parse_segment(p).canonical_str(include_prosody=True))
                else:
                    out.append(p)
            return out
        return value

    @field_validator("orthography_rules", mode="after")
    @classmethod
    def _normalise_ortho_rules(cls, rules: list[OrthographyRule]) -> list[OrthographyRule]:
        out: list[OrthographyRule] = []
        for r in rules:
            new_pat = [normalise_ipa_symbol(p) for p in r.ipa_pattern]
            new_left = [normalise_ipa_symbol(p) if p != "#" else p for p in r.left_env] if r.left_env is not None else None
            new_right = [normalise_ipa_symbol(p) if p != "#" else p for p in r.right_env] if r.right_env is not None else None
            if new_pat != r.ipa_pattern or new_left != r.left_env or new_right != r.right_env:
                out.append(r.model_copy(update={"ipa_pattern": new_pat, "left_env": new_left, "right_env": new_right}))
            else:
                out.append(r)
        return out
    stress_rule: StressRule = "penultimate"
    foot_type: Literal["none", "trochaic", "iambic"] = "none"
    foot_direction: Literal["left_to_right", "right_to_left"] = "left_to_right"
    foot_moraic: bool = False
    extrametrical_edge: Literal["none", "final", "initial"] = "none"
    prosody: ProsodyConfig = Field(default_factory=ProsodyConfig)
    loan_normalisation: WordNormalisationConfig = Field(default_factory=WordNormalisationConfig)
    compound_normalisation: WordNormalisationConfig = Field(default_factory=WordNormalisationConfig)
    orthography_rules: list[OrthographyRule] = Field(default_factory=list)
    orthography_mode: OrthographyMode = "romanisation"
    orthography_style: OrthographyStyle = "readable"
    capitalisation: CapitalisationPolicy = "sentence_and_proper"
    capitalise_pronouns: PronounCapitalisation = "none"
    capitalise_after_prefix: bool = False
    coda_weight: Literal["heavy", "light"] = "heavy"
    phonotactics: PhonotacticsProfile = Field(default_factory=PhonotacticsProfile)
    word_gen: WordGenConfig | None = None
    orthography_adopted_at: str | None = None

    _resolved_ortho_cache: tuple[Any, Any] | None = PrivateAttr(default=None)

    def _ortho_cache_key(self) -> tuple[Any, ...]:
        return (
            tuple(self.vowels),
            tuple(self.diphthongs),
            tuple(self.consonants),
            self.orthography_mode,
            self.orthography_style,
            self.capitalisation,
            self.capitalise_pronouns,
            self.capitalise_after_prefix,
            self.phonotactics.cache_key(),
            self.prosody.cache_key(),
            tuple(
                (
                    tuple(r.ipa_pattern),
                    r.grapheme,
                    tuple(r.left_env) if r.left_env is not None else None,
                    tuple(r.right_env) if r.right_env is not None else None,
                )
                for r in self.orthography_rules
            ),
        )

    def resolve_orthography(self) -> ResolvedOrthography:
        """Compute and cache the collision-free phoneme->grapheme mapping for this language."""
        from strangelang_translate.orthography.adaptive import resolve_orthography as _resolve_ortho

        key = self._ortho_cache_key()
        if self._resolved_ortho_cache is not None and self._resolved_ortho_cache[0] == key:
            return self._resolved_ortho_cache[1]
        resolved = _resolve_ortho(self, _ENGINE)
        self._resolved_ortho_cache = (key, resolved)
        return resolved

    @staticmethod
    def _accent_to_superscript(accent: str) -> str:
        if all(ch in _SUPERSCRIPT_ACCENT_DIGITS for ch in accent):
            return "".join(_SUPERSCRIPT_ACCENT_DIGITS[ch] for ch in accent)
        return f"^{accent}"

    def _accent_to_diacritic(self, accent: str) -> str:
        if accent == "1":
            return _ACCENT_DIACRITIC_ORDER[0]
        if accent == "2":
            return _ACCENT_DIACRITIC_ORDER[1]
        classes = self.prosody.accent_classes or ["1", "2"]
        try:
            idx = classes.index(accent)
        except ValueError:
            idx = 0
        return _ACCENT_DIACRITIC_ORDER[idx % len(_ACCENT_DIACRITIC_ORDER)]

    @staticmethod
    def _add_vowel_diacritic(chunk: str, mark: str) -> str:
        nfd = unicodedata.normalize("NFD", chunk)
        chars = list(nfd)
        for i, ch in enumerate(chars):
            if ch in _LATIN_VOWEL_BASES:
                # Inspect combining marks immediately attached to this vowel base.
                # Preserve Channel C below-base marks (CCC 220) cleanly and place Channel B prosody above.
                j = i + 1
                has_conflict = False
                while j < len(chars) and unicodedata.combining(chars[j]) > 0:
                    if chars[j] in _TOP_PROSODY_CONFLICTS:
                        has_conflict = True
                        break
                    j += 1
                if has_conflict:
                    return unicodedata.normalize("NFC", chunk)
                insert_at = j
                # Ensure below-base marks precede above-base prosody for canonical NFC composition
                base_ch = chars[i]
                marks = chars[i + 1 : j]
                below = [m for m in marks if unicodedata.combining(m) in {202, 220}]
                other = [m for m in marks if m not in below]
                out = chars[:i] + [base_ch] + below + other + [mark] + chars[insert_at:]
                return unicodedata.normalize("NFC", "".join(out))
        return unicodedata.normalize("NFC", chunk)

    def format_ipa(self, phones: list[str], accent: str | None = None) -> str:
        """Format a phone sequence into display IPA respecting prosody tone & accent styles."""
        ext_levels = self.prosody.uses_extended_tone_levels()
        formatted = [
            _ENGINE.format_phone_ipa(p, self.prosody.ipa_tone_style, extended_tone_levels=ext_levels)
            for p in phones
        ]
        if not formatted:
            return ""
        if self.prosody.system == "pitch_accent" and accent:
            from strangelang_translate.runtime.sound_eval import (
                compute_stressed_vowel_indices,
                syllabify_phones,
            )

            stressed = sorted(compute_stressed_vowel_indices(phones, self.stress_rule, _ENGINE))
            target_idx = 0
            if stressed:
                sv = stressed[0]
                syl = syllabify_phones(phones, _ENGINE, self.phonotactics)
                # Walk back to start of stressed syllable onset
                bounds_before = [b for b in syl.boundaries if b <= sv]
                target_idx = max(bounds_before) if bounds_before else 0
            if 0 <= target_idx < len(formatted):
                seg = formatted[target_idx].lstrip("\u02c8\u02cc")
                if self.prosody.ipa_accent_style == "accent_mark":
                    primary_cls = self.prosody.accent_classes[0] if self.prosody.accent_classes else "1"
                    if accent == primary_cls:
                        formatted[target_idx] = "\u02c8" + seg
                    else:
                        # Fix B1-10: never emit invalid ˈ̂ (combining mark on spacing ˈ).
                        # Place combining accent diacritic on the stressed syllable's vowel nucleus.
                        v_target = stressed[0] if stressed else target_idx
                        if 0 <= v_target < len(formatted):
                            v_seg = parse_segment(formatted[v_target])
                            accent_diac = self._accent_to_diacritic(accent)
                            v_raw = v_seg.canonical_str(include_prosody=False)
                            formatted[v_target] = unicodedata.normalize("NFC", v_raw + accent_diac)
                        else:
                            formatted[target_idx] = "\u02cc" + seg
                else:
                    prefix = self._accent_to_superscript(accent)
                    formatted[target_idx] = prefix + seg
        return "".join(formatted)

    def ipa_to_orthography(self, phones: list[str], accent: str | None = None) -> str:
        """Render IPA phones into surface orthography using explicit rules + adaptive solver."""
        from strangelang_translate.orthography.adaptive import render_unlisted_phone

        resolved = self.resolve_orthography()
        sorted_rules = sorted(
            self.orthography_rules, key=lambda r: len(r.ipa_pattern), reverse=True
        )
        chunks: list[str] = []
        spans: list[tuple[int, int, int]] = []  # (start_phone_idx, end_phone_idx, chunk_idx)
        i = 0
        n = len(phones)
        while i < n:
            matched = False
            for rule in sorted_rules:
                plen = len(rule.ipa_pattern)
                if plen == 0 or i + plen > n:
                    continue
                window_full = [self._strip_suprasegmental_for_ortho(p) for p in phones[i : i + plen]]
                if window_full != rule.ipa_pattern:
                    # Also match bare bases when rule targets unmarked single segments
                    window_base = [
                        _ENGINE.split_phone(p)[0].rstrip("\u02b0") for p in phones[i : i + plen]
                    ]
                    # Only match bare base if rule pattern itself has no suprasegmental marks
                    if not all(
                        not any(
                            v
                            for k, v in _ENGINE.split_phone(pat)[1].items()
                            if k != "tone" and k != "downstep" and k not in _TONE_FEATURE_KEYS
                        )
                        and "\u02b0" not in pat
                        for pat in rule.ipa_pattern
                    ):
                        continue
                    if window_base != rule.ipa_pattern:
                        continue
                    # Preserve contrast if a separate suprasegmental feature was explicitly present
                    # except in latin_script mode where historical rules can intentionally collapse marks
                    if self.orthography_mode == "romanisation" and any(
                        p != wb for p, wb in zip(window_full, window_base)
                    ):
                        continue

                if rule.left_env is not None:
                    if i == 0:
                        left_ok = "#" in rule.left_env
                    else:
                        left_full = self._strip_suprasegmental_for_ortho(phones[i - 1])
                        left_base = _ENGINE.split_phone(phones[i - 1])[0].rstrip("\u02b0")
                        left_ok = left_full in rule.left_env or left_base in rule.left_env
                    if not left_ok:
                        continue
                if rule.right_env is not None:
                    if i + plen >= n:
                        right_ok = "#" in rule.right_env
                    else:
                        right_full = self._strip_suprasegmental_for_ortho(phones[i + plen])
                        right_base = _ENGINE.split_phone(phones[i + plen])[0].rstrip("\u02b0")
                        right_ok = right_full in rule.right_env or right_base in rule.right_env
                    if not right_ok:
                        continue

                spans.append((i, i + plen, len(chunks)))
                chunks.append(rule.grapheme)
                i += plen
                matched = True
                break
            if matched:
                continue

            raw_clean = self._strip_suprasegmental_for_ortho(phones[i])
            if raw_clean in resolved.phoneme_map:
                g = resolved.phoneme_map[raw_clean]
            elif phones[i] in resolved.phoneme_map:
                g = resolved.phoneme_map[phones[i]]
            else:
                g = render_unlisted_phone(raw_clean, resolved, self, _ENGINE)
            spans.append((i, i + 1, len(chunks)))
            chunks.append(g)
            i += 1

        eff = self.prosody.effective_orthography_marking()
        if eff == "unmarked" or not chunks:
            return unicodedata.normalize("NFC", "".join(chunks))

        def _phone_to_chunk_idx(p_idx: int) -> int | None:
            for s, e, c_idx in spans:
                if s <= p_idx < e:
                    return c_idx
            return None

        sys_kind = self.prosody.system
        if eff == "diacritics":
            if sys_kind == "tone":
                t_map = (
                    EXTENDED_TONE_TO_DIACRITIC
                    if self.prosody.uses_extended_tone_levels()
                    else TONE_TO_DIACRITIC
                )
                for p_idx, p in enumerate(phones):
                    t_code = _ENGINE.extract_tone(p)
                    if t_code is None:
                        continue
                    c_idx = _phone_to_chunk_idx(p_idx)
                    if c_idx is not None:
                        chunks[c_idx] = self._add_vowel_diacritic(
                            chunks[c_idx], t_map[t_code]
                        )
            elif sys_kind == "pitch_accent" and accent:
                from strangelang_translate.runtime.sound_eval import compute_stressed_vowel_indices

                stressed = sorted(compute_stressed_vowel_indices(phones, self.stress_rule, _ENGINE))
                v_idxs = [idx for idx, p in enumerate(phones) if _ENGINE.matches(p, {"syl": True})]
                target_v = stressed[0] if stressed else (v_idxs[0] if v_idxs else None)
                if target_v is not None:
                    c_idx = _phone_to_chunk_idx(target_v)
                    if c_idx is not None:
                        chunks[c_idx] = self._add_vowel_diacritic(
                            chunks[c_idx], self._accent_to_diacritic(accent)
                        )
            elif sys_kind == "pitch_drop":
                for p_idx, p in enumerate(phones):
                    if _ENGINE.split_phone(p)[1].get("downstep"):
                        c_idx = _phone_to_chunk_idx(p_idx)
                        if c_idx is not None:
                            chunks[c_idx] = self._add_vowel_diacritic(chunks[c_idx], "\u0301")
            elif sys_kind == "stress":
                from strangelang_translate.runtime.sound_eval import compute_stressed_vowel_indices

                v_idxs = [idx for idx, p in enumerate(phones) if _ENGINE.matches(p, {"syl": True})]
                has_explicit = any(p.startswith("\u02c8") for p in phones)
                if len(v_idxs) >= 2 or has_explicit:
                    stressed = sorted(compute_stressed_vowel_indices(phones, self.stress_rule, _ENGINE))
                    if stressed:
                        c_idx = _phone_to_chunk_idx(stressed[0])
                        if c_idx is not None:
                            chunks[c_idx] = self._add_vowel_diacritic(chunks[c_idx], "\u0301")
            return unicodedata.normalize("NFC", "".join(chunks))

        if eff == "numbers":
            if sys_kind == "tone":
                from strangelang_translate.runtime.sound_eval import syllabify_phones

                syl = syllabify_phones(phones, _ENGINE, self.phonotactics)
                tone_order = list(self.prosody.tones) if self.prosody.tones else list(CANONICAL_TONES)
                bounds_edges = [0, *sorted(syl.boundaries), len(phones)]
                insert_after_chunk: dict[int, str] = {}
                for k in range(len(bounds_edges) - 1):
                    seg_start, seg_end = bounds_edges[k], bounds_edges[k + 1]
                    t_found: str | None = None
                    for p_idx in range(seg_start, seg_end):
                        t_found = _ENGINE.extract_tone(phones[p_idx])
                        if t_found is not None:
                            break
                    if t_found is None:
                        continue
                    try:
                        t_num = str(tone_order.index(t_found) + 1)
                    except ValueError:
                        t_num = str(len(tone_order) + 1)
                    end_c = _phone_to_chunk_idx(seg_end - 1)
                    if end_c is not None:
                        insert_after_chunk[end_c] = insert_after_chunk.get(end_c, "") + t_num
                out_parts: list[str] = []
                for c_idx, ch in enumerate(chunks):
                    out_parts.append(ch)
                    if c_idx in insert_after_chunk:
                        out_parts.append(insert_after_chunk[c_idx])
                return unicodedata.normalize("NFC", "".join(out_parts))
            if sys_kind == "pitch_accent" and accent:
                return unicodedata.normalize("NFC", "".join(chunks) + accent)
            if sys_kind == "pitch_drop":
                from strangelang_translate.runtime.sound_eval import syllabify_phones

                syl = syllabify_phones(phones, _ENGINE, self.phonotactics)
                bounds_edges = [0, *sorted(syl.boundaries), len(phones)]
                drop_syl: int | None = None
                for k in range(len(bounds_edges) - 1):
                    if any(
                        _ENGINE.split_phone(phones[p_idx])[1].get("downstep")
                        for p_idx in range(bounds_edges[k], bounds_edges[k + 1])
                    ):
                        drop_syl = k + 1
                        break
                suffix = str(drop_syl) if drop_syl is not None else ""
                return unicodedata.normalize("NFC", "".join(chunks) + suffix)
            return unicodedata.normalize("NFC", "".join(chunks))

        if eff == "custom":
            markers = self.prosody.orthography_markers
            if sys_kind == "tone":
                from strangelang_translate.runtime.sound_eval import syllabify_phones

                syl = syllabify_phones(phones, _ENGINE, self.phonotactics)
                bounds_edges = [0, *sorted(syl.boundaries), len(phones)]
                insert_after_chunk = {}
                for k in range(len(bounds_edges) - 1):
                    seg_start, seg_end = bounds_edges[k], bounds_edges[k + 1]
                    t_found = None
                    for p_idx in range(seg_start, seg_end):
                        t_found = _ENGINE.extract_tone(phones[p_idx])
                        if t_found is not None:
                            break
                    if t_found is None:
                        continue
                    mk = markers.get(t_found, "")
                    if mk:
                        end_c = _phone_to_chunk_idx(seg_end - 1)
                        if end_c is not None:
                            insert_after_chunk[end_c] = insert_after_chunk.get(end_c, "") + mk
                out_parts = []
                for c_idx, ch in enumerate(chunks):
                    out_parts.append(ch)
                    if c_idx in insert_after_chunk:
                        out_parts.append(insert_after_chunk[c_idx])
                return unicodedata.normalize("NFC", "".join(out_parts))
            if sys_kind == "pitch_accent" and accent:
                mk = markers.get(accent, "")
                return unicodedata.normalize("NFC", "".join(chunks) + mk)
            if sys_kind == "pitch_drop":
                mk = markers.get("downstep", "'")
                for p_idx, p in enumerate(phones):
                    if _ENGINE.split_phone(p)[1].get("downstep"):
                        c_idx = _phone_to_chunk_idx(p_idx)
                        if c_idx is not None:
                            chunks[c_idx] = chunks[c_idx] + mk
                return unicodedata.normalize("NFC", "".join(chunks))

        return unicodedata.normalize("NFC", "".join(chunks))

    def orthography_to_ipa_candidates(self, surface: str, *, max_candidates: int = 16) -> list[list[str]]:
        """Grapheme-cluster-aware multi-candidate reverse trie returning all valid homograph parses."""
        unicase = self.capitalisation == "none"
        norm_fn = (
            (lambda s: unicodedata.normalize("NFC", s))
            if unicase
            else (lambda s: unicodedata.normalize("NFC", s).lower())
        )

        def _split_clusters(text: str) -> tuple[str, ...]:
            nfd = unicodedata.normalize("NFD", norm_fn(text))
            raw_clusters: list[str] = []
            for ch in nfd:
                if unicodedata.combining(ch) > 0 and raw_clusters:
                    raw_clusters[-1] += ch
                else:
                    raw_clusters.append(ch)
            # Recompose NFC per cluster while preserving atomic precomposed 'ç'
            return tuple(unicodedata.normalize("NFC", c).replace("c\u0327", "\u00e7") for c in raw_clusters if c)

        word = norm_fn(surface).strip()
        if not word:
            return []
        eff_prosody = self.prosody.effective_orthography_marking()
        strip_prosody_diac = eff_prosody == "diacritics" and self.prosody.system != "stress"

        # Strip trailing custom / numeric pitch-accent or pitch-drop markers (B1-18)
        if eff_prosody == "numbers" and self.prosody.system in {"pitch_accent", "pitch_drop"}:
            word = word.rstrip("0123456789")
        elif eff_prosody == "custom" and self.prosody.system == "pitch_accent":
            for mk in sorted(self.prosody.orthography_markers.values(), key=len, reverse=True):
                if mk and word.endswith(mk):
                    word = word[: -len(mk)]
                    break

        clusters = _split_clusters(word)
        if not clusters:
            return []

        # Build multi-valued grapheme-cluster trie preserving ALL intentional homographs.
        # Entry tuple: (ipa_phones, priority) where higher priority wins ordering (3=explicit, 2=adaptive, 1=fallback).
        trie: dict[tuple[str, ...], list[tuple[list[str], int]]] = {}
        # Also track primary single-choice map for right-environment lookahead
        primary_map: dict[str, list[str]] = {}

        def _add_entry(grapheme: str, ipa_seq: list[str], priority: int) -> None:
            g_clusters = _split_clusters(grapheme)
            if not g_clusters:
                return
            norm_seq = [normalise_ipa_symbol(p) for p in ipa_seq]
            bucket = trie.setdefault(g_clusters, [])
            for idx, (existing_seq, existing_prio) in enumerate(bucket):
                if existing_seq == norm_seq:
                    if priority > existing_prio:
                        bucket[idx] = (norm_seq, priority)
                    return
            bucket.append((norm_seq, priority))
            gk = "".join(g_clusters)
            if priority >= 2 or gk not in primary_map:
                primary_map[gk] = norm_seq

        # 1. Lowest priority: static generic fallback for unseen letters
        for grapheme, ipa in _DEFAULT_ORTHO_TO_IPA:
            _add_entry(grapheme, [ipa], 1)

        # 2. Mid priority: adaptive resolved phoneme_map
        for ipa_seg, graph in sorted(
            resolved_map := self.resolve_orthography().phoneme_map.items(),
            key=lambda kv: (len(kv[0]), kv[0]),
            reverse=True,
        ):
            if graph:
                _add_entry(graph, [ipa_seg], 2)
        _ = resolved_map

        # 3. Highest priority: unconditional explicit orthography_rules
        for rule in reversed(self.orthography_rules):
            if rule.grapheme and rule.left_env is None and rule.right_env is None:
                _add_entry(rule.grapheme, list(rule.ipa_pattern), 3)

        max_trie_len = max((len(k) for k in trie), default=1)
        # Contextual explicit orthography_rules (B1-18)
        ctx_rules: list[tuple[tuple[str, ...], OrthographyRule]] = []
        for rule in self.orthography_rules:
            if rule.grapheme and (rule.left_env is not None or rule.right_env is not None):
                rc = _split_clusters(rule.grapheme)
                if rc:
                    ctx_rules.append((rc, rule))
        ctx_rules.sort(key=lambda pair: len(pair[0]), reverse=True)

        tone_order = list(self.prosody.tones) if self.prosody.tones else list(CANONICAL_TONES)
        custom_tone_markers: list[tuple[tuple[str, ...], str]] = []
        if eff_prosody == "custom" and self.prosody.system == "tone":
            for t_code, mk in self.prosody.orthography_markers.items():
                if mk:
                    mc = _split_clusters(mk)
                    if mc:
                        custom_tone_markers.append((mc, t_code))
            custom_tone_markers.sort(key=lambda kv: len(kv[0]), reverse=True)

        def _strip_prosody_cluster(cluster: str) -> tuple[str, list[str]]:
            nfd = unicodedata.normalize("NFD", cluster)
            base_parts = [c for c in nfd if c not in _TONE_DIACRITIC_CHARS]
            tone_parts = [c for c in nfd if c in _TONE_DIACRITIC_CHARS]
            base_str = unicodedata.normalize("NFC", "".join(base_parts)).replace("c\u0327", "\u00e7")
            return norm_fn(base_str), tone_parts

        def _apply_tone_to_phones(seq: list[str], t_code: str) -> list[str]:
            if not seq:
                return seq
            out = list(seq)
            out[-1] = parse_segment(out[-1]).with_updates(tone=t_code).canonical_str(
                ipa_tone_style="chao", include_prosody=True
            )
            return out

        n = len(clusters)
        results: dict[tuple[str, ...], tuple[int, int, int, int]] = {}
        # Score tuple (higher is better): (no_fallback, sum_priority, -legal_violations, -len_phones, match_bonus)
        memo_visited: set[tuple[int, tuple[str, ...]]] = set()
        raw_hits: list[tuple[list[str], int, int, int]] = []  # (phones, prio_sum, ctx_bonus, fallback_drops)
        hard_node_budget = [0]

        def _seq_violations(seq: list[str]) -> int:
            v = 0
            for k in range(len(seq) - 1):
                if not self.phonotactics.can_sequence_occur(seq[k], seq[k + 1], _ENGINE):
                    v += 1
            return v

        def _dfs(pos: int, acc: list[str], prio_sum: int, ctx_bonus: int, fb_drops: int) -> None:
            if hard_node_budget[0] >= 256 or len(raw_hits) >= max_candidates * 4:
                return
            hard_node_budget[0] += 1
            if pos == n:
                if acc:
                    raw_hits.append((list(acc), prio_sum, ctx_bonus, fb_drops))
                return
            state_key = (pos, tuple(acc[-2:]))
            if len(memo_visited) > 512 and state_key in memo_visited:
                return
            memo_visited.add(state_key)

            # 1. Contextual explicit orthography rules
            for r_cl, rule in ctx_rules:
                r_len = len(r_cl)
                if pos + r_len > n or clusters[pos : pos + r_len] != r_cl:
                    continue
                if rule.left_env is not None:
                    if not acc:
                        left_ok = "#" in rule.left_env
                    else:
                        lp_full = self._strip_suprasegmental_for_ortho(acc[-1])
                        lp_base = _ENGINE.split_phone(acc[-1])[0]
                        left_ok = lp_full in rule.left_env or lp_base in rule.left_env
                    if not left_ok:
                        continue
                if rule.right_env is not None:
                    end_i = pos + r_len
                    if end_i >= n:
                        right_ok = "#" in rule.right_env
                    else:
                        nxt_c = clusters[end_i]
                        right_cands = [
                            seq[0] for seq, _ in trie.get((nxt_c,), []) if seq
                        ]
                        r_ch = normalise_ipa_symbol(nxt_c)
                        right_ok = any(
                            rc in rule.right_env or _ENGINE.split_phone(rc)[0] in rule.right_env
                            for rc in right_cands
                        ) or (r_ch in rule.right_env)
                    if not right_ok:
                        continue
                _dfs(
                    pos + r_len,
                    acc + [normalise_ipa_symbol(p) for p in rule.ipa_pattern],
                    prio_sum + 4 * r_len,
                    ctx_bonus + 1,
                    fb_drops,
                )

            # 2. Numeric or custom tone markers after syllable/vowel (B1-18)
            cur_cl = clusters[pos]
            if eff_prosody == "numbers" and self.prosody.system == "tone" and cur_cl.isdigit() and acc:
                t_idx = int(cur_cl) - 1
                if 0 <= t_idx < len(tone_order):
                    t_chao = TONE_TO_CHAO.get(tone_order[t_idx], "")
                    if t_chao:
                        new_acc = list(acc)
                        for j in range(len(new_acc) - 1, -1, -1):
                            if _ENGINE.matches(new_acc[j], {"syl": True}):
                                new_acc[j] = parse_segment(new_acc[j]).with_updates(
                                    tone=tone_order[t_idx]
                                ).canonical_str(ipa_tone_style="chao", include_prosody=True)
                                break
                        _dfs(pos + 1, new_acc, prio_sum + 2, ctx_bonus, fb_drops)
                        return

            if custom_tone_markers and acc:
                for mc, t_code in custom_tone_markers:
                    m_len = len(mc)
                    if pos + m_len <= n and clusters[pos : pos + m_len] == mc:
                        new_acc = list(acc)
                        for j in range(len(new_acc) - 1, -1, -1):
                            if _ENGINE.matches(new_acc[j], {"syl": True}):
                                new_acc[j] = parse_segment(new_acc[j]).with_updates(
                                    tone=t_code
                                ).canonical_str(ipa_tone_style="chao", include_prosody=True)
                                break
                        _dfs(pos + m_len, new_acc, prio_sum + 2 * m_len, ctx_bonus, fb_drops)
                        return

            # 3. Multi-cluster trie matches (longest first so best candidate surfaces first)
            matched_any = False
            max_end = min(n, pos + max_trie_len)
            for end in range(max_end, pos, -1):
                span = clusters[pos:end]
                entries = trie.get(span)
                if not entries:
                    continue
                matched_any = True
                sorted_entries = sorted(entries, key=lambda ep: ep[1], reverse=True)
                for seq, prio in sorted_entries:
                    _dfs(end, acc + seq, prio_sum + prio * (end - pos), ctx_bonus, fb_drops)

            # 4. Channel B prosody-diacritic-stripped vowel cluster (e.g. ą́ -> ã˥, ã́ -> ã˥, á -> a˥, a᷈ -> a˧˦˧)
            if strip_prosody_diac:
                stripped, tone_parts = _strip_prosody_cluster(cur_cl)
                if tone_parts and stripped:
                    sub_entries = trie.get((stripped,))
                    cands_seqs: list[tuple[list[str], int]] = []
                    if sub_entries:
                        cands_seqs.extend((list(s), p) for s, p in sub_entries)
                    else:
                        nfd_s = unicodedata.normalize("NFD", stripped)
                        if len(nfd_s) > 1 and (nfd_s[0],) in trie:
                            b0_str = nfd_s[0]
                            extra_m = nfd_s[1:]
                            for s, p in trie.get((b0_str,), []):
                                if s:
                                    ns = list(s)
                                    ns[-1] = ns[-1] + extra_m
                                    cands_seqs.append((ns, p))
                        elif stripped[:1].isalpha():
                            cands_seqs.append(([normalise_ipa_symbol(stripped)], 0))
                    for seq, prio in cands_seqs:
                        if self.prosody.system == "tone":
                            d_map = (
                                EXTENDED_DIACRITIC_TO_TONE
                                if self.prosody.uses_extended_tone_levels()
                                else DIACRITIC_TO_TONE
                            )
                            t_code = d_map.get(tone_parts[-1])
                            if t_code is not None:
                                seq = _apply_tone_to_phones(seq, t_code)
                        elif self.prosody.system == "pitch_drop" and "\u0301" in tone_parts and seq:
                            seq = list(seq)
                            seq[-1] = parse_segment(seq[-1]).with_updates(
                                downstep=True
                            ).canonical_str(ipa_tone_style="chao", include_prosody=True)
                        _dfs(pos + 1, acc + seq, prio_sum + prio, ctx_bonus, fb_drops)
                        matched_any = True

            # 5. Unmapped single-cluster fallback so decoding never stalls
            if not matched_any:
                if cur_cl[:1].isalpha():
                    _dfs(pos + 1, acc + [normalise_ipa_symbol(cur_cl)], prio_sum, ctx_bonus, fb_drops + 1)
                else:
                    _dfs(pos + 1, acc, prio_sum, ctx_bonus, fb_drops + 1)

        _dfs(0, [], 0, 0, 0)

        # If any exact (zero-fallback-drop) parse exists, discard parses that dropped unmapped characters.
        exact_hits = [h for h in raw_hits if h[3] == 0]
        use_hits = exact_hits if exact_hits else raw_hits

        for seq, prio_sum, ctx_bonus, fb_drops in use_hits:
            key = tuple(seq)
            score = (-fb_drops, prio_sum + ctx_bonus * 2, -_seq_violations(seq), -len(seq))
            prev = results.get(key)
            if prev is None or score > prev:
                results[key] = score

        ranked = sorted(results.items(), key=lambda kv: kv[1], reverse=True)
        return [list(k) for k, _ in ranked[:max_candidates]]

    @staticmethod
    def _strip_suprasegmental_for_ortho(phone: str) -> str:
        return parse_segment(phone).canonical_str(include_prosody=False)
