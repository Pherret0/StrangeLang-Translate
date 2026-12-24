"""Phonology models, IPA segmentation, and SPE/Hayes distinctive-feature engine."""

from __future__ import annotations

import json
import unicodedata
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, Field, PrivateAttr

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
_STRESS_MARKS = {"\u02c8": "primary", "\u02cc": "secondary"}  # ˈ and ˌ
_DOWNSTEP_CHAR = "\ua71c"  # ꜜ
_CHAO_CHARS = frozenset("\u02e5\u02e6\u02e7\u02e8\u02e9")  # ˥ ˦ ˧ ˨ ˩
_SUPERSCRIPT_ACCENT_DIGITS: dict[str, str] = {
    "0": "⁰",
    "1": "¹",
    "2": "²",
    "3": "³",
    "4": "⁴",
    "5": "⁵",
    "6": "⁶",
    "7": "⁷",
    "8": "⁸",
    "9": "⁹",
}
_SUPERSCRIPT_CHARS = frozenset(_SUPERSCRIPT_ACCENT_DIGITS.values())

CANONICAL_TONES: tuple[str, ...] = ("H", "M", "L", "LH", "HL", "LHL", "HLH")
TONE_TO_CHAO: dict[str, str] = {
    "H": "˥",
    "M": "˧",
    "L": "˩",
    "LH": "˧˥",
    "HL": "˥˩",
    "LHL": "˨˩˦",
    "HLH": "˧˥˧",
}
CHAO_TO_TONE: dict[str, str] = {
    "˥": "H",
    "˦": "H",
    "˧": "M",
    "˨": "L",
    "˩": "L",
    "˧˥": "LH",
    "˨˦": "LH",
    "˩˥": "LH",
    "˩˧": "LH",
    "˥˩": "HL",
    "˥˧": "HL",
    "˦˨": "HL",
    "˧˩": "HL",
    "˨˩˦": "LHL",
    "˧˩˥": "LHL",
    "˧˥˧": "HLH",
    "˨˦˨": "HLH",
}
_CHAO_SEQ_ORDER: tuple[str, ...] = tuple(sorted(CHAO_TO_TONE.keys(), key=len, reverse=True))
TONE_TO_DIACRITIC: dict[str, str] = {
    "H": "\u0301",    # acute
    "M": "\u0304",    # macron
    "L": "\u0300",    # grave
    "LH": "\u030c",   # caron
    "HL": "\u0302",   # circumflex
    "LHL": "\u0306",  # breve
    "HLH": "\u0307",  # dot above
}
DIACRITIC_TO_TONE: dict[str, str] = {v: k for k, v in TONE_TO_DIACRITIC.items()}
_TONE_DIACRITIC_CHARS = frozenset(DIACRITIC_TO_TONE.keys())
_TOP_PROSODY_CONFLICTS = frozenset({"\u0301", "\u0300", "\u0302", "\u0304", "\u030c"})
TONE_TO_FEATURE: dict[str, str] = {
    "H": "high_tone",
    "M": "mid_tone",
    "L": "low_tone",
    "LH": "rising_tone",
    "HL": "falling_tone",
    "LHL": "dipping_tone",
    "HLH": "peaking_tone",
}
FEATURE_TO_TONE: dict[str, str] = {v: k for k, v in TONE_TO_FEATURE.items()}
_TONE_FEATURE_KEYS: frozenset[str] = frozenset(TONE_TO_FEATURE.values())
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
    "voi": "voi",
    "voice": "voi",
    "voiced": "voi",
    "sg": "sg",
    "aspirated": "sg",
    "lab": "lab",
    "labial": "lab",
    "bilabial": "lab",
    "cor": "cor",
    "coronal": "cor",
    "ant": "ant",
    "anterior": "ant",
    "alveolar": "ant",
    "strid": "strid",
    "strident": "strid",
    "sibilant": "strid",
    "palatal": "palatal",
    "postalveolar": "palatal",
    "velar": "velar",
    "glottal": "glottal",
    "dorsal": "dorsal",
    "hi": "hi",
    "high": "hi",
    "mid": "mid",
    "lo": "lo",
    "low": "lo",
    "front": "front",
    "central": "central",
    "back": "back",
    "round": "round",
    "rounded": "round",
    "tense": "tense",
    "long": "long",
    "nasalised": "nasalised",
    "nasalized": "nasalised",
    "palatalised": "palatalised",
    "palatalized": "palatalised",
    "labialised": "labialised",
    "labialized": "labialised",
    "ejective": "ejective",
    "implosive": "implosive",
    "click": "click",
    "retroflex": "retroflex",
    "uvular": "uvular",
    "pharyngeal": "pharyngeal",
    "trill": "trill",
    "tap": "tap",
    "stress": "stress",
    "stressed": "stress",
    "tone": "tone",
    "tonal": "tone",
    "high_tone": "high_tone",
    "h_tone": "high_tone",
    "tone_h": "high_tone",
    "htone": "high_tone",
    "mid_tone": "mid_tone",
    "m_tone": "mid_tone",
    "tone_m": "mid_tone",
    "mtone": "mid_tone",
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
    "lhl_tone": "dipping_tone",
    "tone_lhl": "dipping_tone",
    "peaking_tone": "peaking_tone",
    "peaking": "peaking_tone",
    "hlh_tone": "peaking_tone",
    "tone_hlh": "peaking_tone",
    "downstep": "downstep",
    "pitch_drop": "downstep",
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
    "g͡b": "gb",
    "ŋ͡m": "nm",
    "ɧ": "sj",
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


class ProsodyConfig(BaseModel):
    """Language-level prosody configuration covering stress, pitch accent, downstep, and tone."""

    system: ProsodySystem = "stress"
    tones: list[str] = Field(default_factory=list)
    accent_classes: list[str] = Field(default_factory=lambda: ["1", "2"])
    default_accent: str = "1"
    affix_accent_interaction: bool = True
    ipa_tone_style: IPAToneStyle = "chao"
    ipa_accent_style: IPAAccentStyle = "superscript"
    orthography_marking: ProsodyOrthographyMarking = "auto"
    orthography_markers: dict[str, str] = Field(default_factory=dict)

    def effective_orthography_marking(self) -> Literal["unmarked", "diacritics", "numbers", "custom"]:
        """Resolve ``'auto'`` to the default marking policy for the active prosodic system."""
        if self.orthography_marking == "auto":
            return "unmarked" if self.system == "stress" else "diacritics"
        return self.orthography_marking

    def cache_key(self) -> tuple[Any, ...]:
        return (
            self.system,
            tuple(self.tones),
            tuple(self.accent_classes),
            self.default_accent,
            self.affix_accent_interaction,
            self.ipa_tone_style,
            self.ipa_accent_style,
            self.orthography_marking,
            tuple(sorted(self.orthography_markers.items())),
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
    def segment(ipa_text: str) -> list[str]:
        """Split a space-delimited or contiguous IPA string into discrete phone tokens."""
        cleaned = ipa_text.strip().strip("/")
        if not cleaned:
            return []
        if " " in cleaned:
            tokens: list[str] = []
            for chunk in cleaned.split():
                tokens.extend(IPASegmenter._segment_contiguous(chunk))
            return tokens
        return IPASegmenter._segment_contiguous(cleaned)

    @staticmethod
    def _segment_contiguous(text: str) -> list[str]:
        norm = unicodedata.normalize("NFD", text)
        # Re-normalize ASCII+latin except keep combining tilde/ring explicit
        phones: list[str] = []
        i = 0
        pending_stress = ""
        n = len(norm)
        while i < n:
            ch = norm[i]
            if ch in _STRESS_MARKS:
                pending_stress = ch
                i += 1
                continue
            if ch in _SUPERSCRIPT_CHARS:
                i += 1
                continue
            if ch in {".", " ", "|"}:
                i += 1
                continue
            token = pending_stress + ch
            pending_stress = ""
            i += 1
            # Consume tie-bar + following consonant (affricates / co-articulations)
            while i < n and norm[i] in _TIE_BARS and i + 1 < n:
                token += norm[i] + norm[i + 1]
                i += 2
            # Consume trailing modifiers/combining marks/Chao tone letters/downstep
            while i < n and (
                norm[i] in _MODIFIER_CHARS
                or norm[i] in _CHAO_CHARS
                or norm[i] == _DOWNSTEP_CHAR
                or unicodedata.combining(norm[i]) > 0
            ):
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


class FeatureEngine:
    """SPE/Hayes distinctive-feature matcher and mutator for IPA phones."""

    def __init__(self) -> None:
        self._table = _load_ipa_table()
        self._all_feature_keys = (
            {k for seg in self._table.values() for k in seg if k != "rank"}
            | {
                "long",
                "nasalised",
                "palatalised",
                "labialised",
                "ejective",
                "stress",
                "devoiced",
                "tone",
                "downstep",
            }
            | set(_TONE_FEATURE_KEYS)
        )

    @staticmethod
    def normalise_feature_name(name: str) -> str:
        key = name.strip().lower()
        return _FEATURE_ALIASES.get(key, key)

    @staticmethod
    def split_phone(phone: str) -> tuple[str, dict[str, bool], str]:
        """Decompose a phone token into (base_segment, suprasegmental_flags, stress_prefix)."""
        stress = ""
        rest = phone
        while rest and rest[0] in _SUPERSCRIPT_CHARS:
            rest = rest[1:]
        if rest and rest[0] in _STRESS_MARKS:
            stress = rest[0]
            rest = rest[1:]
        # Decompose precomposed Unicode (e.g. NFC 'ã', 'á') so combining marks are inspected
        rest = unicodedata.normalize("NFD", rest)
        flags: dict[str, bool] = {
            "stress": stress == "\u02c8",
            "long": False,
            "nasalised": False,
            "palatalised": False,
            "labialised": False,
            "ejective": False,
            "devoiced": False,
            "tone": False,
            "high_tone": False,
            "mid_tone": False,
            "low_tone": False,
            "rising_tone": False,
            "falling_tone": False,
            "dipping_tone": False,
            "peaking_tone": False,
            "downstep": False,
        }
        base_chars: list[str] = []
        chao_chars: list[str] = []
        tone_diacs: list[str] = []
        for ch in rest:
            if ch in _MODIFIER_CHARS:
                flags[_MODIFIER_CHARS[ch]] = True
            elif ch == _DOWNSTEP_CHAR:
                flags["downstep"] = True
            elif ch in _CHAO_CHARS:
                chao_chars.append(ch)
            elif ch in _TONE_DIACRITIC_CHARS:
                tone_diacs.append(ch)
            else:
                base_chars.append(ch)
        base_no_tone = unicodedata.normalize("NFC", "".join(base_chars))
        detected_tone: str | None = None
        if chao_chars:
            chao_str = "".join(chao_chars)
            for pat in _CHAO_SEQ_ORDER:
                if chao_str == pat or chao_str.endswith(pat):
                    detected_tone = CHAO_TO_TONE[pat]
                    break
            if detected_tone is None and chao_chars[-1] in CHAO_TO_TONE:
                detected_tone = CHAO_TO_TONE[chao_chars[-1]]
            # Preserve any non-tone diacritic that happened to appear on a consonant with Chao marks
            if tone_diacs:
                base = unicodedata.normalize("NFC", "".join(base_chars) + "".join(tone_diacs))
            else:
                base = base_no_tone
        elif tone_diacs and base_no_tone.rstrip("\u02b0") in _load_vowel_bases():
            for td in reversed(tone_diacs):
                cand = DIACRITIC_TO_TONE.get(td)
                if cand is not None:
                    detected_tone = cand
                    break
            base = base_no_tone
        elif tone_diacs:
            # Combining mark on a consonant (e.g. č, ś, ń) belongs to the segmental base
            raw_non_mod = [
                ch
                for ch in rest
                if ch not in _MODIFIER_CHARS and ch != _DOWNSTEP_CHAR and ch not in _CHAO_CHARS
            ]
            base = unicodedata.normalize("NFC", "".join(raw_non_mod))
        else:
            base = base_no_tone

        if detected_tone is not None:
            flags["tone"] = True
            flags[TONE_TO_FEATURE[detected_tone]] = True
        return base, flags, stress

    @staticmethod
    def extract_tone(phone: str) -> str | None:
        """Return canonical tone code (``H``, ``M``, ``L``, ``LH``, ``HL``, ``LHL``, ``HLH``) or None."""
        _, flags, _ = FeatureEngine.split_phone(phone)
        for code in CANONICAL_TONES:
            if flags.get(TONE_TO_FEATURE[code]):
                return code
        return None

    @staticmethod
    def strip_prosody(phone: str) -> str:
        """Strip stress marks, tone marks, and downstep while retaining segmental modifiers."""
        base, flags, _ = FeatureEngine.split_phone(phone)
        has_h = "\u02b0" in phone
        base_clean = base.rstrip("\u02b0")
        out = base_clean
        if has_h and base_clean not in {"h", "ɦ"}:
            out += "\u02b0"
        if flags.get("nasalised"):
            out += "\u0303"
        if flags.get("devoiced"):
            out += "\u0325"
        if flags.get("palatalised"):
            out += "\u02b2"
        if flags.get("labialised"):
            out += "\u02b7"
        if flags.get("ejective"):
            out += "\u02bc"
        if flags.get("long"):
            out += "\u02d0"
        return out

    @staticmethod
    def format_phone_ipa(phone: str, ipa_tone_style: IPAToneStyle = "chao") -> str:
        """Format a single phone token using Chao tone letters or combining tone diacritics."""
        base, flags, stress = FeatureEngine.split_phone(phone)
        has_h = "\u02b0" in phone
        base_clean = base.rstrip("\u02b0")
        tone_code: str | None = None
        for code in CANONICAL_TONES:
            if flags.get(TONE_TO_FEATURE[code]):
                tone_code = code
                break
        if tone_code is None and not flags.get("downstep"):
            return phone
        prefix = "\u02c8" if flags.get("stress") else (stress if stress == "\u02cc" else "")
        seg = base_clean
        if ipa_tone_style == "diacritics" and tone_code is not None:
            seg = unicodedata.normalize("NFC", seg + TONE_TO_DIACRITIC[tone_code])
        out = prefix + seg
        if flags.get("nasalised"):
            out += "\u0303"
        if flags.get("devoiced"):
            out += "\u0325"
        if has_h and base_clean not in {"h", "ɦ"}:
            out += "\u02b0"
        if flags.get("palatalised"):
            out += "\u02b2"
        if flags.get("labialised"):
            out += "\u02b7"
        if flags.get("ejective"):
            out += "\u02bc"
        if flags.get("long"):
            out += "\u02d0"
        if ipa_tone_style == "chao" and tone_code is not None:
            out += TONE_TO_CHAO[tone_code]
        if flags.get("downstep"):
            out += _DOWNSTEP_CHAR
        return out

    @staticmethod
    def compose_phone(base: str, flags: dict[str, bool], stress: str = "") -> str:
        """Reassemble base IPA symbol + suprasegmentals in canonical order."""
        prefix = "\u02c8" if flags.get("stress") else (stress if stress == "\u02cc" else "")
        out = prefix + base
        if flags.get("nasalised"):
            out += "\u0303"
        if flags.get("devoiced"):
            out += "\u0325"
        if flags.get("sg") and base not in {"h", "ɦ"}:
            # Aspirated stops retain ʰ only if not already handled by base segment
            pass
        if flags.get("palatalised"):
            out += "\u02b2"
        if flags.get("labialised"):
            out += "\u02b7"
        if flags.get("ejective"):
            out += "\u02bc"
        if flags.get("long"):
            out += "\u02d0"
        for code in CANONICAL_TONES:
            if flags.get(TONE_TO_FEATURE[code]):
                out += TONE_TO_CHAO[code]
                break
        if flags.get("downstep"):
            out += _DOWNSTEP_CHAR
        return out

    def get_features(self, phone: str) -> dict[str, bool]:
        """Return full boolean feature vector for an IPA phone."""
        base, flags, _ = self.split_phone(phone)
        # Strip explicit aspirated ʰ if tracked separately
        has_aspirated = "\u02b0" in phone
        if base.endswith("\u02b0"):
            base = base[:-1]
            has_aspirated = True

        base_entry = self._table.get(base)
        if base_entry is None and base == "g":
            base_entry = self._table.get("ɡ")
        if base_entry is None:
            # Fallback heuristic for unknown symbols
            feats = {k: False for k in self._all_feature_keys}
        else:
            feats = {k: bool(v) for k, v in base_entry.items() if k != "rank"}
        feats["long"] = flags["long"]
        feats["nasalised"] = flags["nasalised"]
        feats["palatalised"] = flags["palatalised"]
        feats["labialised"] = flags["labialised"]
        feats["ejective"] = flags["ejective"]
        feats["stress"] = flags["stress"]
        feats["tone"] = flags["tone"]
        feats["downstep"] = flags["downstep"]
        for tk in _TONE_FEATURE_KEYS:
            feats[tk] = flags[tk]
        if has_aspirated:
            feats["sg"] = True
        if flags["devoiced"]:
            feats["voi"] = False
        return feats

    def matches(self, phone: str, specs: dict[str, bool]) -> bool:
        """Return True if phone satisfies all [+feat]/[-feat] specifications."""
        feats = self.get_features(phone)
        for raw_key, expected in specs.items():
            key = self.normalise_feature_name(raw_key)
            if feats.get(key, False) != expected:
                return False
        return True

    def apply_features(self, phone: str, mutations: dict[str, bool]) -> str:
        """Apply feature mutations to a phone, returning the closest canonical IPA phone."""
        base, flags, stress = self.split_phone(phone)
        had_h = "\u02b0" in phone
        if base.endswith("\u02b0"):
            base = base[:-1]
            had_h = True

        norm_muts = {self.normalise_feature_name(k): v for k, v in mutations.items()}
        current = self.get_features(phone)

        target_flags = dict(flags)
        for mod_key in ("long", "nasalised", "palatalised", "labialised", "ejective", "stress", "downstep"):
            if mod_key in norm_muts:
                target_flags[mod_key] = norm_muts[mod_key]
        if "tone" in norm_muts and not norm_muts["tone"]:
            target_flags["tone"] = False
            for tk in _TONE_FEATURE_KEYS:
                target_flags[tk] = False
        for tk in _TONE_FEATURE_KEYS:
            if tk in norm_muts:
                if norm_muts[tk]:
                    for other_tk in _TONE_FEATURE_KEYS:
                        target_flags[other_tk] = False
                    target_flags[tk] = True
                    target_flags["tone"] = True
                else:
                    target_flags[tk] = False
                    target_flags["tone"] = any(target_flags.get(x) for x in _TONE_FEATURE_KEYS)
        target_stress = "\u02c8" if target_flags["stress"] else ("" if "stress" in norm_muts else stress)

        # Handle aspiration (ʰ) directly when sg is mutated or cleared
        target_h = had_h
        if "sg" in norm_muts:
            target_h = norm_muts["sg"]
            # If stopping aspiration on a consonant like bʰ -> b, keep stop/voiced features
            if not target_h and base in self._table and base not in {"h", "ɦ"}:
                if len(norm_muts) == 1:
                    return self.compose_phone(base, target_flags, target_stress)

        # If only suprasegmentals (or positional-only conditions) changed, return immediately
        _supra_and_pos = {
            "long",
            "nasalised",
            "palatalised",
            "labialised",
            "ejective",
            "stress",
            "tone",
            "downstep",
            "onset",
            "coda",
            "nucleus",
            "open",
            "closed",
        } | _TONE_FEATURE_KEYS
        non_supra = {
            k: v for k, v in norm_muts.items() if k not in _supra_and_pos
        }
        if not non_supra or (set(non_supra.keys()) == {"sg"} and not non_supra["sg"] and had_h):
            out = self.compose_phone(base, target_flags, target_stress)
            if target_h and base not in {"h", "ɦ"}:
                out = out.replace(base, base + "\u02b0", 1)
            return out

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

        # Score all candidate base segments
        best_seg = base
        best_score: tuple[int, int, int] = (10_000, 10_000, 10_000)

        for seg, seg_data in self._table.items():
            # Require syllabicity match unless explicitly mutated
            if "syl" not in non_supra and bool(seg_data["syl"]) != bool(current.get("syl")):
                continue
            # Hard-check all explicitly mutated features
            hard_mismatches = sum(
                1 for fk, fv in non_supra.items() if bool(seg_data.get(fk, False)) != fv
            )
            # Soft-check preserved features
            ignore_soft = {
                "long",
                "nasalised",
                "palatalised",
                "labialised",
                "ejective",
                "stress",
                "devoiced",
                "tone",
                "downstep",
            } | _TONE_FEATURE_KEYS
            if any(k in non_supra for k in ("fricative", "cont", "stop", "affricate")):
                ignore_soft.add("strid")
            soft_mismatches = sum(
                1
                for fk, fv in desired.items()
                if fk not in ignore_soft and bool(seg_data.get(fk, False)) != fv
            )
            rank = int(seg_data.get("rank", 5))
            score = (hard_mismatches, soft_mismatches, rank)
            if score < best_score:
                best_score = score
                best_seg = seg

        if best_seg == "ɡ" and base == "g":
            best_seg = "g"
        out = self.compose_phone(best_seg, target_flags, target_stress)
        if target_h and best_seg not in {"h", "ɦ"}:
            out = out.replace(best_seg, best_seg + "\u02b0", 1)
        return out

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
            src_feats = self.get_features(clean)
            best = inventory[0]
            best_dist = 10_000
            for cand in inventory:
                c_feats = self.get_features(cand)
                if c_feats["syl"] != src_feats["syl"]:
                    continue
                dist = sum(1 for k, v in src_feats.items() if c_feats.get(k, False) != v)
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
    vowel_harmony: Literal["none", "front_back", "rounding"] = "none"
    min_syllables: int = 1
    max_syllables: int = 3
    phoneme_weights: dict[str, float] = Field(default_factory=dict)
    morph_type: Literal["isolating", "agglutinative", "fusional"] = "agglutinative"
    compound_synthesis: Literal["auto", "suggest_only", "off"] = "auto"
    sound_symbolism: bool = True
    kinship_universals: bool = True


class PhonologyConfig(BaseModel):
    """Phonological inventory, stress rule, phonotactics, and adaptive orthography mapping."""

    vowels: list[str] = Field(default_factory=lambda: ["a", "e", "i", "o", "u"])
    consonants: list[str] = Field(
        default_factory=lambda: ["p", "b", "t", "d", "k", "g", "m", "n", "s", "r", "l", "w", "j", "h"]
    )
    stress_rule: StressRule = "penultimate"
    prosody: ProsodyConfig = Field(default_factory=ProsodyConfig)
    loan_normalisation: WordNormalisationConfig = Field(default_factory=WordNormalisationConfig)
    compound_normalisation: WordNormalisationConfig = Field(default_factory=WordNormalisationConfig)
    orthography_rules: list[OrthographyRule] = Field(default_factory=list)
    orthography_mode: OrthographyMode = "romanisation"
    orthography_style: OrthographyStyle = "readable"
    capitalisation: CapitalisationPolicy = "sentence_and_proper"
    capitalise_pronouns: PronounCapitalisation = "none"
    capitalise_after_prefix: bool = False
    phonotactics: PhonotacticsProfile = Field(default_factory=PhonotacticsProfile)
    word_gen: WordGenConfig | None = None
    orthography_adopted_at: str | None = None

    _resolved_ortho_cache: tuple[Any, Any] | None = PrivateAttr(default=None)

    def _ortho_cache_key(self) -> tuple[Any, ...]:
        return (
            tuple(self.vowels),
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
                # Inspect combining marks immediately attached to this vowel base
                j = i + 1
                has_conflict = False
                while j < len(chars) and unicodedata.combining(chars[j]) > 0:
                    if chars[j] in _TOP_PROSODY_CONFLICTS:
                        has_conflict = True
                        break
                    j += 1
                if has_conflict:
                    return unicodedata.normalize("NFC", chunk)
                chars.insert(j, mark)
                return unicodedata.normalize("NFC", "".join(chars))
        return unicodedata.normalize("NFC", chunk)

    def format_ipa(self, phones: list[str], accent: str | None = None) -> str:
        """Format a phone sequence into display IPA respecting prosody tone & accent styles."""
        formatted = [_ENGINE.format_phone_ipa(p, self.prosody.ipa_tone_style) for p in phones]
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
                    prefix = "\u02c8" if accent == (self.prosody.accent_classes[0] if self.prosody.accent_classes else "1") else "\u02c8\u0302"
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
                for p_idx, p in enumerate(phones):
                    t_code = _ENGINE.extract_tone(p)
                    if t_code is None:
                        continue
                    c_idx = _phone_to_chunk_idx(p_idx)
                    if c_idx is not None:
                        chunks[c_idx] = self._add_vowel_diacritic(
                            chunks[c_idx], TONE_TO_DIACRITIC[t_code]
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

    def orthography_to_ipa_candidates(self, surface: str) -> list[list[str]]:
        """Invert active adaptive mapping + explicit rules to reconstruct candidate IPA sequences."""
        unicase = self.capitalisation == "none"
        norm_fn = (lambda s: unicodedata.normalize("NFC", s)) if unicase else (lambda s: unicodedata.normalize("NFC", s).lower())
        word = norm_fn(surface).strip()
        if not word:
            return []
        resolved = self.resolve_orthography()
        eff_prosody = self.prosody.effective_orthography_marking()
        strip_prosody_diac = eff_prosody == "diacritics" and self.prosody.system != "stress"

        # Lowest priority: static generic fallback for unseen letters
        g_map: dict[str, list[str]] = {}
        for grapheme, ipa in _DEFAULT_ORTHO_TO_IPA:
            g_map[norm_fn(grapheme)] = [ipa]

        # Mid priority: adaptive resolved phoneme_map (shortest base phone wins on intentional ties)
        for ipa_seg, graph in sorted(
            resolved.phoneme_map.items(),
            key=lambda kv: (len(kv[0]), kv[0]),
            reverse=True,
        ):
            if graph:
                g_key = norm_fn(graph)
                g_map[g_key] = [ipa_seg]

        # Highest priority: explicit unconditional orthography_rules (last rule doesn't clobber earlier rule
        # because sorted order inserts most specific / rule_order[0] last or preserves first)
        for rule in reversed(self.orthography_rules):
            if rule.grapheme and rule.left_env is None and rule.right_env is None:
                g_key = norm_fn(rule.grapheme)
                g_map[g_key] = list(rule.ipa_pattern)

        keys = sorted(g_map.keys(), key=len, reverse=True)
        phones: list[str] = []
        i = 0
        while i < len(word):
            hit = False
            for k in keys:
                if word.startswith(k, i):
                    phones.extend(g_map[k])
                    i += len(k)
                    hit = True
                    break
            if not hit:
                ch = word[i]
                if strip_prosody_diac:
                    nfd_ch = unicodedata.normalize("NFD", ch)
                    base_parts = [c for c in nfd_ch if c not in _TONE_DIACRITIC_CHARS]
                    tone_parts = [c for c in nfd_ch if c in _TONE_DIACRITIC_CHARS]
                    if tone_parts and base_parts:
                        stripped = norm_fn("".join(base_parts))
                        mapped = list(g_map.get(stripped, [stripped] if stripped.isalpha() else []))
                        if mapped and self.prosody.system == "tone":
                            t_code = DIACRITIC_TO_TONE.get(tone_parts[-1])
                            if t_code is not None:
                                mapped[-1] = mapped[-1] + TONE_TO_CHAO[t_code]
                        elif mapped and self.prosody.system == "pitch_drop" and "\u0301" in tone_parts:
                            mapped[-1] = mapped[-1] + _DOWNSTEP_CHAR
                        phones.extend(mapped)
                        i += 1
                        continue
                if ch.isalpha():
                    phones.append("g" if ch == "g" else ch)
                elif unicodedata.combining(ch) == 0 and ch in g_map:
                    phones.extend(g_map[ch])
                i += 1
        return [phones] if phones else []

    @staticmethod
    def _strip_suprasegmental_for_ortho(phone: str) -> str:
        base, flags, _ = _ENGINE.split_phone(phone)
        has_h = "\u02b0" in phone
        base_clean = base.rstrip("\u02b0")
        out = base_clean
        if has_h and base_clean not in {"h", "ɦ"}:
            out += "\u02b0"
        if flags.get("nasalised"):
            out += "\u0303"
        if flags.get("long"):
            out += "\u02d0"
        if flags.get("palatalised"):
            out += "\u02b2"
        if flags.get("labialised"):
            out += "\u02b7"
        if flags.get("ejective"):
            out += "\u02bc"
        return out
