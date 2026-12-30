"""Structured IPA Segment AST and single canonical modifier ordering."""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

# ── Unicode Constants ──────────────────────────────────────────────────────────

TIE_BARS: frozenset[str] = frozenset({"\u0361", "\u035c", "\u0362"})  # ͡  ͜  ͢
DOUBLE_BAR_CHAR = "\u2016"  # ‖ major prosodic phrase boundary
STRESS_MARKS: dict[str, Literal["primary", "secondary"]] = {
    "\u02c8": "primary",    # ˈ
    "\u02cc": "secondary",  # ˌ
}
STRESS_TO_CHAR: dict[str, str] = {"primary": "\u02c8", "secondary": "\u02cc"}
DOWNSTEP_CHAR = "\ua71c"  # ꜜ
UPSTEP_CHAR = "\ua71b"  # ꜛ
GLOBAL_RISE_CHAR = "\u2197"  # ↗
GLOBAL_FALL_CHAR = "\u2198"  # ↘

SUPERSCRIPT_ACCENT_DIGITS: dict[str, str] = {
    "0": "⁰", "1": "¹", "2": "²", "3": "³", "4": "⁴",
    "5": "⁵", "6": "⁶", "7": "⁷", "8": "⁸", "9": "⁹",
}
SUPERSCRIPT_ACCENT_CHARS: frozenset[str] = frozenset(SUPERSCRIPT_ACCENT_DIGITS.values())

# Pre-gesture superscripts (prenasalised / pre-stopped / pre-voiced)
PRE_GESTURE_CHARS: frozenset[str] = frozenset({
    "\u1d50",  # ᵐ
    "\u207f",  # ⁿ
    "\u1dac",  # ᶬ
    "\u1daf",  # ᶯ
    "\u1dae",  # ᶮ
    "\u1d51",  # ᵑ
    "\u1db0",  # ᶰ
    "\u1d56",  # ᵖ
    "\u1d57",  # ᵗ
    "\u1d9c",  # ᶜ
    "\u1d4f",  # ᵏ
    "\u1d47",  # ᵇ
    "\u1d48",  # ᵈ
    "\u1d4d",  # ᵍ
})

# Trailing contour release superscripts (post-consonant releases)
RELEASE_MOD_CHARS: frozenset[str] = frozenset({
    "\u02e1",  # ˡ lateral release
    "\u207f",  # ⁿ nasal release
    "\u02e2",  # ˢ sibilant release
    "\u02e3",  # ˣ velar fricative release
    "\u1dbf",  # ᶿ dental fricative release
    "\u1da0",  # ᶠ labiodental fricative release
    "\u02b1",  # ʱ breathy release
    "\u02c0",  # ˀ glottalised release
})

# Descender consonants that take above-base alternates for voiceless (U+030A) & syllabic (U+030D)
DESCENDER_BASES: frozenset[str] = frozenset({
    "\u0261", "g", "ŋ", "ɲ", "ɳ", "ɭ", "ʎ", "ɟ", "j", "ɽ", "ɾ", "q", "p", "y",
})

# ── Canonical Tone Tables (LHL = peaking/rising-falling, HLH = dipping/falling-rising) ──

CANONICAL_TONES: tuple[str, ...] = ("H", "HM", "M", "LM", "L", "LH", "HL", "LHL", "HLH")

TONE_TO_CHAO: dict[str, str] = {
    "H": "˥",
    "HM": "˦",
    "M": "˧",
    "LM": "˨",
    "L": "˩",
    "LH": "˧˥",
    "HL": "˥˩",
    "LHL": "˧˦˧",
    "HLH": "˨˩˦",
}

CHAO_CHARS: frozenset[str] = frozenset("\u02e5\u02e6\u02e7\u02e8\u02e9")  # ˥ ˦ ˧ ˨ ˩

CHAO_TO_TONE: dict[str, str] = {
    "˥": "H",
    "˦": "HM",
    "˧": "M",
    "˨": "LM",
    "˩": "L",
    "˧˥": "LH",
    "˨˦": "LH",
    "˩˥": "LH",
    "˩˧": "LH",
    "˥˩": "HL",
    "˥˧": "HL",
    "˦˨": "HL",
    "˧˩": "HL",
    "˧˦˧": "LHL",
    "˧˥˧": "LHL",
    "˨˦˨": "LHL",
    "˩˥˩": "LHL",
    "˨˩˦": "HLH",
    "˧˩˥": "HLH",
    "˦˨˦": "HLH",
    "˥˩˥": "HLH",
}
_CHAO_SEQ_ORDER: tuple[str, ...] = tuple(sorted(CHAO_TO_TONE.keys(), key=len, reverse=True))

# U+0306 (breve) is strictly Extra-Short (never LHL); U+0307 (dot above) is NOT a tone mark.
TONE_TO_DIACRITIC: dict[str, str] = {
    "H": "\u0301",    # acute
    "HM": "\u0301",   # fallback acute when 3-level mode
    "M": "\u0304",    # macron
    "LM": "\u0300",   # fallback grave when 3-level mode
    "L": "\u0300",    # grave
    "LH": "\u030c",   # caron
    "HL": "\u0302",   # circumflex
    "LHL": "\u1dc8",  # combining grave-acute-grave / rising-falling (peaking)
    "HLH": "\u1dc9",  # combining acute-grave-acute / falling-rising (dipping)
}
EXTENDED_TONE_TO_DIACRITIC: dict[str, str] = {
    "H": "\u030b",    # double acute (extra-high 5)
    "HM": "\u0301",   # acute (high 4)
    "M": "\u0304",    # macron (mid 3)
    "LM": "\u0300",   # grave (low 2)
    "L": "\u030f",    # double grave (extra-low 1)
    "LH": "\u030c",   # caron
    "HL": "\u0302",   # circumflex
    "LHL": "\u1dc8",  # peaking
    "HLH": "\u1dc9",  # dipping
}
DIACRITIC_TO_TONE: dict[str, str] = {
    "\u030b": "H",
    "\u0301": "H",
    "\u0304": "M",
    "\u0300": "L",
    "\u030f": "L",
    "\u030c": "LH",
    "\u0302": "HL",
    "\u1dc8": "LHL",
    "\u1dc9": "HLH",
}
EXTENDED_DIACRITIC_TO_TONE: dict[str, str] = {v: k for k, v in EXTENDED_TONE_TO_DIACRITIC.items()}
TONE_DIACRITIC_CHARS: frozenset[str] = frozenset(DIACRITIC_TO_TONE.keys())

TONE_TO_FEATURE: dict[str, str] = {
    "H": "high_tone",
    "HM": "high_mid_tone",
    "M": "mid_tone",
    "LM": "low_mid_tone",
    "L": "low_tone",
    "LH": "rising_tone",
    "HL": "falling_tone",
    "LHL": "peaking_tone",
    "HLH": "dipping_tone",
}
FEATURE_TO_TONE: dict[str, str] = {v: k for k, v in TONE_TO_FEATURE.items()}
TONE_FEATURE_KEYS: frozenset[str] = frozenset(TONE_TO_FEATURE.values())

# ── All 31 Official IPA 2020 Diacritics (+ descender alternates) ────────────────

# Combining segmental diacritics -> canonical feature/modifier name
COMBINING_DIACRITIC_TO_MOD: dict[str, str] = {
    "\u0325": "devoiced",           # ring below
    "\u030a": "devoiced",           # ring above (descender alt)
    "\u032c": "voiced",             # caron below
    "\u0339": "more_rounded",       # right half ring below
    "\u031c": "less_rounded",       # left half ring below
    "\u031f": "advanced",           # plus below
    "\u0320": "retracted",          # minus below
    "\u0308": "centralised",        # diaeresis
    "\u033d": "mid_centralised",    # x above
    "\u0329": "syllabic",           # vertical line below
    "\u030d": "syllabic",           # vertical line above (descender alt)
    "\u032f": "non_syllabic",       # inverted breve below
    "\u0311": "non_syllabic",       # inverted breve above (descender alt)
    "\u0324": "breathy",            # diaeresis below
    "\u0330": "creaky",             # tilde below
    "\u033c": "linguolabial",       # seagull below
    "\u0334": "velar_pharyngeal_overlay",  # tilde overlay
    "\u031d": "raised",             # up tack below
    "\u031e": "lowered",            # down tack below
    "\u0318": "atr",                # left tack below
    "\u0319": "rtr",                # right tack below
    "\u032a": "dental",             # bridge below
    "\u033a": "apical",             # inverted bridge below
    "\u033b": "laminal",            # square below
    "\u0303": "nasalised",          # tilde above
    "\u031a": "unreleased",         # left angle above
    # ExtIPA 2015 + ICPLA 2024/2025 diacritics (legacy U+034B -> U+033E, U+034C -> U+10790)
    "\u0346": "dentolabial",        # bridge above (dentolabial; combined with U+032A = bidental)
    "\u0347": "alveolar_ext",       # equals sign below (alveolar)
    "\u0348": "fortis",             # double vertical line below (strong articulation)
    "\u0349": "lenis",              # left angle below (weak articulation)
    "\u034a": "denasal",            # not tilde above
    "\u033e": "nasal_escape",       # vertical tilde above (canonical 2025 fricative nasal escape)
    "\u034b": "nasal_escape",       # legacy 2015 homothetic above -> emitted as U+033E
    "\u034c": "velopharyngeal_friction",  # legacy 2015 almost equal above -> emitted as U+10790
    "\u034d": "labial_spreading",   # left right arrow below
    "\u034e": "whistled",           # upwards arrow below
    "\u0353": "derhoticised",       # x below
    "\u0354": "lateral_offset_left",   # left arrowhead below
    "\u0355": "lateral_offset_right",  # right arrowhead below
    "\u1ac1": "partial_voicing_init",    # combining left parenthesis above-left
    "\u1ac2": "partial_voicing_final",   # combining right parenthesis above-right
    "\u1ac3": "partial_devoicing_init",  # combining left parenthesis below-left
    "\u1ac4": "partial_devoicing_final", # combining right parenthesis below-right
}

# Spacing segmental modifiers -> canonical name
SPACING_MOD_TO_NAME: dict[str, str] = {
    "\u02de": "rhoticised",         # ˞
    "\u02b2": "palatalised",        # ʲ
    "\u02b7": "labialised",         # ʷ
    "\u02e0": "velarised",          # ˠ
    "\u02e4": "pharyngealised",     # ˤ
    "\u02b0": "sg",                 # ʰ (aspirated)
    "\u02bc": "ejective",           # ʼ
    "\U00010790": "velopharyngeal_friction",  # 𐞐 canonical 2025 velopharyngeal friction
    "\u02ec": "pre_voiced",         # ˬ
    "\u02ed": "unaspirated",        # ˭
    "\u2193": "ingressive",         # ↓
    "\u2191": "egressive",          # ↑
}

# Single canonical CCC-respecting emission order for combining segmental diacritics
_OVERLAY_MOD_ORDER: tuple[tuple[str, str], ...] = (
    ("velar_pharyngeal_overlay", "\u0334"),
)
_BELOW_MOD_ORDER: tuple[tuple[str, str], ...] = (
    ("devoiced", "\u0325"),
    ("voiced", "\u032c"),
    ("more_rounded", "\u0339"),
    ("less_rounded", "\u031c"),
    ("advanced", "\u031f"),
    ("retracted", "\u0320"),
    ("syllabic", "\u0329"),
    ("non_syllabic", "\u032f"),
    ("breathy", "\u0324"),
    ("creaky", "\u0330"),
    ("linguolabial", "\u033c"),
    ("raised", "\u031d"),
    ("lowered", "\u031e"),
    ("atr", "\u0318"),
    ("rtr", "\u0319"),
    ("dental", "\u032a"),
    ("apical", "\u033a"),
    ("laminal", "\u033b"),
    ("alveolar_ext", "\u0347"),
    ("fortis", "\u0348"),
    ("lenis", "\u0349"),
    ("labial_spreading", "\u034d"),
    ("whistled", "\u034e"),
    ("derhoticised", "\u0353"),
    ("lateral_offset_left", "\u0354"),
    ("lateral_offset_right", "\u0355"),
)
_ABOVE_MOD_ORDER: tuple[tuple[str, str], ...] = (
    ("nasalised", "\u0303"),
    ("centralised", "\u0308"),
    ("mid_centralised", "\u033d"),
    ("dentolabial", "\u0346"),
    ("denasal", "\u034a"),
    ("nasal_escape", "\u033e"),
    ("partial_voicing_init", "\u1ac1"),
    ("partial_voicing_final", "\u1ac2"),
    ("partial_devoicing_init", "\u1ac3"),
    ("partial_devoicing_final", "\u1ac4"),
)
_TOP_RIGHT_MOD_ORDER: tuple[tuple[str, str], ...] = (
    ("unreleased", "\u031a"),
)

# Single canonical emission order for spacing secondary/laryngeal modifiers
_SPACING_MOD_ORDER: tuple[tuple[str, str], ...] = (
    ("rhoticised", "\u02de"),
    ("palatalised", "\u02b2"),
    ("labialised", "\u02b7"),
    ("velarised", "\u02e0"),
    ("pharyngealised", "\u02e4"),
    ("sg", "\u02b0"),
    # release_mods emitted right here (between ʰ and ʼ)
    ("ejective", "\u02bc"),
    ("velopharyngeal_friction", "\U00010790"),
    ("pre_voiced", "\u02ec"),
    ("unaspirated", "\u02ed"),
    ("ingressive", "\u2193"),
    ("egressive", "\u2191"),
)

LENGTH_CHARS: frozenset[str] = frozenset({"\u02d0", "\u02d1", "\u0306"})  # ː ˑ ◌̆
LengthKind = Literal["", "extra_short", "half_long", "long", "overlong"]
LENGTH_TO_STR: dict[str, str] = {
    "": "",
    "extra_short": "",  # emitted in above-base combining slot as U+0306
    "half_long": "\u02d1",
    "long": "\u02d0",
    "overlong": "\u02d0\u02d0",
}

# Tone-bearing bases: vowels + syllabic/sonorant nasals & liquids (NOT obstruents like č, ś)
_TONE_BEARING_SONORANTS: frozenset[str] = frozenset({
    "m", "ɱ", "n", "ɳ", "ɲ", "ŋ", "ɴ",
    "l", "ɭ", "ʎ", "ʟ",
    "r", "ɹ", "ɾ", "ɽ", "ɻ", "ʀ", "ʁ", "ʙ", "ɺ",
})
_DEFAULT_VOWEL_BASES: frozenset[str] = frozenset({
    "a", "e", "i", "o", "u", "y",
    "ɪ", "ʏ", "ʊ", "ø", "ɘ", "ɵ", "ɤ", "ə", "ɛ", "œ", "ɜ", "ɞ",
    "ʌ", "ɔ", "æ", "ɐ", "ɶ", "ɑ", "ɒ", "ɨ", "ʉ", "ɯ", "ɚ", "ɝ",
    "ɿ", "ʅ", "ʮ", "ʯ", "ɷ", "ɩ",
})

# Consonantal/segmental modifier names (used for strict matching on literals & orthography)
SEGMENTAL_MODIFIER_NAMES: frozenset[str] = frozenset(
    set(COMBINING_DIACRITIC_TO_MOD.values()) | set(SPACING_MOD_TO_NAME.values())
)

# All characters that belong to a phone's trailing modifier cluster
ALL_TRAILING_MOD_CHARS: frozenset[str] = (
    frozenset(COMBINING_DIACRITIC_TO_MOD.keys())
    | frozenset(SPACING_MOD_TO_NAME.keys())
    | RELEASE_MOD_CHARS
    | LENGTH_CHARS
    | CHAO_CHARS
    | TONE_DIACRITIC_CHARS
    | {DOWNSTEP_CHAR, UPSTEP_CHAR}
)


def normalise_ipa_symbol(text: str) -> str:
    """Normalise legacy ASCII 'g' (U+0067) to Official IPA script 'ɡ' (U+0261)."""
    if not text or "g" not in text:
        return text
    return text.replace("g", "\u0261")


def is_descender_base(base: str) -> bool:
    """Return True if *base* descends below the baseline (uses above-base alternates)."""
    return any(ch in DESCENDER_BASES for ch in base)


def is_tone_bearing_base(base: str, extra_vowels: frozenset[str] = frozenset(), syllabic: bool = False) -> bool:
    """Return True if *base* can legitimately carry a combining tone diacritic."""
    if syllabic:
        return True
    if base in _DEFAULT_VOWEL_BASES or base in extra_vowels:
        return True
    if base in _TONE_BEARING_SONORANTS:
        return True
    return False


@dataclass(frozen=True)
class Segment:
    """Immutable structured AST representing one canonical IPA phone/segment."""

    parts: tuple[str, ...]
    part_diacritics: tuple[tuple[str, ...], ...] = ()
    tie: str = ""
    pre_gesture: str = ""
    offglide: str = ""
    modifiers: frozenset[str] = frozenset()
    release_mods: tuple[str, ...] = ()
    length: LengthKind = ""
    tone: str | None = None
    downstep: bool = False
    upstep: bool = False
    stress: Literal["", "primary", "secondary"] = ""
    raw_extra_diacritics: tuple[str, ...] = ()

    @property
    def is_diphthong(self) -> bool:
        """True if this segment represents a monophonemic diphthong (a͡ɪ, aɪ̯, or declared aɪ)."""
        if self.offglide:
            return True
        if len(self.parts) == 2:
            return (
                self.parts[0] in _DEFAULT_VOWEL_BASES
                and self.parts[1] in _DEFAULT_VOWEL_BASES
            )
        return False

    @property
    def base_str(self) -> str:
        """Base segment string (parts joined by tie, without modifiers/prosody)."""
        if not self.parts:
            return ""
        if len(self.parts) == 1:
            return self.parts[0]
        return self.tie.join(self.parts) if self.tie else "".join(self.parts)

    @property
    def feature_lookup_key(self) -> str:
        """Key used to query ``ipa_features.json`` (primary vowel for diphthongs)."""
        if not self.parts:
            return ""
        if self.is_diphthong:
            return self.parts[0]
        key = self.base_str
        return normalise_ipa_symbol(key)

    def has_modifier(self, name: str) -> bool:
        return name in self.modifiers

    def with_updates(
        self,
        *,
        parts: tuple[str, ...] | None = None,
        part_diacritics: tuple[tuple[str, ...], ...] | None = None,
        tie: str | None = None,
        pre_gesture: str | None = None,
        offglide: str | None = None,
        modifiers: frozenset[str] | None = None,
        release_mods: tuple[str, ...] | None = None,
        length: LengthKind | None = None,
        tone: str | None | object = ...,
        downstep: bool | None = None,
        upstep: bool | None = None,
        stress: Literal["", "primary", "secondary"] | None = None,
        raw_extra_diacritics: tuple[str, ...] | None = None,
    ) -> Segment:
        return Segment(
            parts=self.parts if parts is None else parts,
            part_diacritics=self.part_diacritics if part_diacritics is None else part_diacritics,
            tie=self.tie if tie is None else tie,
            pre_gesture=self.pre_gesture if pre_gesture is None else pre_gesture,
            offglide=self.offglide if offglide is None else offglide,
            modifiers=self.modifiers if modifiers is None else modifiers,
            release_mods=self.release_mods if release_mods is None else release_mods,
            length=self.length if length is None else length,
            tone=self.tone if tone is ... else tone,  # type: ignore[arg-type]
            downstep=self.downstep if downstep is None else downstep,
            upstep=self.upstep if upstep is None else upstep,
            stress=self.stress if stress is None else stress,
            raw_extra_diacritics=(
                self.raw_extra_diacritics if raw_extra_diacritics is None else raw_extra_diacritics
            ),
        )

    def canonical_str(
        self,
        ipa_tone_style: Literal["chao", "diacritics"] = "chao",
        include_prosody: bool = True,
        extended_tone_levels: bool = False,
    ) -> str:
        """Emit the ONE canonical IPA string representation for this Segment."""
        return _canonical_str_cached(self, ipa_tone_style, include_prosody, extended_tone_levels)

    def _canonical_str_uncached(
        self,
        ipa_tone_style: Literal["chao", "diacritics"] = "chao",
        include_prosody: bool = True,
        extended_tone_levels: bool = False,
    ) -> str:
        out: list[str] = []
        if include_prosody and self.stress:
            out.append(STRESS_TO_CHAR[self.stress])
        if self.pre_gesture:
            out.append(self.pre_gesture)

        # Base parts with per-part combining diacritics & tie bar
        if self.parts:
            if len(self.parts) == 1:
                p0 = normalise_ipa_symbol(self.parts[0])
                p0_d = self.part_diacritics[0] if self.part_diacritics else ()
                out.append(p0 + "".join(p0_d))
            else:
                # Re-attach per-part diacritics cleanly around tie bar
                joined_parts: list[str] = []
                for idx, part in enumerate(self.parts):
                    norm_p = normalise_ipa_symbol(part)
                    pd = self.part_diacritics[idx] if idx < len(self.part_diacritics) else ()
                    joined_parts.append(norm_p + "".join(pd))
                if self.tie:
                    out.append(self.tie.join(joined_parts))
                else:
                    out.append("".join(joined_parts))

        base_for_desc = self.parts[0] if self.parts else ""
        descender = is_descender_base(base_for_desc)
        mods = self.modifiers
        # Skip combining marks already attached per-part (fixes t̪͡s̪ -> t̪͡s̪̪ double diacritic!)
        already_emitted = {
            COMBINING_DIACRITIC_TO_MOD[d]
            for pd in self.part_diacritics
            for d in pd
            if d in COMBINING_DIACRITIC_TO_MOD
        }

        # Overlay combining mark (CCC 1)
        for name, ch in _OVERLAY_MOD_ORDER:
            if name in mods and name not in already_emitted:
                out.append(ch)

        # Below-base combining marks (CCC 220) — use above alternates on descenders when canonical
        above_from_desc: list[str] = []
        for name, ch in _BELOW_MOD_ORDER:
            if name not in mods or name in already_emitted:
                continue
            if descender and name == "devoiced":
                above_from_desc.append("\u030a")
            elif descender and name == "syllabic":
                above_from_desc.append("\u030d")
            elif descender and name == "non_syllabic":
                above_from_desc.append("\u0311")
            else:
                out.append(ch)

        # Above-base combining marks (CCC 230)
        if include_prosody and ipa_tone_style == "diacritics" and self.tone is not None:
            t_map = EXTENDED_TONE_TO_DIACRITIC if extended_tone_levels else TONE_TO_DIACRITIC
            t_mark = t_map.get(self.tone)
            if t_mark is not None:
                out.append(t_mark)
        out.extend(above_from_desc)
        if self.length == "extra_short":
            out.append("\u0306")
        for name, ch in _ABOVE_MOD_ORDER:
            if name in mods and name not in already_emitted:
                out.append(ch)
        for extra in self.raw_extra_diacritics:
            out.append(extra)

        # Top-right combining mark (CCC 232)
        for name, ch in _TOP_RIGHT_MOD_ORDER:
            if name in mods:
                out.append(ch)

        # Spacing secondary/laryngeal/release modifiers in ONE canonical order:
        # ˞ -> ʲ -> ʷ -> ˠ -> ˤ -> ʰ -> release_mods -> ʼ
        for name, ch in _SPACING_MOD_ORDER:
            if name == "ejective":
                for rel in self.release_mods:
                    out.append(rel)
            if name in mods:
                out.append(ch)

        # Length marks (ː, ˑ, ːː)
        if self.length and self.length != "extra_short":
            out.append(LENGTH_TO_STR[self.length])

        # Non-tie diphthong offglide (e.g. aɪ̯)
        if self.offglide:
            out.append(self.offglide)

        # Floating prosody tail (Chao tone letters + downstep / upstep)
        if include_prosody:
            if ipa_tone_style == "chao" and self.tone is not None:
                out.append(TONE_TO_CHAO[self.tone])
            if self.downstep:
                out.append(DOWNSTEP_CHAR)
            if self.upstep:
                out.append(UPSTEP_CHAR)

        result = "".join(out)
        # Preserve decomposed order for combining tone/mod combinations cleanly when NFC would
        # alter expected IPA base symbols; NFC only when tone diacritic mode is requested.
        if include_prosody and ipa_tone_style == "diacritics" and self.tone is not None:
            return unicodedata.normalize("NFC", result)
        return result


@lru_cache(maxsize=8192)
def _canonical_str_cached(
    seg: Segment,
    ipa_tone_style: Literal["chao", "diacritics"],
    include_prosody: bool,
    extended_tone_levels: bool,
) -> str:
    return seg._canonical_str_uncached(ipa_tone_style, include_prosody, extended_tone_levels)


def _parse_chao_tone(chao_chars: list[str]) -> str | None:
    if not chao_chars:
        return None
    chao_str = "".join(chao_chars)
    for pat in _CHAO_SEQ_ORDER:
        if chao_str == pat or chao_str.endswith(pat):
            return CHAO_TO_TONE[pat]
    if chao_chars[-1] in CHAO_TO_TONE:
        return CHAO_TO_TONE[chao_chars[-1]]
    return None


@lru_cache(maxsize=4096)
def parse_segment(phone: str) -> Segment:
    """Parse a single IPA phone token into a canonical immutable :class:`Segment`."""
    if not phone:
        return Segment(parts=())

    rest = phone
    # Skip leading superscript accent digits (e.g. Swedish ¹andɛn)
    while rest and rest[0] in SUPERSCRIPT_ACCENT_CHARS:
        rest = rest[1:]

    stress: Literal["", "primary", "secondary"] = ""
    if rest and rest[0] in STRESS_MARKS:
        stress = STRESS_MARKS[rest[0]]
        rest = rest[1:]

    rest = unicodedata.normalize("NFD", rest)
    # Preserve atomic precomposed IPA base symbol 'ç' (U+00E7, voiceless palatal fricative)
    # so NFD decomposition never splits it into 'c' + combining cedilla (U+0327).
    if "c\u0327" in rest:
        rest = rest.replace("c\u0327", "\u00e7")
    rest = normalise_ipa_symbol(rest)

    if not rest:
        return Segment(parts=(), stress=stress)

    # Check leading pre-gesture superscript (e.g. ⁿd, ᵐb, ᵖm)
    pre_gesture = ""
    if len(rest) >= 2 and rest[0] in PRE_GESTURE_CHARS:
        nxt = rest[1]
        if (
            nxt not in ALL_TRAILING_MOD_CHARS
            and nxt not in TIE_BARS
            and unicodedata.combining(nxt) == 0
        ):
            pre_gesture = rest[0]
            rest = rest[1:]

    i = 0
    n = len(rest)

    # Primary base character
    part1 = rest[i]
    i += 1

    parts: list[str] = [part1]
    part_diacs: list[list[str]] = [[]]
    tie = ""
    offglide = ""
    mods: set[str] = set()
    release_mods: list[str] = []
    length: LengthKind = ""
    chao_chars: list[str] = []
    tone_diacs: list[str] = []
    extra_diacs: list[str] = []
    downstep = False
    upstep = False

    def _classify_combining(ch: str, part_idx: int) -> None:
        nonlocal length
        if ch == "\u0306":
            length = "extra_short"
        elif ch in TONE_DIACRITIC_CHARS:
            tone_diacs.append(ch)
        elif ch in COMBINING_DIACRITIC_TO_MOD:
            mods.add(COMBINING_DIACRITIC_TO_MOD[ch])
        else:
            extra_diacs.append(ch)

    # Consume combining marks attached to part1 (before any tie bar — fixes t̪͡s̪!)
    part1_pre_diacs: list[str] = []
    while i < n and unicodedata.combining(rest[i]) > 0 and rest[i] not in TIE_BARS:
        ch = rest[i]
        part1_pre_diacs.append(ch)
        i += 1

    # Check for tie bar + second base part (affricates, co-articulations, tie-barred diphthongs)
    if i < n and rest[i] in TIE_BARS and i + 1 < n:
        tie = rest[i]
        part2 = rest[i + 1]
        i += 2
        parts.append(part2)
        part_diacs.append([])
        # Only dental/below marks unique to part1 stay per-part; otherwise classify into mods
        for ch in part1_pre_diacs:
            if ch in {"\u032a", "\u033a", "\u033b", "\u0325", "\u030a"}:
                part_diacs[0].append(ch)
                if ch in COMBINING_DIACRITIC_TO_MOD:
                    mods.add(COMBINING_DIACRITIC_TO_MOD[ch])
            else:
                _classify_combining(ch, 0)
        # Consume combining marks attached to part2
        while i < n and unicodedata.combining(rest[i]) > 0 and rest[i] not in TIE_BARS:
            ch = rest[i]
            if ch in {"\u032a", "\u033a", "\u033b", "\u0325", "\u030a"}:
                part_diacs[1].append(ch)
                if ch in COMBINING_DIACRITIC_TO_MOD:
                    mods.add(COMBINING_DIACRITIC_TO_MOD[ch])
            else:
                _classify_combining(ch, 1)
            i += 1
    else:
        for ch in part1_pre_diacs:
            _classify_combining(ch, 0)

    # Consume all remaining trailing modifiers, length, offglide, Chao tones, downstep
    long_count = 0
    while i < n:
        ch = rest[i]
        if ch in SPACING_MOD_TO_NAME:
            mod_name = SPACING_MOD_TO_NAME[ch]
            # Avoid marking bare glottal fricatives h/ɦ as carrying aspiration flag
            if mod_name == "sg" and part1 in {"h", "ɦ"} and len(parts) == 1:
                i += 1
                continue
            mods.add(mod_name)
        elif ch in RELEASE_MOD_CHARS:
            if ch not in release_mods:
                release_mods.append(ch)
        elif ch == "\u02d0":
            long_count += 1
            length = "overlong" if long_count >= 2 else "long"
        elif ch == "\u02d1":
            if length == "":
                length = "half_long"
        elif ch == "\u0306":
            if length == "":
                length = "extra_short"
        elif ch == DOWNSTEP_CHAR:
            downstep = True
        elif ch == UPSTEP_CHAR:
            upstep = True
        elif ch in CHAO_CHARS:
            chao_chars.append(ch)
        elif ch in TONE_DIACRITIC_CHARS:
            tone_diacs.append(ch)
        elif ch in COMBINING_DIACRITIC_TO_MOD:
            mods.add(COMBINING_DIACRITIC_TO_MOD[ch])
        elif unicodedata.combining(ch) > 0:
            extra_diacs.append(ch)
        elif ch in _DEFAULT_VOWEL_BASES and part1 in _DEFAULT_VOWEL_BASES and not offglide:
            # Check for non-tie diphthong offglide (e.g. aɪ̯ / aɪ̑)
            j = i + 1
            glide_diacs: list[str] = []
            while j < n and rest[j] in {"\u032f", "\u0311"}:
                glide_diacs.append(rest[j])
                j += 1
            if glide_diacs:
                offglide = ch + glide_diacs[0]
                i = j
                continue
            # Non-marked extra base char — preserve as part
            parts.append(ch)
            part_diacs.append([])
        else:
            extra_diacs.append(ch)
        i += 1

    # Resolve tone vs segmental combining mark on consonants (e.g. č, ś stay non-tonal!)
    detected_tone = _parse_chao_tone(chao_chars)
    base_key = normalise_ipa_symbol(part1)
    can_carry_tone = is_tone_bearing_base(base_key, syllabic=("syllabic" in mods))
    if detected_tone is None and tone_diacs:
        if can_carry_tone:
            for td in reversed(tone_diacs):
                cand = DIACRITIC_TO_TONE.get(td)
                if cand is not None:
                    detected_tone = cand
                    break
        else:
            # Keep combining mark on non-tone-bearing consonant (e.g. č, ś) as part of base
            parts[0] = unicodedata.normalize("NFC", parts[0] + "".join(tone_diacs))
    elif detected_tone is not None and tone_diacs and not can_carry_tone:
        parts[0] = unicodedata.normalize("NFC", parts[0] + "".join(tone_diacs))

    # Do not store part_diacritics redundantly if they're already handled in `mods`
    cleaned_pdiacs: tuple[tuple[str, ...], ...] = ()
    if len(parts) > 1 and any(part_diacs):
        cleaned_pdiacs = tuple(tuple(pd) for pd in part_diacs)
        # Drop duplicated single-part combining marks from `mods` when per-part tracks them
        for pd in part_diacs:
            for d in pd:
                mname = COMBINING_DIACRITIC_TO_MOD.get(d)
                if mname and mname in mods and mname in {"dental", "apical", "laminal"}:
                    # Keep in mods for feature queries as well — canonical_str checks part_diacritics
                    pass

    return Segment(
        parts=tuple(parts),
        part_diacritics=cleaned_pdiacs,
        tie=tie,
        pre_gesture=pre_gesture,
        offglide=offglide,
        modifiers=frozenset(mods),
        release_mods=tuple(release_mods),
        length=length,
        tone=detected_tone,
        downstep=downstep,
        upstep=upstep,
        stress=stress,
        raw_extra_diacritics=tuple(extra_diacs),
    )


def segment_to_flags(seg: Segment) -> tuple[str, dict[str, bool], str]:
    """Convert a :class:`Segment` into legacy ``(base, flags, stress_char)`` tuple."""
    base, flags, stress_char = _segment_to_flags_cached(seg)
    return base, flags.copy(), stress_char


@lru_cache(maxsize=4096)
def _segment_to_flags_cached(seg: Segment) -> tuple[str, dict[str, bool], str]:
    base = seg.base_str
    # Preserve pre-gesture and offglide in base for callers expecting complete base symbol
    if seg.pre_gesture:
        base = seg.pre_gesture + base
    if seg.part_diacritics:
        joined: list[str] = []
        for idx, p in enumerate(seg.parts):
            pd = seg.part_diacritics[idx] if idx < len(seg.part_diacritics) else ()
            joined.append(p + "".join(pd))
        base = (seg.pre_gesture) + (seg.tie.join(joined) if seg.tie else "".join(joined))
    if seg.offglide:
        base = base + seg.offglide

    flags: dict[str, bool] = {
        "stress": seg.stress == "primary",
        "secondary_stress": seg.stress == "secondary",
        "long": seg.length in {"long", "overlong"},
        "overlong": seg.length == "overlong",
        "half_long": seg.length == "half_long",
        "extra_short": seg.length == "extra_short",
        "nasalised": "nasalised" in seg.modifiers,
        "palatalised": "palatalised" in seg.modifiers,
        "labialised": "labialised" in seg.modifiers,
        "velarised": "velarised" in seg.modifiers,
        "pharyngealised": "pharyngealised" in seg.modifiers,
        "sg": "sg" in seg.modifiers,
        "ejective": "ejective" in seg.modifiers,
        "devoiced": "devoiced" in seg.modifiers,
        "voiced": "voiced" in seg.modifiers,
        "breathy": "breathy" in seg.modifiers,
        "creaky": "creaky" in seg.modifiers,
        "syllabic": "syllabic" in seg.modifiers,
        "non_syllabic": "non_syllabic" in seg.modifiers,
        "dental": "dental" in seg.modifiers,
        "apical": "apical" in seg.modifiers,
        "laminal": "laminal" in seg.modifiers,
        "linguolabial": "linguolabial" in seg.modifiers,
        "atr": "atr" in seg.modifiers,
        "rtr": "rtr" in seg.modifiers,
        "raised": "raised" in seg.modifiers,
        "lowered": "lowered" in seg.modifiers,
        "advanced": "advanced" in seg.modifiers,
        "retracted": "retracted" in seg.modifiers,
        "centralised": "centralised" in seg.modifiers,
        "mid_centralised": "mid_centralised" in seg.modifiers,
        "more_rounded": "more_rounded" in seg.modifiers,
        "less_rounded": "less_rounded" in seg.modifiers,
        "rhoticised": "rhoticised" in seg.modifiers,
        "unreleased": "unreleased" in seg.modifiers,
        "velar_pharyngeal_overlay": "velar_pharyngeal_overlay" in seg.modifiers,
        **{m: (m in seg.modifiers) for m in SEGMENTAL_MODIFIER_NAMES},
        "tone": seg.tone is not None,
        "high_tone": False,
        "high_mid_tone": False,
        "mid_tone": False,
        "low_mid_tone": False,
        "low_tone": False,
        "rising_tone": False,
        "falling_tone": False,
        "dipping_tone": False,
        "peaking_tone": False,
        "downstep": seg.downstep,
        "upstep": seg.upstep,
    }
    if seg.tone is not None:
        feat_key = TONE_TO_FEATURE.get(seg.tone)
        if feat_key:
            flags[feat_key] = True
    stress_char = STRESS_TO_CHAR.get(seg.stress, "")
    return base, flags, stress_char


def flags_to_segment(base: str, flags: dict[str, bool], stress: str = "") -> Segment:
    """Build a canonical :class:`Segment` from legacy ``(base, flags, stress)`` inputs."""
    parsed_base = parse_segment(base) if base else Segment(parts=())
    mods = set(parsed_base.modifiers)
    for mod_name in SEGMENTAL_MODIFIER_NAMES:
        if mod_name in flags:
            if flags[mod_name]:
                mods.add(mod_name)
            else:
                mods.discard(mod_name)
    # Never leave sg on bare glottal fricative h/ɦ
    if parsed_base.parts and parsed_base.parts[0] in {"h", "ɦ"} and len(parsed_base.parts) == 1:
        mods.discard("sg")

    length: LengthKind = parsed_base.length
    if "long" in flags:
        if flags["long"]:
            length = "long" if length != "overlong" else "overlong"
        elif length in {"long", "overlong"}:
            length = ""
    if "overlong" in flags:
        if flags["overlong"]:
            length = "overlong"
        elif length == "overlong":
            length = ""
    if flags.get("half_long"):
        length = "half_long"
    if flags.get("extra_short"):
        length = "extra_short"

    tone: str | None = parsed_base.tone
    if "tone" in flags and not flags["tone"]:
        tone = None
    for code in CANONICAL_TONES:
        fk = TONE_TO_FEATURE[code]
        if flags.get(fk):
            tone = code
            break

    downstep = bool(flags["downstep"]) if "downstep" in flags else parsed_base.downstep
    upstep = bool(flags["upstep"]) if "upstep" in flags else parsed_base.upstep
    stress_kind: Literal["", "primary", "secondary"] = ""
    if flags.get("stress") or stress == "\u02c8":
        stress_kind = "primary"
    elif flags.get("secondary_stress") or stress == "\u02cc":
        stress_kind = "secondary"

    return parsed_base.with_updates(
        modifiers=frozenset(mods),
        length=length,
        tone=tone,
        downstep=downstep,
        upstep=upstep,
        stress=stress_kind,
    )
