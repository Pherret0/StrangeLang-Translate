"""Phonotactics-aware adaptive romanisation solver with strict collision avoidance."""

from __future__ import annotations

import unicodedata
from typing import Literal

from pydantic import BaseModel, Field

from strangelang_translate.models.phonology import (
    _DEFAULT_IPA_TO_ORTHO,
    CapitalisationPolicy,
    FeatureEngine,
    OrthographyMode,
    OrthographyRule,
    OrthographyStyle,
    PhonologyConfig,
    PhonotacticsProfile,
    get_feature_engine,
)
from strangelang_translate.models.segment import (
    flags_to_segment,
    normalise_ipa_symbol,
    parse_segment,
)


class PhonemeMappingEntry(BaseModel):
    """Single resolved phoneme-to-grapheme mapping with provenance reason."""

    ipa: str
    grapheme: str
    source: Literal[
        "custom_rule",
        "inherited_latin_script",
        "adaptive_primary",
        "adaptive_fallback",
    ]
    reason: str


class ResolvedOrthography(BaseModel):
    """Complete collision-checked phoneme->grapheme table for one PhonologyConfig."""

    mode: OrthographyMode = "romanisation"
    style: OrthographyStyle = "readable"
    phoneme_map: dict[str, str] = Field(default_factory=dict)
    entries: list[PhonemeMappingEntry] = Field(default_factory=list)
    feature_strategies: dict[str, str] = Field(default_factory=dict)
    notes: list[str] = Field(default_factory=list)


_VOWEL_ZONES: list[tuple[str, list[str]]] = [
    ("a", ["a", "ɑ", "ɐ", "æ", "ʌ"]),
    ("e", ["e", "ɛ", "ə", "ɜ", "ɘ"]),
    ("i", ["i", "ɪ", "ɨ"]),
    ("o", ["o", "ɔ", "ɒ", "ɵ", "ɤ", "ɞ"]),
    ("u", ["u", "ʊ", "ʉ", "ɯ"]),
]

_SECONDARY_VOWEL_CANDIDATES: dict[str, dict[OrthographyStyle, list[str]]] = {
    "æ": {
        "readable": ["ae", "ä", "æ", "à"],
        "diacritic_compact": ["ä", "æ", "à"],
        "ascii_only": ["ae", "ax", "aq"],
    },
    "ɑ": {
        "readable": ["â", "å", "á", "ǎ"],
        "diacritic_compact": ["â", "å", "á", "ǎ"],
        "ascii_only": ["aa", "ah", "ax"],
    },
    "ɐ": {
        "readable": ["ȧ", "ă", "â", "ǎ"],
        "diacritic_compact": ["ȧ", "ă", "ǎ"],
        "ascii_only": ["ah", "au", "ax"],
    },
    "ʌ": {
        "readable": ["ă", "â", "ŭ", "ȧ"],
        "diacritic_compact": ["ă", "â", "ȧ"],
        "ascii_only": ["uh", "ah", "aq"],
    },
    "ɛ": {
        "readable": ["è", "ê", "ė", "ĕ"],
        "diacritic_compact": ["è", "ê", "ĕ"],
        "ascii_only": ["eh", "ex", "eq"],
    },
    "ə": {
        "readable": ["ë", "ă", "ė", "ĕ"],
        "diacritic_compact": ["ë", "ė", "ĕ"],
        "ascii_only": ["eh", "uh", "ex"],
    },
    "ɜ": {
        "readable": ["ê", "ë", "ė", "ě"],
        "diacritic_compact": ["ê", "ė", "ě"],
        "ascii_only": ["eu", "eh", "eq"],
    },
    "ɘ": {
        "readable": ["ė", "ë", "ê", "ę"],
        "diacritic_compact": ["ė", "ë", "ę"],
        "ascii_only": ["eh", "eu", "eq"],
    },
    "ɪ": {
        "readable": ["ì", "ĭ", "î", "ǐ"],
        "diacritic_compact": ["ì", "ĭ", "ǐ"],
        "ascii_only": ["ih", "ix", "iq"],
    },
    "ɨ": {
        "readable": ["y", "ï", "î", "ĭ"],
        "diacritic_compact": ["ï", "î", "ĭ"],
        "ascii_only": ["y", "ih", "ix"],
    },
    "ɔ": {
        "readable": ["ò", "å", "ô", "ŏ"],
        "diacritic_compact": ["ò", "ô", "ŏ"],
        "ascii_only": ["oh", "aw", "ox"],
    },
    "ɒ": {
        "readable": ["ò", "å", "ô", "ǒ"],
        "diacritic_compact": ["å", "ò", "ô", "ǒ"],
        "ascii_only": ["aw", "oh", "oq"],
    },
    "ʊ": {
        "readable": ["ù", "ŭ", "û", "ǔ"],
        "diacritic_compact": ["ù", "ŭ", "ǔ"],
        "ascii_only": ["uh", "ux", "uq"],
    },
    "ʉ": {
        "readable": ["ü", "ů", "û", "ú"],
        "diacritic_compact": ["ü", "ů", "ú"],
        "ascii_only": ["yu", "uh", "ux"],
    },
    "ɵ": {
        "readable": ["ö", "ȯ", "ô", "ø"],
        "diacritic_compact": ["ȯ", "ö", "ø"],
        "ascii_only": ["oe", "oh", "ox"],
    },
    "ɤ": {
        "readable": ["ö", "ȯ", "ë", "ŏ", "ő"],
        "diacritic_compact": ["ȯ", "ö", "ŏ", "ő"],
        "ascii_only": ["eu", "oh", "oq"],
    },
    "ɞ": {
        "readable": ["ő", "ȯ", "ö", "ọ"],
        "diacritic_compact": ["ő", "ọ", "ȯ"],
        "ascii_only": ["oe", "ew", "oq"],
    },
    "ɯ": {
        "readable": ["ï", "ŭ", "û", "ų"],
        "diacritic_compact": ["ï", "ŭ", "ų"],
        "ascii_only": ["uh", "uw", "uq"],
    },
    "a": {
        "readable": ["à", "â", "ä"],
        "diacritic_compact": ["à", "â"],
        "ascii_only": ["ah", "aa", "ax"],
    },
    "e": {
        "readable": ["è", "é", "ê"],
        "diacritic_compact": ["é", "è"],
        "ascii_only": ["eh", "ei", "ex"],
    },
    "i": {
        "readable": ["í", "î", "ï"],
        "diacritic_compact": ["í", "î"],
        "ascii_only": ["ih", "iy", "ix"],
    },
    "o": {
        "readable": ["ò", "ô", "ó"],
        "diacritic_compact": ["ó", "ô"],
        "ascii_only": ["oh", "ou", "ox"],
    },
    "u": {
        "readable": ["ú", "û", "ù"],
        "diacritic_compact": ["ú", "û"],
        "ascii_only": ["uh", "uw", "ux"],
    },
}

_PLAIN_SINGLE_CONSONANTS = [
    "p",
    "b",
    "t",
    "d",
    "k",
    "g",
    "ɡ",
    "m",
    "n",
    "f",
    "v",
    "s",
    "z",
    "h",
    "l",
    "w",
    "q",
]

_ASCII_EXTRA_SINGLE = ["c", "q", "x", "z", "j", "y"]

_LATIN_ANCHOR: dict[str, str] = {
    "p": "p", "b": "b", "t": "t", "d": "d", "ʈ": "t", "ɖ": "d",
    "c": "c", "ɟ": "j", "k": "k", "g": "g", "ɡ": "g", "q": "q", "ɢ": "g", "ʔ": "q",
    "ɸ": "f", "β": "v", "f": "f", "v": "v", "θ": "t", "ð": "d",
    "s": "s", "z": "z", "ʃ": "s", "ʒ": "z", "ʂ": "s", "ʐ": "z", "ɕ": "s", "ʑ": "z",
    "ç": "c", "ʝ": "j", "x": "x", "ɣ": "g", "χ": "x", "ʁ": "r",
    "ħ": "h", "ʕ": "c", "h": "h", "ɦ": "h", "ɬ": "l", "ɮ": "l", "ʍ": "w",
    "t͡s": "c", "d͡z": "z", "t͡ʃ": "c", "d͡ʒ": "j", "t͡ɕ": "c", "d͡ʑ": "j",
    "t͡ʂ": "c", "d͡ʐ": "z", "p͡f": "f", "b͡v": "v", "k͡x": "k", "q͡χ": "q",
    "t͡ɬ": "t", "d͡ɮ": "d",
    "m": "m", "ɱ": "m", "n": "n", "ɳ": "n", "ɲ": "n", "ŋ": "n", "ɴ": "n",
    "ʙ": "b", "r": "r", "ʀ": "r", "ⱱ": "v", "ɾ": "r", "ɽ": "r",
    "ʋ": "v", "ɹ": "r", "ɻ": "r", "j": "j", "ɰ": "w",
    "l": "l", "ɭ": "l", "ʎ": "l", "ʟ": "l", "w": "w", "ɥ": "w",
    "ɓ": "b", "ɗ": "d", "ᶑ": "d", "ʄ": "j", "ɠ": "g", "ʛ": "q",
    "ʘ": "p", "ǀ": "c", "ǃ": "q", "ǂ": "t", "‼": "q", "ǁ": "x",
    "ʡ": "q", "ʜ": "h", "ʢ": "c", "ɺ": "l", "ɫ": "l",
    "k͡p": "k", "ɡ͡b": "g", "ŋ͡m": "m", "ɧ": "s",
    # ExtIPA & Para-IPA segments (Phase 4 Tier 3)
    "ɩ": "i", "ɷ": "u", "ɼ": "r", "ɿ": "i", "ʅ": "i", "ʠ": "q",
    "ʩ": "f", "ʪ": "l", "ʫ": "l", "ʬ": "p", "ʭ": "t", "ʮ": "u", "ʯ": "u",
    "ꞎ": "l", "ꞯ": "q",
    "𝼀": "f", "𝼁": "g", "𝼂": "g", "𝼃": "k", "𝼄": "l", "𝼅": "l", "𝼆": "l",
    "𝼇": "n", "𝼈": "l", "𝼋": "q", "𝼌": "q", "𝼍": "c", "𝼎": "c", "𝼏": "x",
    "ȶ": "t", "ȡ": "d", "ȵ": "n", "ȴ": "l", "ƛ": "l", "λ": "l",
    "a": "a", "ɑ": "a", "ɐ": "a", "æ": "a", "ʌ": "a",
    "e": "e", "ɛ": "e", "ə": "e", "ɜ": "e", "ɘ": "e",
    "i": "i", "ɪ": "i", "ɨ": "i",
    "y": "y", "ʏ": "y", "ø": "o", "œ": "o", "ɶ": "o",
    "o": "o", "ɔ": "o", "ɒ": "o", "ɵ": "o", "ɤ": "o", "ɞ": "o",
    "u": "u", "ʊ": "u", "ʉ": "u", "ɯ": "u",
}

# 4-Channel CSP combining-mark partitions (C1-1):
# Channel A = base letter/digraph, B = above-base (<=1/base; prosody-exclusive on vowels when active),
# C = below-base (<=1/base), D = post-base modifiers / doubling.
_CHANNEL_B_ABOVE: frozenset[str] = frozenset({
    "\u0300", "\u0301", "\u0302", "\u0303", "\u0304", "\u0306", "\u0307", "\u0308",
    "\u030a", "\u030b", "\u030c", "\u030f", "\u0311", "\u1dc8", "\u1dc9",
})
_CHANNEL_C_BELOW: frozenset[str] = frozenset({
    "\u0323", "\u0325", "\u0327", "\u0328", "\u0331",
})
_CHANNEL_C_POOL: tuple[str, ...] = ("\u0328", "\u0323", "\u0331", "\u0327")

_LATIN_DIACRITIC_POOL = [
    "\u030c",  # caron
    "\u0302",  # circumflex
    "\u0323",  # dot below
    "\u0327",  # cedilla
    "\u0300",  # grave
    "\u0308",  # diaeresis
    "\u0306",  # breve
    "\u0328",  # ogonek
    "\u030b",  # double acute
    "\u0311",  # inverted breve
    "\u0331",  # macron below
    "\u0301",  # acute
    "\u0307",  # dot above
    "\u030a",  # ring above
    "\u0304",  # macron
    "\u030f",  # double grave
]


def _channel_violation(
    grapheme: str,
    *,
    is_vowel: bool = False,
    prosody_diacritics_active: bool = False,
) -> str | None:
    """Return a violation message if `grapheme` violates the 4-channel CSP diacritic rules."""
    for unit in _grapheme_units(grapheme):
        nfd = unicodedata.normalize("NFD", unit)
        above_count = sum(1 for ch in nfd[1:] if ch in _CHANNEL_B_ABOVE)
        below_count = sum(1 for ch in nfd[1:] if ch in _CHANNEL_C_BELOW)
        if above_count > 1:
            return f"grapheme '{grapheme}' stacks {above_count} above-base (Channel B) marks"
        if below_count > 1:
            return f"grapheme '{grapheme}' stacks {below_count} below-base (Channel C) marks"
        if is_vowel and prosody_diacritics_active and above_count > 0:
            return f"vowel grapheme '{grapheme}' uses Channel B while prosody diacritics own Channel B"
    return None


def _grapheme_units(grapheme: str) -> list[str]:
    """Split an NFC string into base+combining-mark visual grapheme units."""
    norm = unicodedata.normalize("NFC", grapheme)
    units: list[str] = []
    for ch in norm:
        if unicodedata.combining(ch) > 0 and units:
            units[-1] += ch
        else:
            units.append(ch)
    return units


def _norm_for_case(text: str, capitalisation: CapitalisationPolicy) -> str:
    norm = unicodedata.normalize("NFC", text)
    return norm if capitalisation == "none" else norm.lower()


def _can_segment_from_map(
    units: list[str],
    mapping: dict[str, str],
    phonotactics: PhonotacticsProfile,
    engine: FeatureEngine,
    capitalisation: CapitalisationPolicy,
    require_phone: str | None = None,
) -> tuple[str, ...] | None:
    """Return a witness phone sequence if `units` legally decomposes into 2+ mapped segments."""
    if len(units) < 2:
        return None
    norm_units = tuple(_norm_for_case(u, capitalisation) for u in units)
    by_units: dict[tuple[str, ...], list[str]] = {}
    for p, g in mapping.items():
        gu = tuple(_norm_for_case(u, capitalisation) for u in _grapheme_units(g))
        if gu:
            by_units.setdefault(gu, []).append(p)

    n = len(norm_units)
    memo: dict[tuple[int, str | None, bool, bool], tuple[str, ...] | None] = {}

    def dfs(pos: int, prev_p: str | None, has_two: bool, saw_req: bool) -> tuple[str, ...] | None:
        if pos == n:
            if has_two and (require_phone is None or saw_req):
                return ()
            return None
        key = (pos, prev_p, has_two, saw_req)
        if key in memo:
            return memo[key]
        for end in range(pos + 1, n + 1):
            sl = norm_units[pos:end]
            # Never match the full whole string as a single token
            if pos == 0 and end == n:
                continue
            for cand_p in by_units.get(sl, ()):
                if prev_p is not None and not phonotactics.can_sequence_occur(prev_p, cand_p, engine):
                    continue
                res = dfs(
                    end,
                    cand_p,
                    has_two or (prev_p is not None),
                    saw_req or (require_phone is not None and cand_p == require_phone),
                )
                if res is not None:
                    ans = (cand_p,) + res
                    memo[key] = ans
                    return ans
        memo[key] = None
        return None

    return dfs(0, None, False, False)


def _collides(
    candidate: str,
    phone: str,
    assigned: dict[str, str],
    phonotactics: PhonotacticsProfile,
    engine: FeatureEngine,
    capitalisation: CapitalisationPolicy = "sentence_and_proper",
) -> str | None:
    """Return a non-empty collision reason if candidate collides directly or via phonotactics."""
    cand = unicodedata.normalize("NFC", candidate)
    if not cand:
        return "empty grapheme"
    if any(ch.isdigit() for ch in cand):
        return f"grapheme '{cand}' contains digits"
    if "\u0361" in cand or "\u035c" in cand:
        return f"grapheme '{cand}' contains an IPA tie bar"
    if capitalisation != "none" and any(ch.isupper() for ch in cand):
        return f"uppercase grapheme '{cand}' disallowed under capitalisation '{capitalisation}'"

    cand_cmp = _norm_for_case(cand, capitalisation)
    for other_p, other_g in assigned.items():
        if other_p != phone and _norm_for_case(other_g, capitalisation) == cand_cmp:
            return f"grapheme '{cand}' already assigned to /{other_p}/"

    other_map = {k: v for k, v in assigned.items() if k != phone}
    units = _grapheme_units(cand)
    if len(units) >= 2:
        seq = _can_segment_from_map(units, other_map, phonotactics, engine, capitalisation)
        if seq is not None:
            joined = "+".join(f"/{p}/" for p in seq)
            return f"'{cand}' collides with legal sequence {joined}"

    # Reverse check: ensure adding (phone -> cand) does not render an existing multi-unit grapheme ambiguous
    test_map = {**other_map, phone: cand}
    for other_p, other_g in other_map.items():
        o_units = _grapheme_units(other_g)
        if len(o_units) < 2:
            continue
        seq = _can_segment_from_map(
            o_units,
            test_map,
            phonotactics,
            engine,
            capitalisation,
            require_phone=phone,
        )
        if seq is not None:
            joined = "+".join(f"/{p}/" for p in seq)
            return f"'{cand}' creates sequence collision {joined} with '{other_g}' (/{other_p}/)"
    return None


def _is_raw_ipa_grapheme(grapheme: str) -> bool:
    """Return True if *grapheme* contains non-Latin raw IPA codepoints."""
    for ch in unicodedata.normalize("NFD", grapheme):
        cp = ord(ch)
        if cp <= 0x024F:
            continue
        if 0x0300 <= cp <= 0x036F or 0x1E00 <= cp <= 0x1EFF:
            continue
        return True
    return False


def _latin_anchor_for_phone(phone: str) -> str:
    if phone in _LATIN_ANCHOR:
        return _LATIN_ANCHOR[phone]
    for ch in unicodedata.normalize("NFD", phone):
        if "a" <= ch.lower() <= "z":
            return ch.lower()
    return "x"


def _pick_candidate(
    phone: str,
    candidates: list[str],
    assigned: dict[str, str],
    phonotactics: PhonotacticsProfile,
    engine: FeatureEngine,
    style: OrthographyStyle = "readable",
    capitalisation: CapitalisationPolicy = "sentence_and_proper",
    reserved_single_letters: set[str] | None = None,
    apostrophe_free: bool = True,
    *,
    is_vowel: bool = False,
    prosody_diacritics_active: bool = False,
) -> tuple[str, Literal["adaptive_primary", "adaptive_fallback"], str]:
    reasons: list[str] = []
    # Pass 1: enforce BOTH collision-freedom and 4-channel CSP invariants
    for idx, raw_cand in enumerate(candidates):
        cand = unicodedata.normalize("NFC", raw_cand)
        if style == "ascii_only" and any(ord(ch) >= 128 for ch in cand):
            reasons.append(f"'{cand}' is non-ASCII")
            continue
        if _is_raw_ipa_grapheme(cand):
            reasons.append(f"'{cand}' contains raw IPA codepoint")
            continue
        ch_err = _channel_violation(
            cand, is_vowel=is_vowel, prosody_diacritics_active=prosody_diacritics_active
        )
        if ch_err is not None:
            reasons.append(ch_err)
            continue
        err = _collides(cand, phone, assigned, phonotactics, engine, capitalisation)
        if err is None:
            if idx == 0:
                return cand, "adaptive_primary", "primary collision-free spelling"
            return (
                cand,
                "adaptive_fallback",
                f"promotes to '{cand}' ({'; '.join(reasons)})",
            )
        reasons.append(err)

    anchor = _latin_anchor_for_phone(phone)
    reserved = reserved_single_letters or set()
    used_norms = {_norm_for_case(v, capitalisation) for k, v in assigned.items() if k != phone}
    fallback_pool: list[str] = []

    if style == "ascii_only":
        if capitalisation == "none":
            fallback_pool.extend([anchor.upper(), anchor.upper() + "h", anchor.upper() + "w", anchor.upper() + "y"])
        # Unassigned-letter Esperanto-style digraphs (only when suffix letter is free & not reserved)
        for mod in ("x", "q", "c", "j", "z", "v", "w", "y"):
            if mod != anchor and mod not in reserved and mod not in used_norms:
                fallback_pool.append(anchor + mod)
        fallback_pool.append(anchor + "^")
        if apostrophe_free and "'" not in used_norms:
            fallback_pool.append(anchor + "'")
        fallback_pool.extend([anchor + "`", anchor + "^^", anchor + "^`", anchor + "`^", anchor + "``"])
        # Double-letter modifiers from unassigned pool if everything single collided
        for mod1 in ("x", "q", "c", "z"):
            fallback_pool.append(anchor + mod1 + "h")
        for n_rep in range(3, 12):
            fallback_pool.append(anchor + "^" * n_rep)
            fallback_pool.append(anchor + "`" * n_rep)
            fallback_pool.append(anchor + "~" * (n_rep - 2))
            fallback_pool.append(anchor + "^" * (n_rep - 1) + "`")
        for mod_ch in ("^", "`", "~", "'", '"', "!"):
            if mod_ch == "'" and not apostrophe_free:
                continue
            cand_mc = anchor + mod_ch
            if cand_mc not in fallback_pool:
                fallback_pool.append(cand_mc)
        # Extended ASCII marker pairs when all 171 segments share one anchor (e.g. lateral /l/)
        for m1 in ("^", "`", "~"):
            for m2 in ("^", "`", "~", "_"):
                cand_2a = anchor + m1 + m2
                if cand_2a not in fallback_pool:
                    fallback_pool.append(cand_2a)
        for m1 in ("^", "`", "~"):
            for m2 in ("^", "`", "~", "_"):
                for m3 in ("^", "`", "~", "_"):
                    cand_3a = anchor + m1 + m2 + m3
                    if cand_3a not in fallback_pool:
                        fallback_pool.append(cand_3a)
    elif is_vowel and prosody_diacritics_active:
        # Channel C below-base marks first so Channel B stays exclusively reserved for prosody
        for mark in _CHANNEL_C_POOL:
            cand_m = unicodedata.normalize("NFC", anchor + mark)
            if cand_m not in fallback_pool:
                fallback_pool.append(cand_m)
        if style == "readable":
            for suf in ("h", "x", "q"):
                if suf != anchor and suf not in reserved:
                    fallback_pool.append(anchor + suf)
        if capitalisation == "none":
            fallback_pool.append(anchor.upper())
        # Last-resort Channel B fallback only if every Channel C & A/D slot collided
        for mark in _LATIN_DIACRITIC_POOL:
            cand_m = unicodedata.normalize("NFC", anchor + mark)
            if cand_m not in fallback_pool:
                fallback_pool.append(cand_m)
    else:
        for mark in _LATIN_DIACRITIC_POOL:
            cand_m = unicodedata.normalize("NFC", anchor + mark)
            if cand_m not in fallback_pool:
                fallback_pool.append(cand_m)
        if capitalisation == "none":
            fallback_pool.append(anchor.upper())
        # Two-mark clean Latin diacritic fallback only after all 16 single marks
        # (1 Channel-B above mark + 1 Channel-C below mark — strictly obeys 4-channel CSP)
        for m1 in ("\u030c", "\u0302", "\u0308", "\u0301", "\u0300", "\u0307", "\u030a", "\u0304"):
            for m2 in ("\u0323", "\u0327", "\u0328", "\u0331"):
                cand_2 = unicodedata.normalize("NFC", anchor + m1 + m2)
                if cand_2 not in fallback_pool:
                    fallback_pool.append(cand_2)

    for fb in fallback_pool:
        cand_fb = unicodedata.normalize("NFC", fb)
        if style == "ascii_only" and any(ord(ch) >= 128 for ch in cand_fb):
            continue
        if _collides(cand_fb, phone, assigned, phonotactics, engine, capitalisation) is None:
            if (
                not (is_vowel and prosody_diacritics_active)
                or _channel_violation(cand_fb, is_vowel=True, prosody_diacritics_active=True) is None
            ):
                return (
                    cand_fb,
                    "adaptive_fallback",
                    f"promotes to '{cand_fb}' ({'; '.join(reasons)})",
                )
    # Absolute last resort when Channel B prosody could not be avoided
    for fb in fallback_pool:
        cand_fb = unicodedata.normalize("NFC", fb)
        if style == "ascii_only" and any(ord(ch) >= 128 for ch in cand_fb):
            continue
        if _collides(cand_fb, phone, assigned, phonotactics, engine, capitalisation) is None:
            return (
                cand_fb,
                "adaptive_fallback",
                f"promotes to '{cand_fb}' ({'; '.join(reasons)})",
            )

    last = unicodedata.normalize("NFC", anchor + "^" if style == "ascii_only" else anchor + "\u030f")
    return last, "adaptive_fallback", "; ".join(reasons) or "fallback"


def _strip_all_supra(phone: str, engine: FeatureEngine) -> str:
    return normalise_ipa_symbol(parse_segment(phone).base_str)


def _decompose_phone(phone: str, engine: FeatureEngine) -> tuple[str, dict[str, bool]]:
    seg = parse_segment(phone)
    base_clean = normalise_ipa_symbol(seg.base_str)
    if seg.pre_gesture:
        base_clean = seg.pre_gesture + base_clean
    if seg.offglide:
        base_clean = base_clean + seg.offglide
    feats = {
        "long": seg.length == "long",
        "overlong": seg.length == "overlong",
        "nasalised": "nasalised" in seg.modifiers,
        "sg": "sg" in seg.modifiers and base_clean not in {"h", "ɦ"},
        "palatalised": "palatalised" in seg.modifiers,
        "labialised": "labialised" in seg.modifiers,
        "ejective": "ejective" in seg.modifiers,
        "devoiced": "devoiced" in seg.modifiers,
    }
    return base_clean, feats


def _compose_phone_tag(base: str, feats: dict[str, bool]) -> str:
    return flags_to_segment(base, feats, "").canonical_str(include_prosody=False)


def _compose_modified_grapheme(
    base_graph: str,
    feats: dict[str, bool],
    strategies: dict[str, str],
    style: OrthographyStyle,
    is_vowel: bool = True,
    *,
    prosody_active: bool = False,
) -> str:
    g = unicodedata.normalize("NFC", base_graph)
    # Fix B1-13: for consonants, apply gemination doubling BEFORE secondary/release suffixes
    # (so kʷː -> kkw, tʲː -> tty instead of k̊k̊ / t́t́).
    if not is_vowel and feats.get("long"):
        gem_strat = strategies.get("gemination", "doubled")
        if gem_strat == "doubled":
            g = g + g
        else:
            g = unicodedata.normalize("NFC", g + "\u0304")
    if feats.get("devoiced"):
        d_strat = strategies.get("devoicing", "ring_below")
        if d_strat == "leading_h":
            g = "h" + g
        elif d_strat == "trailing_h":
            g = g + "h"
        elif d_strat == "ascii_apostrophe":
            g = g + "'"
        else:
            g = unicodedata.normalize("NFC", g + "\u0325")
    if feats.get("palatalised"):
        p_strat = strategies.get("palatalisation", "acute")
        if p_strat == "trailing_y":
            g = g + "y"
        elif p_strat == "trailing_j":
            g = g + "j"
        elif p_strat == "ascii_apostrophe":
            g = g + "y'"
        else:
            g = unicodedata.normalize("NFC", g + "\u0301")
    if feats.get("labialised"):
        l_strat = strategies.get("labialisation", "ring_above")
        if l_strat == "trailing_w":
            g = g + "w"
        elif l_strat == "trailing_u":
            g = g + "u"
        elif l_strat == "ascii_apostrophe":
            g = g + "w'"
        else:
            g = unicodedata.normalize("NFC", g + "\u030a")
    if feats.get("sg"):
        a_strat = strategies.get("aspiration", "apostrophe")
        if a_strat == "trailing_h":
            g = g + "h"
        elif a_strat == "dot_above":
            g = unicodedata.normalize("NFC", g + "\u0307")
        elif a_strat == "ascii_quote":
            g = g + '"'
        elif a_strat == "raised_h":
            g = g + "\u02b0"
        else:
            g = g + "'"
    if feats.get("ejective"):
        ej_strat = strategies.get("ejective", "apostrophe")
        if ej_strat == "modifier_apostrophe":
            g = g + "\u02bc"
        elif ej_strat == "ascii_quote":
            g = g + '"'
        elif ej_strat == "exclamation":
            g = g + "!"
        else:
            g = g + "'"
    if is_vowel and feats.get("overlong"):
        vlen_strat = strategies.get("vowel_length", "macron")
        n_strat = strategies.get("nasalisation", "tilde")
        nas_mark = "\u0328" if prosody_active else "\u0303"
        if feats.get("nasalised") and n_strat == "tilde":
            if vlen_strat == "doubled":
                return unicodedata.normalize("NFC", g + nas_mark) + g + g
            if vlen_strat == "colon":
                return unicodedata.normalize("NFC", g + nas_mark) + "::"
            return unicodedata.normalize("NFC", g + nas_mark + "\u0304") + g
        if vlen_strat == "doubled":
            return unicodedata.normalize("NFC", g + g + g)
        if vlen_strat == "colon":
            return unicodedata.normalize("NFC", g + "::")
        if style == "diacritic_compact":
            return unicodedata.normalize("NFC", g + "\u0304") + ":"
        return unicodedata.normalize("NFC", g + "\u0304") + g
    if is_vowel and feats.get("long"):
        vlen_strat = strategies.get("vowel_length", "macron")
        n_strat = strategies.get("nasalisation", "tilde")
        if feats.get("nasalised") and n_strat == "tilde":
            # Fix B1-14: apply nasalisation cleanly to long vowels without splitting diacritics
            nas_mark = "\u0328" if prosody_active else "\u0303"
            if vlen_strat == "doubled":
                g = unicodedata.normalize("NFC", g + nas_mark) + g
            elif vlen_strat == "colon":
                g = unicodedata.normalize("NFC", g + nas_mark) + ":"
            else:
                g = unicodedata.normalize("NFC", g + nas_mark + "\u0304")
            return unicodedata.normalize("NFC", g)
        if vlen_strat == "doubled":
            g = g + g
        elif vlen_strat == "colon":
            g = g + ":"
        else:
            g = unicodedata.normalize("NFC", g + "\u0304")
    if feats.get("nasalised"):
        n_strat = strategies.get("nasalisation", "tilde")
        if n_strat == "trailing_n":
            g = g + "n"
        elif n_strat == "trailing_h":
            g = g + "h"
        elif n_strat == "ascii_tilde":
            g = g + "~"
        elif n_strat == "ogonek":
            g = unicodedata.normalize("NFC", g + "\u0328")
        else:
            nas_mark = "\u0328" if prosody_active else "\u0303"
            g = unicodedata.normalize("NFC", g + nas_mark)
    return unicodedata.normalize("NFC", g)


def _grapheme_contains_letter(assigned: dict[str, str], letter: str) -> bool:
    for g in assigned.values():
        norm = unicodedata.normalize("NFD", g).lower()
        if letter in norm:
            return True
    return False


def resolve_orthography(
    phonology: PhonologyConfig,
    engine: FeatureEngine | None = None,
) -> ResolvedOrthography:
    """Resolve a collision-free phoneme->grapheme mapping for the phonology's active inventory."""
    eng = engine or get_feature_engine()
    style: OrthographyStyle = phonology.orthography_style
    mode: OrthographyMode = phonology.orthography_mode
    capitalisation: CapitalisationPolicy = phonology.capitalisation
    phono = phonology.phonotactics

    eff_prosody_marking = phonology.prosody.effective_orthography_marking()
    reserved_prosody_marks: set[str] = set()
    if eff_prosody_marking == "diacritics":
        if phonology.prosody.system == "tone":
            reserved_prosody_marks = {"\u0301", "\u0300", "\u0304", "\u030c", "\u0302", "\u1dc8", "\u1dc9"}
        elif phonology.prosody.system == "stress":
            reserved_prosody_marks = {"\u0301"}
        else:
            reserved_prosody_marks = {"\u0301", "\u0300"}
            if len(phonology.prosody.accent_classes) > 2:
                reserved_prosody_marks.update({"\u0302", "\u030c"})

    def _prioritise_vowel_cands(cands: list[str]) -> list[str]:
        if not reserved_prosody_marks:
            return cands
        safe: list[str] = []
        conflicting: list[str] = []
        for c in cands:
            nfd_chars = unicodedata.normalize("NFD", c)
            if any(ch in reserved_prosody_marks for ch in nfd_chars):
                conflicting.append(c)
            else:
                safe.append(c)
        return safe + conflicting

    # Deduplicated ordered inventory preserving explicit segments
    raw_inventory: list[str] = []
    seen_inv: set[str] = set()
    for p in list(phonology.consonants) + list(phonology.vowels):
        clean_p = PhonologyConfig._strip_suprasegmental_for_ortho(p)
        if clean_p and clean_p not in seen_inv:
            seen_inv.add(clean_p)
            raw_inventory.append(clean_p)

    # Also ensure every base segment of any modified phone exists in working base sets
    inv_set = set(raw_inventory)
    base_vowels: list[str] = []
    seen_bv: set[str] = set()
    for p in phonology.vowels:
        bp, _ = _decompose_phone(p, eng)
        if bp not in seen_bv:
            seen_bv.add(bp)
            base_vowels.append(bp)

    base_consonants: list[str] = []
    seen_bc: set[str] = set()
    for p in phonology.consonants:
        bp, _ = _decompose_phone(p, eng)
        if bp not in seen_bc:
            seen_bc.add(bp)
            base_consonants.append(bp)

    bv_set = set(base_vowels)
    bc_set = set(base_consonants)
    decomposed_inv = [(p, _decompose_phone(p, eng)) for p in raw_inventory]

    def _has_unmarked_pair(base: str, feats: dict[str, bool], feat_name: str) -> bool:
        target_without = dict(feats)
        target_without[feat_name] = False
        partner = _compose_phone_tag(base, target_without)
        if partner in inv_set or base in inv_set:
            return True
        return any(
            b == base and not f.get(feat_name, False)
            for _, (b, f) in decomposed_inv
        )

    has_contrastive_ejectives = any(
        f["ejective"] and b in bc_set and _has_unmarked_pair(b, f, "ejective")
        for _, (b, f) in decomposed_inv
    )
    has_contrastive_aspiration = any(
        f["sg"] and b in bc_set and _has_unmarked_pair(b, f, "sg")
        for _, (b, f) in decomposed_inv
    )
    reserved_single_letters: set[str] = {
        ch
        for ch in ("c", "q", "x", "j", "y", "z")
        if ch in bc_set or ch in bv_set
    }
    if "ɡ" in bc_set:
        reserved_single_letters.add("g")

    assigned: dict[str, str] = {}
    entries_by_ipa: dict[str, PhonemeMappingEntry] = {}
    notes: list[str] = []

    def _record(
        ipa: str,
        grapheme: str,
        source: Literal[
            "custom_rule",
            "inherited_latin_script",
            "adaptive_primary",
            "adaptive_fallback",
        ],
        reason: str,
    ) -> None:
        g_nfc = unicodedata.normalize("NFC", grapheme)
        assigned[ipa] = g_nfc
        entries_by_ipa[ipa] = PhonemeMappingEntry(
            ipa=ipa,
            grapheme=g_nfc,
            source=source,
            reason=reason,
        )

    def _pick(phone: str, candidates: list[str]) -> tuple[str, Literal["adaptive_primary", "adaptive_fallback"], str]:
        return _pick_candidate(
            phone,
            candidates,
            assigned,
            phono,
            eng,
            style=style,
            capitalisation=capitalisation,
            reserved_single_letters=reserved_single_letters,
            apostrophe_free=(not has_contrastive_ejectives and "'" not in assigned.values()),
            is_vowel=(phone in bv_set),
            prosody_diacritics_active=bool(reserved_prosody_marks),
        )

    # Seed explicit unconditional single-segment rules first so adaptive solver respects them
    custom_rule_phones: set[str] = set()
    rule_source: Literal["custom_rule", "inherited_latin_script"] = (
        "inherited_latin_script" if mode == "latin_script" else "custom_rule"
    )
    for rule in phonology.orthography_rules:
        if rule.left_env is None and rule.right_env is None and len(rule.ipa_pattern) == 1:
            pat = PhonologyConfig._strip_suprasegmental_for_ortho(rule.ipa_pattern[0])
            custom_rule_phones.add(pat)
            if pat not in assigned:
                _record(
                    pat,
                    rule.grapheme,
                    rule_source,
                    "explicit orthography rule",
                )

    # ── Phase 1: Unambiguous single-letter consonant anchors ─────────────────────────────
    for c in _PLAIN_SINGLE_CONSONANTS:
        if c in bc_set and c not in assigned:
            g = "g" if c == "ɡ" else c
            err = _collides(g, c, assigned, phono, eng, capitalisation)
            if err is None:
                _record(c, g, "adaptive_primary", "core consonant anchor")
            elif mode == "latin_script":
                # In inherited latin_script mode, natural core letters expose inherited-rule collisions for reform
                _record(c, g, "adaptive_fallback", f"latin_script anchor collision: {err}")
            else:
                notes.append(f"/{c}/ anchor '{g}' blocked: {err}")

    # Palatal stop /c/ claims bare 'c' ahead of digraphs when free
    if "c" in bc_set and "c" not in assigned:
        if _collides("c", "c", assigned, phono, eng, capitalisation) is None:
            _record("c", "c", "adaptive_primary", "palatal stop bare 'c' anchor")

    # Rhotics {r, ɾ, ɹ, ɽ, ɻ, ʀ, ʁ} — collision-free multi-rhotic cascades across all 3 styles
    rhotics_present = [
        c for c in ("r", "ɾ", "ɹ", "ɽ", "ɻ", "ʀ", "ʁ") if c in bc_set and c not in assigned
    ]
    if len(rhotics_present) == 1:
        rc = rhotics_present[0]
        r_cands = ["r"] if style == "ascii_only" else ["r", "ř", "ŕ"]
        cand, src, why = _pick(rc, r_cands)
        _record(rc, cand, src, f"solo rhotic ({why})" if rc != "r" else why)
    elif len(rhotics_present) > 1:
        ordered_r = [c for c in ("ɾ", "ɹ", "r", "ɽ", "ɻ", "ʀ", "ʁ") if c in rhotics_present]
        for idx, rc in enumerate(ordered_r):
            if idx == 0:
                cands = ["r", "ř"] if style != "ascii_only" else ["r", "rx"]
            elif rc == "ɽ":
                cands = (
                    ["ṛ", "ř", "ŕ", "ř"]
                    if style == "diacritic_compact"
                    else (["rr", "rx", "rq"] if style == "ascii_only" else ["rh", "ṛ", "ŕ", "ř"])
                )
            elif rc == "ɻ":
                cands = (
                    ["ṛ", "ŗ", "ȓ", "r̂", "ŕ"]
                    if style == "diacritic_compact"
                    else (["rr", "rx", "rz"] if style == "ascii_only" else ["rh", "ṛ", "ŗ", "ȓ", "r̂", "ŕ"])
                )
            elif rc in {"ʀ", "ʁ"}:
                if style == "ascii_only":
                    cands = ["rh"] + (["R"] if capitalisation == "none" else []) + ["rq", "rx"]
                elif style == "diacritic_compact":
                    cands = ["ř", "ŕ", "r̂", "ř"]
                else:
                    cands = ["rh", "ř", "ŕ", "r̂", "ř"]
            else:
                cands = (
                    ["rr", "rx", "rq"]
                    if style == "ascii_only"
                    else (["ř", "ŕ", "rr", "ř"] if style == "diacritic_compact" else ["rr", "ř", "ŕ", "ř"])
                )
            cand, src, why = _pick(rc, cands)
            _record(rc, cand, src, why)

    # Anchor front rounded vowel /y/ to bare 'y' ahead of /j/, /ɲ/, /ɥ/ so consonant digraphs cannot steal 'y'
    if "y" in bv_set and "y" not in assigned:
        if _collides("y", "y", assigned, phono, eng, capitalisation) is None:
            _record("y", "y", "adaptive_primary", "front rounded vowel bare 'y' anchor")

    # Palatal approximant /j/: vowel /y/ keeps bare 'y' when present, shifting /j/ -> 'j'
    if "j" in bc_set and "j" not in assigned:
        if style == "diacritic_compact" or "y" in bv_set or "y" in assigned:
            j_cands = ["j", "y"] if style == "ascii_only" else ["j", "y", "ý", "ĵ"]
        else:
            j_cands = ["y", "j"] if style == "ascii_only" else ["y", "j", "ý"]
        cand, src, why = _pick("j", j_cands)
        _record("j", cand, src, why)

    # Glottal stop /ʔ/: yields "'" when contrastive ejectives exist; falls back to q -> q̂ -> ĥ (never ʾ/ʿ/ʔ/digits)
    if "ʔ" in bc_set and "ʔ" not in assigned:
        if has_contrastive_ejectives:
            if style == "ascii_only":
                q_cands = (["q"] if "q" not in bc_set else []) + (["Q"] if capitalisation == "none" else []) + ["q^", "h^"]
            else:
                q_cands = (["q"] if "q" not in bc_set else []) + ["q̂", "ĥ"]
        else:
            if style == "ascii_only":
                q_cands = ["'"] + (["q"] if "q" not in bc_set else []) + ["q^", "h^"]
            else:
                q_cands = ["'"] + (["q"] if "q" not in bc_set else []) + ["q̂", "ĥ"]
        cand, src, why = _pick("ʔ", q_cands)
        _record("ʔ", cand, src, why)

    # Protect bare 'x' for dorsal fricatives (/x/ or solo /χ/) before sibilants can claim 'x'
    if "x" in bc_set and "x" not in assigned:
        _x_cands = {
            "readable": ["kh", "x", "ȟ", "x̂"],
            "diacritic_compact": ["x", "ȟ", "x̂"],
            "ascii_only": ["kh", "x", "xh"],
        }
        cand, src, why = _pick("x", _x_cands[style])
        _record("x", cand, src, f"velar fricative: {why}")

    # ── Phase 2: Adaptive Consonant Contrast Families ──────────────────────────────────
    def _assign_family(phone: str, cands_by_style: dict[OrthographyStyle, list[str]], label: str) -> None:
        if phone not in bc_set or phone in assigned:
            return
        cand, src, why = _pick(phone, cands_by_style[style])
        _record(phone, cand, src, f"{label}: {why}")

    c_free_for_affr = "c" not in bc_set and "c" not in reserved_single_letters

    # Postalveolar fricatives {ʃ, ʒ} run before affricates & dentals so /ʒ/ keeps 'ž' in compact
    # and /ʃ/ keeps 'x' in ascii_only when /x/ is absent
    x_usable_for_sh = "x" not in bc_set and "x" not in reserved_single_letters and "x" not in assigned.values()
    _assign_family(
        "ʃ",
        {
            "readable": ["sh", "š", "sch"] + (["x"] if x_usable_for_sh else []) + ["ŝ"],
            "diacritic_compact": ["š", "ŝ", "ś"],
            "ascii_only": ["sh"] + (["x"] if x_usable_for_sh else []) + ["sch", "sx"],
        },
        "postalveolar fricative",
    )
    j_free_for_zh = "j" not in reserved_single_letters and "d͡ʒ" not in bc_set and "ɟ" not in bc_set
    _assign_family(
        "ʒ",
        {
            "readable": ["zh", "ž", "ẑ", "ż"],
            "diacritic_compact": ["ž", "ẑ", "ż"],
            "ascii_only": ["zh"] + (["j"] if j_free_for_zh else []) + ["zx", "dzh"],
        },
        "voiced postalveolar fricative",
    )

    # Affricates {t͡ʃ, d͡ʒ}
    _assign_family(
        "t͡ʃ",
        {
            "readable": ["ch", "č", "tsch"] + (["c"] if c_free_for_affr and "t͡s" not in bc_set else []) + ["ĉ", "ċ"],
            "diacritic_compact": ["č"] + (["c"] if c_free_for_affr and "t͡s" not in bc_set else []) + ["ch", "ĉ", "ċ"],
            "ascii_only": ["ch", "tsch", "tsh"] + (["c"] if c_free_for_affr and "t͡s" not in bc_set else []) + ["tc"],
        },
        "palato-alveolar affricate",
    )
    _assign_family(
        "d͡ʒ",
        {
            "readable": ["j", "dj", "dž", "ǧ", "ǰ", "ĵ"],
            "diacritic_compact": ["dž", "ǯ", "ǧ", "ǰ", "j", "ĵ"],
            "ascii_only": ["j", "dj", "dzh"],
        },
        "voiced palato-alveolar affricate",
    )

    # Dental fricatives {θ, ð}: single-member simplifies to 'th' when collision-free
    has_theta = "θ" in bc_set
    has_eth = "ð" in bc_set
    free_ascii_extras = [x for x in ("c", "q", "z", "j", "y", "x") if x not in reserved_single_letters and x not in assigned.values()]
    if has_theta and not has_eth:
        _assign_family(
            "θ",
            {
                "readable": ["th", "þ", "θ"],
                "diacritic_compact": ["þ", "θ"],
                "ascii_only": ["th"] + free_ascii_extras + ["tx"],
            },
            "solo dental fricative",
        )
    elif has_eth and not has_theta:
        _assign_family(
            "ð",
            {
                "readable": ["th", "ð"],
                "diacritic_compact": ["ð"],
                "ascii_only": ["th"] + free_ascii_extras + ["dh", "dx"],
            },
            "solo dental fricative",
        )
    else:
        _assign_family(
            "θ",
            {
                "readable": ["th", "þ", "θ"],
                "diacritic_compact": ["þ", "θ"],
                "ascii_only": ["th", "tx", "thh"] + [x for x in ("c", "q") if x not in reserved_single_letters],
            },
            "voiceless dental fricative",
        )
        _assign_family(
            "ð",
            {
                "readable": ["dh", "ð"],
                "diacritic_compact": ["ð"],
                "ascii_only": ["dh", "dx", "dhh"] + [x for x in ("q", "z") if x not in reserved_single_letters],
            },
            "voiced dental fricative",
        )

    # Alveolo-palatal {ɕ, ʑ, t͡ɕ, d͡ʑ}
    if not ("ʃ" in bc_set or "ʒ" in bc_set):
        _assign_family(
            "ɕ",
            {"readable": ["sh", "ś", "š", "ŝ"], "diacritic_compact": ["ś", "š", "ŝ"], "ascii_only": ["sh", "sj", "sx"]},
            "alveolo-palatal fricative",
        )
        _assign_family(
            "ʑ",
            {"readable": ["zh", "ź", "ž", "ẑ"], "diacritic_compact": ["ź", "ž", "ẑ"], "ascii_only": ["zh", "zj", "zx"]},
            "voiced alveolo-palatal fricative",
        )
    else:
        _assign_family(
            "ɕ",
            {"readable": ["ś", "sj", "ŝ", "ş"], "diacritic_compact": ["ś", "ŝ", "ş"], "ascii_only": ["sj", "sy", "sc"]},
            "alveolo-palatal fricative",
        )
        _assign_family(
            "ʑ",
            {"readable": ["ź", "zj", "ẑ", "ẓ"], "diacritic_compact": ["ź", "ẑ", "ẓ"], "ascii_only": ["zj", "zy", "zc"]},
            "voiced alveolo-palatal fricative",
        )
    _assign_family(
        "t͡ɕ",
        {
            "readable": ["ch", "ć", "č", "ĉ"] if not ("ʃ" in bc_set or "ʒ" in bc_set) else ["ć", "č", "ĉ", "ċ"],
            "diacritic_compact": ["ć", "č", "ĉ", "ċ"],
            "ascii_only": ["ch", "tj", "tc"] if not ("ʃ" in bc_set or "ʒ" in bc_set) else ["tj", "tc", "cq"],
        },
        "alveolo-palatal affricate",
    )
    _assign_family(
        "d͡ʑ",
        {
            "readable": ["j", "dź", "ĵ", "ǯ", "ģ", "dž"],
            "diacritic_compact": ["dź", "ĵ", "ǯ", "j", "ģ"],
            "ascii_only": ["j", "dj", "dzj"],
        },
        "voiced alveolo-palatal affricate",
    )

    # Alveolar affricates {t͡s, d͡z} & labial {p͡f}
    _assign_family(
        "t͡s",
        {
            "readable": ["ts"] + (["c"] if "c" not in bc_set else []) + ["ć", "ĉ", "ċ"],
            "diacritic_compact": (["c"] if "c" not in bc_set else []) + ["ć", "ĉ", "ċ"],
            "ascii_only": ["ts"] + (["c"] if "c" not in bc_set else []) + ["tz"],
        },
        "alveolar affricate",
    )
    _assign_family(
        "d͡z",
        {
            "readable": ["dz", "ź", "ż", "ẑ", "ǯ"],
            "diacritic_compact": ["dz", "ź", "ż", "ẑ", "ǯ"],
            "ascii_only": ["dz", "ds", "zc"],
        },
        "voiced alveolar affricate",
    )
    _assign_family(
        "p͡f",
        {
            "readable": ["pf", "ƒ", "p̂", "p̌"],
            "diacritic_compact": ["pf", "ƒ", "p̂", "p̌"],
            "ascii_only": ["pf", "ph", "fw"],
        },
        "labiodental affricate",
    )

    # Velar / uvular fricatives {ɣ, χ} (/x/ handled ahead of /ʃ/)
    _assign_family(
        "ɣ",
        {
            "readable": ["gh", "ğ", "ġ", "ǧ"],
            "diacritic_compact": ["ğ", "ġ", "ǧ"],
            "ascii_only": ["gh"] + (["q"] if "q" not in reserved_single_letters else []) + ["gx"],
        },
        "voiced velar fricative",
    )
    if "χ" in bc_set and "x" not in bc_set:
        _assign_family(
            "χ",
            {
                "readable": ["kh", "x", "ȟ", "x̂"],
                "diacritic_compact": ["x", "ȟ", "x̂"],
                "ascii_only": ["kh", "x", "qh"],
            },
            "solo dorsal fricative",
        )
    else:
        _assign_family(
            "χ",
            {
                "readable": ["xh", "ȟ", "x̂", "ǩ"],
                "diacritic_compact": ["ȟ", "x̂", "ǩ"],
                "ascii_only": ["xh", "qx", "qh"],
            },
            "uvular fricative",
        )

    # Palatal fricatives {ç, ʝ}
    _assign_family(
        "ç",
        {"readable": ["ç", "ch", "hy", "ĉ"], "diacritic_compact": ["ç", "ĉ"], "ascii_only": ["ch", "hy", "xh"]},
        "palatal fricative",
    )
    _assign_family(
        "ʝ",
        {"readable": ["jh", "ý", "ĵ", "ǰ"], "diacritic_compact": ["ý", "ĵ", "ǰ"], "ascii_only": ["jh", "yh", "yj"]},
        "voiced palatal fricative",
    )

    # Bilabial fricatives {ɸ, β}: simplify to f/v when language lacks /f/ or /v/
    if "ɸ" in bc_set and "ɸ" not in assigned:
        if "f" not in bc_set and "f" not in assigned.values():
            cands = {"readable": ["f"], "diacritic_compact": ["f"], "ascii_only": ["f"]}
        else:
            cands = {"readable": ["ph", "ḟ", "f̂"], "diacritic_compact": ["ḟ", "f̂", "ƒ"], "ascii_only": ["ph", "fh", "fw"]}
        _assign_family("ɸ", cands, "bilabial fricative")
    if "β" in bc_set and "β" not in assigned:
        if "v" not in bc_set and "v" not in assigned.values():
            cands = {"readable": ["v"], "diacritic_compact": ["v"], "ascii_only": ["v"]}
        else:
            cands = {"readable": ["bh", "ḇ", "v̂"], "diacritic_compact": ["ḇ", "v̂", "ƀ"], "ascii_only": ["bh", "vh", "bw"]}
        _assign_family("β", cands, "voiced bilabial fricative")

    # Remaining sonorants / laterals / glottal {ŋ, ɲ, ʎ, ɬ, ɮ, ɦ}
    _assign_family(
        "ŋ",
        {
            "readable": ["ng", "ŋ", "ṅ", "ň"],
            "diacritic_compact": ["ŋ", "ṅ", "ň"],
            "ascii_only": ["ng", "nq", "nh"],
        },
        "velar nasal",
    )
    _assign_family(
        "ɲ",
        {"readable": ["ny", "ñ", "ń", "ň"], "diacritic_compact": ["ñ", "ń", "ň"], "ascii_only": ["ny", "nj", "nh"]},
        "palatal nasal",
    )
    _assign_family(
        "ʎ",
        {"readable": ["ly", "ĺ", "ł", "ľ"], "diacritic_compact": ["ĺ", "ľ", "ļ"], "ascii_only": ["ly", "lj", "lh"]},
        "palatal lateral",
    )
    # Palatal stops: fallback for /c/ if bare 'c' was occupied, and voiced /ɟ/ (j -> gy -> ǵ -> ģ -> ď)
    _assign_family(
        "c",
        {"readable": ["c", "ky", "ty", "ḱ", "ť"], "diacritic_compact": ["c", "ḱ", "ť"], "ascii_only": ["c", "ky", "ty"]},
        "voiceless palatal stop",
    )
    _assign_family(
        "ɟ",
        {"readable": ["j", "gy", "ǵ", "ģ", "ď"], "diacritic_compact": ["j", "ǵ", "ģ", "ď"], "ascii_only": ["j", "gy", "gj", "dy"]},
        "voiced palatal stop",
    )

    # Lateral fricatives {ɬ, ɮ}: follow bare l -> ll (when no geminate/other l-fricative) -> lh -> ł -> ļ -> dl
    l_siblings = {"l", "ʎ", "ɭ", "ʟ"}
    has_l_gem = "lː" in inv_set
    if "ɬ" in bc_set and "ɬ" not in assigned:
        other_l = bool((l_siblings | {"ɮ"}) & bc_set)
        if not other_l and "l" not in assigned.values():
            cands_ɬ = {"readable": ["l"], "diacritic_compact": ["l"], "ascii_only": ["l"]}
        else:
            cands_ɬ = {"readable": ["ll", "lh", "ł", "l̂"], "diacritic_compact": ["ł", "l̂", "ĺ"], "ascii_only": ["ll", "lh", "lq"]}
        _assign_family("ɬ", cands_ɬ, "voiceless lateral fricative")
    if "ɮ" in bc_set and "ɮ" not in assigned:
        other_l = bool((l_siblings | {"ɬ"}) & bc_set)
        if not other_l and "l" not in assigned.values():
            cands_ɮ = {"readable": ["l"], "diacritic_compact": ["l"], "ascii_only": ["l"]}
        elif "ɬ" not in bc_set and not has_l_gem:
            cands_ɮ = {"readable": ["ll", "lh", "ł", "ļ", "dl"], "diacritic_compact": ["ł", "ļ"], "ascii_only": ["ll", "lh", "lz", "dl"]}
        else:
            cands_ɮ = {"readable": ["lh", "ł", "ļ", "dl"], "diacritic_compact": ["ł", "ļ"], "ascii_only": ["lh", "lz", "dl"]}
        _assign_family("ɮ", cands_ɮ, "voiced lateral fricative")

    # Retroflexes {ʈ, ɖ, ʂ, ʐ, ɳ, ɭ}: bare letter -> r+C (when collision-free) -> underdot
    for r_phone, r_plain, r_digraph, r_dot in (
        ("ʈ", "t", "rt", "ṭ"),
        ("ɖ", "d", "rd", "ḍ"),
        ("ʂ", "s", "rs", "ṣ"),
        ("ʐ", "z", "rz", "ẓ"),
        ("ɳ", "n", "rn", "ṇ"),
        ("ɭ", "l", "rl", "ḷ"),
    ):
        if r_phone in bc_set and r_phone not in assigned:
            if r_plain not in bc_set and r_plain not in assigned.values():
                r_cands = {"readable": [r_plain, r_dot], "diacritic_compact": [r_plain, r_dot], "ascii_only": [r_plain]}
            else:
                r_cands = {
                    "readable": [r_digraph, r_dot],
                    "diacritic_compact": [r_dot],
                    "ascii_only": [r_digraph, r_plain + "x", r_plain + "q"],
                }
            _assign_family(r_phone, r_cands, f"retroflex /{r_phone}/")

    # Retroflex affricates & additional world affricates (all with tie-bar-free fallbacks)
    if not ("t͡ʃ" in bc_set or "d͡ʒ" in bc_set):
        _assign_family(
            "t͡ʂ",
            {"readable": ["ch", "č", "ṭṣ", "ĉ", "ċ"], "diacritic_compact": ["č", "ṭṣ", "ĉ", "ċ"], "ascii_only": ["ch", "tx", "tsch"]},
            "retroflex affricate",
        )
        _assign_family(
            "d͡ʐ",
            {"readable": ["j", "dj", "ḍẓ", "ĵ", "ǯ"], "diacritic_compact": ["ḍẓ", "dž", "ĵ", "ǯ"], "ascii_only": ["j", "dx", "dzh"]},
            "voiced retroflex affricate",
        )
    else:
        _assign_family(
            "t͡ʂ",
            {"readable": ["ṭṣ", "ĉ", "ċ", "č"], "diacritic_compact": ["ṭṣ", "ĉ", "ċ"], "ascii_only": ["rtsh", "tsch", "tx"]},
            "retroflex affricate",
        )
        _assign_family(
            "d͡ʐ",
            {"readable": ["ḍẓ", "ĵ", "ǯ", "ż"], "diacritic_compact": ["ḍẓ", "ĵ", "ǯ"], "ascii_only": ["rdzh", "dzh", "dx"]},
            "voiced retroflex affricate",
        )
    _assign_family(
        "k͡x",
        {"readable": ["kx", "kh", "ǩ", "ķ", "k̂"], "diacritic_compact": ["kx", "ǩ", "ķ", "k̂"], "ascii_only": ["kx", "kh", "kq"]},
        "velar affricate",
    )
    _assign_family(
        "q͡χ",
        {"readable": ["qx", "qh", "q̌", "q̂"], "diacritic_compact": ["qx", "q̌", "q̂"], "ascii_only": ["qx", "qh", "qk"]},
        "uvular affricate",
    )
    _assign_family(
        "t͡ɬ",
        {"readable": ["tl", "tł", "ŧ", "ţ", "t̂"], "diacritic_compact": ["tł", "ŧ", "ţ", "t̂"], "ascii_only": ["tl", "thl", "tll"]},
        "lateral affricate",
    )
    _assign_family(
        "d͡ɮ",
        {"readable": ["dl", "dł", "đ", "ḑ", "d̂"], "diacritic_compact": ["dł", "đ", "ḑ", "d̂"], "ascii_only": ["dl", "dhl", "dll"]},
        "voiced lateral affricate",
    )
    _assign_family(
        "b͡v",
        {"readable": ["bv", "ƀ", "b̂", "b̌"], "diacritic_compact": ["bv", "ƀ", "b̂", "b̌"], "ascii_only": ["bv", "bh", "bw"]},
        "labiodental affricate",
    )

    # Labiodental nasal /ɱ/: bare 'm' -> 'ṁ' (never 'mf')
    if "ɱ" in bc_set and "ɱ" not in assigned:
        if "m" not in bc_set and "m" not in assigned.values():
            m_cands = {"readable": ["m"], "diacritic_compact": ["m"], "ascii_only": ["m"]}
        else:
            m_cands = {"readable": ["ṁ", "ṃ", "m̌"], "diacritic_compact": ["ṁ", "ṃ", "m̌"], "ascii_only": ["mh", "mv", "mq"]}
        _assign_family("ɱ", m_cands, "labiodental nasal")

    # Labial-palatal approximant /ɥ/: bare 'w' -> wy -> ẅ
    if "ɥ" in bc_set and "ɥ" not in assigned:
        if "w" not in bc_set and "w" not in assigned.values():
            w_cands = {"readable": ["w"], "diacritic_compact": ["w"], "ascii_only": ["w"]}
        else:
            w_cands = {"readable": ["wy", "ẅ", "ÿ", "ŵ"], "diacritic_compact": ["ẅ", "ÿ", "ŵ"], "ascii_only": ["wy", "yw", "wq"]}
        _assign_family("ɥ", w_cands, "labial-palatal approximant")

    # Uvulars, pharyngeals, labials, laterals, implosives, clicks
    if "ɢ" in bc_set and "ɢ" not in assigned:
        g_cands = (
            {"readable": ["g", "gh", "ġ", "ğ", "ǧ"], "diacritic_compact": ["ġ", "ğ", "ǧ"], "ascii_only": ["g", "gh", "gx", "gq"]}
            if ("g" not in bc_set and "ɡ" not in bc_set)
            else {"readable": ["gh", "ġ", "ğ", "ǧ"], "diacritic_compact": ["ġ", "ğ", "ǧ"], "ascii_only": ["gh", "gx", "gq"]}
        )
        _assign_family("ɢ", g_cands, "voiced uvular stop")
    if "ɴ" in bc_set and "ɴ" not in assigned:
        n_cands = (
            {"readable": ["n", "nq", "ṅ", "ṇ", "n̂"], "diacritic_compact": ["n", "ṅ", "ṇ"], "ascii_only": ["n", "nq", "nx"]}
            if "n" not in bc_set
            else {"readable": ["nq", "ṅ", "ṇ", "n̂"], "diacritic_compact": ["ṅ", "ṇ", "n̂"], "ascii_only": ["nq", "nh", "nx"]}
        )
        _assign_family("ɴ", n_cands, "uvular nasal")
    _assign_family("ʙ", {"readable": ["bb", "ḅ", "b̌"], "diacritic_compact": ["ḅ", "b̌"], "ascii_only": ["bb", "bx", "bq"]}, "bilabial trill")
    if "ⱱ" in bc_set and "ⱱ" not in assigned:
        _assign_family(
            "ⱱ",
            {"readable": ["v", "vr", "ṿ", "v̌"], "diacritic_compact": ["ṿ", "v̌"], "ascii_only": ["v", "vr", "vx"]}
            if "v" not in bc_set
            else {"readable": ["vr", "ṿ", "v̌"], "diacritic_compact": ["ṿ", "v̌"], "ascii_only": ["vr", "vx", "vq"]},
            "labiodental flap",
        )
    if "ʋ" in bc_set and "ʋ" not in assigned:
        free_vw = "v" if ("v" not in bc_set and "v" not in assigned.values()) else ("w" if ("w" not in bc_set and "w" not in assigned.values()) else None)
        _assign_family(
            "ʋ",
            {
                "readable": [free_vw] if free_vw else ["vh", "ṿ", "v̌", "w̌"],
                "diacritic_compact": [free_vw] if free_vw else ["ṿ", "v̌", "w̌"],
                "ascii_only": [free_vw] if free_vw else ["vh", "vx", "vq"],
            },
            "labiodental approximant",
        )
    if "ɰ" in bc_set and "ɰ" not in assigned:
        _assign_family(
            "ɰ",
            {"readable": ["w", "gh", "ẅ", "ŵ"], "diacritic_compact": ["w", "ẅ", "ŵ"], "ascii_only": ["w", "gh", "wx"]}
            if "w" not in bc_set
            else {"readable": ["gh", "ẅ", "ğ", "ŵ", "w̌"], "diacritic_compact": ["ẅ", "ğ", "ŵ", "w̌"], "ascii_only": ["gh", "wx", "wq"]},
            "velar approximant",
        )
    _assign_family("ʍ", {"readable": ["wh", "hw", "ẁ", "w̌"], "diacritic_compact": ["ẁ", "w̌", "ʍ"], "ascii_only": ["wh", "hw", "wq"]}, "voiceless labial-velar fricative")
    if "ʟ" in bc_set and "ʟ" not in assigned:
        _assign_family(
            "ʟ",
            {"readable": ["l", "lh", "ł", "ľ"], "diacritic_compact": ["l", "ł", "ľ"], "ascii_only": ["l", "lh", "lx"]}
            if "l" not in bc_set
            else {"readable": ["lh", "ł", "ḷ", "ľ", "l̂"], "diacritic_compact": ["ł", "ḷ", "ľ", "l̂"], "ascii_only": ["lh", "lx", "lq"]},
            "velar lateral",
        )
    if "ħ" in bc_set and "ħ" not in assigned:
        _assign_family(
            "ħ",
            {"readable": ["h", "hh", "ḥ", "ĥ"], "diacritic_compact": ["h", "ḥ", "ĥ"], "ascii_only": ["h", "hh", "hx"]}
            if "h" not in bc_set
            else {"readable": ["hh", "ḥ", "ĥ", "ħ"], "diacritic_compact": ["ḥ", "ĥ", "ħ"], "ascii_only": ["hh", "hx", "hq"]},
            "voiceless pharyngeal fricative",
        )
    # Voiced pharyngeal /ʕ/: "'" (when free) -> Option 1 (ĥ -> ĝ -> ğ) -> Option 3 (gh) -> Option 2 (c)
    pharyng_apos_free = (
        "'" not in assigned.values()
        and not has_contrastive_ejectives
        and not (has_contrastive_aspiration and (style == "diacritic_compact" or "h" in bc_set))
    )
    if "ʕ" in bc_set and "ʕ" not in assigned:
        c_free_for_ph = "c" not in reserved_single_letters and "t͡s" not in bc_set and "t͡ʃ" not in bc_set
        if style == "ascii_only":
            cands_ph_ascii = (
                (["'"] if pharyng_apos_free else [])
                + ["gh"]
                + (["C", "H"] if capitalisation == "none" else [])
                + (["c"] if c_free_for_ph else [])
                + ["hq", "gx"]
            )
            cands_ph = {"readable": [], "diacritic_compact": [], "ascii_only": cands_ph_ascii}
        else:
            cands_ph = {
                "readable": (["'"] if pharyng_apos_free else []) + ["ĥ", "ĝ", "ğ", "gh"] + (["c"] if c_free_for_ph else []) + ["ȟ", "g̣"],
                "diacritic_compact": (["'"] if pharyng_apos_free else []) + ["ĥ", "ĝ", "ğ"] + (["c"] if c_free_for_ph else []) + ["gh", "ȟ", "g̣"],
                "ascii_only": [],
            }
        _assign_family("ʕ", cands_ph, "voiced pharyngeal fricative")

    # Implosives {ɓ, ɗ, ᶑ, ʄ, ɠ, ʛ}: Option A uniform bare -> digraph -> circumflex -> caron -> stroked (đ) -> macron
    for imp, plain, dig, diac_seq in (
        ("ɓ", "b", "bh", ["b̂", "b̌", "ƀ", "b̄"]),
        ("ɗ", "d", "dh", ["d̂", "ď", "đ", "d̄"]),
        ("ᶑ", "d", "dh", ["ḍ", "ď", "đ", "d̄"]),
        ("ʄ", "j", "jh", ["ĵ", "ǰ", "ɉ", "j̄"]),
        ("ɠ", "g", "gh", ["ĝ", "ǧ", "ǥ", "ḡ"]),
        ("ʛ", "q", "qh", ["q̂", "q̌", "q̄", "q̱"]),
    ):
        if imp in bc_set and imp not in assigned:
            plain_free = plain not in bc_set and plain not in assigned.values()
            _assign_family(
                imp,
                {
                    "readable": ([plain] if plain_free else []) + [dig] + diac_seq,
                    "diacritic_compact": ([plain] if plain_free else []) + diac_seq,
                    "ascii_only": ([plain] if plain not in bc_set else []) + [dig, plain + "q"],
                },
                f"implosive /{imp}/",
            )

    # Clicks {ǀ, ǃ, ǁ, ǂ, ʘ}: uniform bare -> ('tc' for ǂ) -> apostrophe -> overdot -> underdot -> caron -> circumflex -> acute -> grave -> tail -> cedilla
    _click_accents = [
        "\u0307",  # overdot
        "\u0323",  # underdot
        "\u030c",  # caron
        "\u0302",  # circumflex
        "\u0301",  # acute
        "\u0300",  # grave
        "\u0328",  # tail (ogonek)
        "\u0327",  # cedilla
    ]
    asp_uses_dot = has_contrastive_aspiration and has_contrastive_ejectives and (style == "diacritic_compact" or "h" in bc_set)
    asp_uses_apos = has_contrastive_aspiration and not has_contrastive_ejectives and (style == "diacritic_compact" or "h" in bc_set)
    asp_dot_bases = (
        {b for _, (b, f) in decomposed_inv if f["sg"] and b in bc_set and _has_unmarked_pair(b, f, "sg")}
        if asp_uses_dot
        else set()
    )
    asp_apos_bases = (
        {b for _, (b, f) in decomposed_inv if f["sg"] and b in bc_set and _has_unmarked_pair(b, f, "sg")}
        if asp_uses_apos
        else set()
    )
    for clk, base in (("ǀ", "c"), ("ǃ", "q"), ("ǁ", "x"), ("ǂ", "t"), ("ʘ", "p"), ("‼", "q")):
        if clk in bc_set and clk not in assigned:
            bare_ok = base not in reserved_single_letters and base not in bc_set
            apos_ok = not has_contrastive_ejectives and base not in asp_apos_bases
            acc_list = [
                unicodedata.normalize("NFC", base + m)
                for m in _click_accents
                if not (m == "\u0307" and base in asp_dot_bases)
            ]
            _assign_family(
                clk,
                {
                    "readable": ([base] if bare_ok else []) + (["tc"] if clk == "ǂ" else []) + ([base + "'"] if apos_ok else []) + acc_list,
                    "diacritic_compact": ([base] if bare_ok else []) + acc_list,
                    "ascii_only": ([base] if bare_ok else []) + (["tc"] if clk == "ǂ" else []) + ([base + "'"] if apos_ok else []) + [base + "k", base + "q"],
                },
                f"click /{clk}/",
            )
    if "ɦ" in bc_set and "ɦ" not in assigned:
        cands = (
            {"readable": ["h", "hh", "ĥ", "ɦ"], "diacritic_compact": ["h", "ĥ", "ɦ"], "ascii_only": ["h", "hh"]}
            if "h" not in bc_set
            else {"readable": ["hh", "ĥ", "ḣ", "ɦ"], "diacritic_compact": ["ĥ", "ḣ", "ɦ"], "ascii_only": ["hh", "hx", "hv"]}
        )
        _assign_family("ɦ", cands, "breathy glottal")

    # Extended epiglottal, lateral, co-articulated & simultaneous fricative segments
    _q_free = "q" not in bc_set and "q" not in reserved_single_letters
    _h_free = "h" not in bc_set
    _l_free = "l" not in bc_set
    for sym, cands, label in (
        (
            "ʡ",
            {
                "readable": (["q"] if _q_free else []) + ["qh", "q̇", "q̣", "q̂", "q̌", "q̄", "q̱"],
                "diacritic_compact": (["q"] if _q_free else []) + ["q̇", "q̣", "q̂", "q̌", "q̄", "q̱"],
                "ascii_only": (["q"] if _q_free else []) + ["qh", "qq", "qx"],
            },
            "epiglottal plosive",
        ),
        (
            "ʜ",
            {
                "readable": (["h"] if _h_free else []) + ["hh", "ḥ", "ḫ", "ḧ", "ȟ", "h̄", "ẖ"],
                "diacritic_compact": (["h"] if _h_free else []) + ["ḥ", "ḫ", "ḧ", "ȟ", "h̄", "ẖ"],
                "ascii_only": (["h"] if _h_free else []) + ["hh", "hx", "hq", "hv"],
            },
            "voiceless epiglottal fricative",
        ),
        (
            "ʢ",
            {
                "readable": ["gh", "ğ", "ġ", "g̣", "ǧ", "ḡ", "g̱", "č", "c̣"],
                "diacritic_compact": ["ğ", "ġ", "g̣", "ǧ", "ḡ", "g̱", "č", "c̣"],
                "ascii_only": ["gh", "gq", "gx", "cq"],
            },
            "voiced epiglottal fricative",
        ),
        (
            "ɺ",
            {
                "readable": (["l"] if _l_free else []) + ["rl", "lr", "ĺ", "ľ", "ļ", "ľ", "l̇", "l̄", "ř", "ṛ"],
                "diacritic_compact": (["l"] if _l_free else []) + ["ĺ", "ľ", "ļ", "ľ", "l̇", "l̄", "ř", "ṛ"],
                "ascii_only": (["l"] if _l_free else []) + ["rl", "lr", "lx", "lq"],
            },
            "alveolar lateral flap",
        ),
        (
            "ɫ",
            {
                "readable": (["l"] if _l_free else []) + ["ł", "lh", "ḷ", "l̄", "ḻ", "l̂", "l̃", "ľ"],
                "diacritic_compact": (["l"] if _l_free else []) + ["ł", "ḷ", "l̄", "ḻ", "l̂", "l̃", "ľ"],
                "ascii_only": (["l"] if _l_free else []) + ["lw", "lh", "lx", "lq"],
            },
            "velarised alveolar lateral",
        ),
        (
            "ɧ",
            {
                "readable": ["sj", "sh", "ŝ", "ş", "ṣ", "s̃", "s̄", "s̱", "x̌", "x̣"],
                "diacritic_compact": ["ŝ", "ş", "ṣ", "s̃", "s̄", "s̱", "x̌", "x̣"],
                "ascii_only": ["sj", "sx", "sq", "xq"],
            },
            "voiceless palatal-velar fricative",
        ),
        (
            "k͡p",
            {
                "readable": ["kp", "ǩ", "ķ", "ḳ", "k̄", "ḵ", "p̌", "p̣"],
                "diacritic_compact": ["ǩ", "ķ", "ḳ", "k̄", "ḵ", "p̌", "p̣"],
                "ascii_only": ["kp", "kx", "kq", "px"],
            },
            "voiceless labial-velar plosive",
        ),
        (
            "ɡ͡b",
            {
                "readable": ["gb", "ǧ", "ģ", "g̣", "ḡ", "g̱", "b̌", "ḅ"],
                "diacritic_compact": ["ǧ", "ģ", "g̣", "ḡ", "g̱", "b̌", "ḅ"],
                "ascii_only": ["gb", "gx", "gq", "bx"],
            },
            "voiced labial-velar plosive",
        ),
        (
            "ŋ͡m",
            {
                "readable": ["nm", "ngm", "m̌", "ṁ", "ṃ", "m̄", "m̱", "n̄", "ṉ"],
                "diacritic_compact": ["m̌", "ṁ", "ṃ", "m̄", "m̱", "n̄", "ṉ"],
                "ascii_only": ["nm", "mx", "mq", "nx"],
            },
            "labial-velar nasal",
        ),
    ):
        if sym in bc_set and sym not in assigned:
            _assign_family(sym, cands, label)

    # Any remaining exotic consonants
    for c in base_consonants:
        if c not in assigned:
            static_cand = _DEFAULT_IPA_TO_ORTHO.get(c, "")
            cands = [static_cand] if static_cand and not _is_raw_ipa_grapheme(static_cand) else []
            cand, src, why = _pick(c, cands)
            _record(c, cand, src, f"consonant mapping ({why})")

    # Track vowels that have *contrastive* length/nasality so they preferentially own plain letters
    vowel_supra_count: dict[str, int] = {}
    for _, (bp, feats) in decomposed_inv:
        if (feats["long"] and _has_unmarked_pair(bp, feats, "long")) or (
            feats["nasalised"] and _has_unmarked_pair(bp, feats, "nasalised")
        ):
            vowel_supra_count[bp] = vowel_supra_count.get(bp, 0) + 1

    # Pass 1: Assign primary plain base letters (a, e, i, o, u) across ALL vowel zones first
    # so Pass 2 digraph checks (like ae, oe) see every zone's plain vowel!
    assigned_zone_vowels: set[str] = set()
    secondary_queue: list[str] = []
    for base_letter, zone_members in _VOWEL_ZONES:
        present = [v for v in zone_members if v in bv_set and v not in assigned]
        if not present:
            continue
        if len(present) == 1:
            only_v = present[0]
            assigned_zone_vowels.add(only_v)
            _record(
                only_v,
                base_letter,
                "adaptive_primary",
                "solo zone vowel" if only_v != base_letter else "core vowel",
            )
            continue

        # Multi-member zone: prefer members with contrastive length/nasality, then zone order
        winner = max(
            present,
            key=lambda v: (1 if vowel_supra_count.get(v, 0) > 0 else 0, -zone_members.index(v)),
        )
        assigned_zone_vowels.add(winner)
        _record(winner, base_letter, "adaptive_primary", "primary zone vowel")
        for sec in present:
            if sec != winner:
                assigned_zone_vowels.add(sec)
                secondary_queue.append(sec)

    # Pass 1.5: Assign front rounded vowels {y, ø, œ, ʏ, ɶ} BEFORE rarer central/back secondaries
    if "y" in bv_set and "y" not in assigned:
        y_cands = (
            ["y", "yu", "ue", "yh"]
            if style == "ascii_only"
            else (["y", "ü", "ŷ", "ÿ"] if "y" not in assigned.values() else ["ü", "ŷ", "ÿ"])
        )
        cand, src, why = _pick("y", _prioritise_vowel_cands(y_cands))
        _record("y", cand, src, why)
    if "ø" in bv_set and "ø" not in assigned:
        ø_cands = (
            ["oe", "eu", "oq"]
            if style == "ascii_only"
            else (["ö", "ø", "ő"] if style == "diacritic_compact" else ["oe", "ö", "ø", "ő"])
        )
        cand, src, why = _pick("ø", _prioritise_vowel_cands(ø_cands))
        _record("ø", cand, src, why)
    if "œ" in bv_set and "œ" not in assigned:
        œ_cands = (
            ["oe", "eu", "ox", "oq"]
            if style == "ascii_only"
            else (["ő", "œ", "ö", "ŏ"] if style == "diacritic_compact" else ["oe", "ő", "ö", "œ", "ŏ"])
        )
        cand, src, why = _pick("œ", _prioritise_vowel_cands(œ_cands))
        _record("œ", cand, src, why)
    if "ʏ" in bv_set and "ʏ" not in assigned:
        ʏ_cands = ["yh", "yu", "yq"] if style == "ascii_only" else ["ÿ", "ü", "ŷ", "ỳ"]
        cand, src, why = _pick("ʏ", _prioritise_vowel_cands(ʏ_cands))
        _record("ʏ", cand, src, why)
    if "ɶ" in bv_set and "ɶ" not in assigned:
        ɶ_cands = (
            ["oe", "ae", "ox", "oq"]
            if style == "ascii_only"
            else (["ö", "ő", "œ", "ŏ", "ǒ"] if style == "diacritic_compact" else ["ö", "ä", "ő", "œ", "ŏ", "ǒ"])
        )
        cand, src, why = _pick("ɶ", _prioritise_vowel_cands(ɶ_cands))
        _record("ɶ", cand, src, why)

    # Pass 2: Assign secondary zone vowels with all plain + front-rounded vowels anchored
    for sec in secondary_queue:
        if sec in assigned:
            continue
        sec_cands = _SECONDARY_VOWEL_CANDIDATES.get(sec, {}).get(style, [sec])
        if reserved_prosody_marks and style != "ascii_only":
            extra_safe = [
                unicodedata.normalize("NFC", _latin_anchor_for_phone(sec) + mk)
                for mk in ("\u0308", "\u0328", "\u0323", "\u030a", "\u0307")
                if mk not in reserved_prosody_marks
            ]
            if style == "readable":
                extra_safe = [f"{_latin_anchor_for_phone(sec)}h"] + extra_safe
            merged_cands = list(sec_cands) + [c for c in extra_safe if c not in sec_cands]
            cand, src, why = _pick(sec, _prioritise_vowel_cands(merged_cands))
        else:
            cand, src, why = _pick(sec, list(sec_cands))
        _record(sec, cand, src, f"vowel zone split ({why})")

    for v in base_vowels:
        if v not in assigned and v not in assigned_zone_vowels:
            static_v = _DEFAULT_IPA_TO_ORTHO.get(v, "")
            cands = [static_v] if static_v and not _is_raw_ipa_grapheme(static_v) else []
            cand, src, why = _pick(v, cands)
            _record(v, cand, src, f"vowel mapping ({why})")

    # ── Phase 3: Contrastive Suprasegmentals & Secondary Features ──────────────────────
    feature_strategies: dict[str, str] = {}

    # 1. Vowel length (ː / ːː)
    long_vowels = [
        (p, b, f)
        for p, (b, f) in decomposed_inv
        if (f["long"] and b in bv_set and _has_unmarked_pair(b, f, "long"))
        or (f.get("overlong") and b in bv_set)
    ]
    if long_vowels:
        # Fix B1-15: avoid macron whenever ANY above-base prosody diacritics are active
        # (tone, pitch_accent, pitch_drop, stress:diacritics), even in readable mode with hiatus.
        avoid_macron_for_prosody = bool(reserved_prosody_marks)
        can_double_v = style != "diacritic_compact" or avoid_macron_for_prosody
        if can_double_v and not avoid_macron_for_prosody:
            for _, vb, _ in long_vowels:
                bg = assigned.get(vb, vb)
                # Doubled vowel collides if hiatus is allowed or if gg already used by another phoneme
                if phono.can_sequence_occur(vb, vb, eng):
                    can_double_v = False
                    break
                if _collides(bg + bg, vb + "\u02d0", assigned, phono, eng, capitalisation) is not None:
                    can_double_v = False
                    break
        elif can_double_v and avoid_macron_for_prosody:
            # Prosody diacritics conflict with macron above-base; prefer doubled vowels unless
            # the doubled grapheme literally duplicates another phoneme's spelling.
            used_other = {
                _norm_for_case(g, capitalisation) for g in assigned.values()
            }
            for _, vb, _ in long_vowels:
                bg = assigned.get(vb, vb)
                if _norm_for_case(bg + bg, capitalisation) in used_other:
                    can_double_v = False
                    break
        if can_double_v:
            feature_strategies["vowel_length"] = "doubled"
        elif style == "ascii_only" or avoid_macron_for_prosody:
            feature_strategies["vowel_length"] = "colon"
        else:
            feature_strategies["vowel_length"] = "macron"

    if phonology.prosody.system != "stress" or phonology.prosody.orthography_marking != "auto":
        feature_strategies["prosody_orthography"] = (
            f"{phonology.prosody.system}:{eff_prosody_marking}"
        )

    # 2. Contrastive Ejectives (Cʼ) & Consonant Aspiration (Cʰ)
    ej_cons = [
        (p, b, f)
        for p, (b, f) in decomposed_inv
        if f["ejective"] and b in bc_set and _has_unmarked_pair(b, f, "ejective")
    ]
    if ej_cons:
        # Fix B1-17: avoid colliding ejective "'" with /ʔ/ -> "'"
        glottal_uses_apos = _norm_for_case(assigned.get("ʔ", ""), capitalisation) == "'"
        apos_ej_ok = not glottal_uses_apos and all(
            _collides(assigned.get(cb, cb) + "'", p, assigned, phono, eng, capitalisation) is None
            for p, cb, _ in ej_cons
        )
        if apos_ej_ok:
            feature_strategies["ejective"] = "apostrophe"
        elif style == "ascii_only":
            feature_strategies["ejective"] = "ascii_quote"
        else:
            feature_strategies["ejective"] = "modifier_apostrophe"

    asp_cons = [
        (p, b, f)
        for p, (b, f) in decomposed_inv
        if f["sg"] and b in bc_set and _has_unmarked_pair(b, f, "sg")
    ]
    if asp_cons:
        def _asp_apos_ok() -> bool:
            if ej_cons:
                return False
            return all(
                _collides(assigned.get(cb, cb) + "'", p, assigned, phono, eng, capitalisation) is None
                for p, cb, _ in asp_cons
            )

        fallback_asp = (
            "apostrophe"
            if _asp_apos_ok()
            else ("ascii_quote" if style == "ascii_only" else "dot_above")
        )
        if style == "diacritic_compact":
            feature_strategies["aspiration"] = fallback_asp
        else:
            h_ok = True
            for p, cb, _ in asp_cons:
                bg = assigned.get(cb, cb)
                cand_h = bg + "h"
                if _collides(cand_h, p, assigned, phono, eng, capitalisation) is not None:
                    h_ok = False
                    break
            feature_strategies["aspiration"] = "trailing_h" if h_ok else fallback_asp

    # 3. Contrastive Consonant Palatalisation (Cʲ)
    pal_cons = [
        (p, b, f)
        for p, (b, f) in decomposed_inv
        if f["palatalised"] and b in bc_set and _has_unmarked_pair(b, f, "palatalised")
    ]
    if pal_cons:
        if style == "diacritic_compact":
            feature_strategies["palatalisation"] = "acute"
        else:
            y_ok = True
            for p, cb, _ in pal_cons:
                bg = assigned.get(cb, cb)
                if _collides(bg + "y", p, assigned, phono, eng, capitalisation) is not None:
                    y_ok = False
                    break
            if y_ok:
                feature_strategies["palatalisation"] = "trailing_y"
            elif style == "ascii_only":
                j_ok = all(
                    _collides(assigned.get(cb, cb) + "j", p, assigned, phono, eng, capitalisation) is None
                    for p, cb, _ in pal_cons
                )
                feature_strategies["palatalisation"] = "trailing_j" if j_ok else "ascii_apostrophe"
            else:
                feature_strategies["palatalisation"] = "acute"

    # 4. Contrastive Consonant Labialisation (Cʷ)
    lab_cons = [
        (p, b, f)
        for p, (b, f) in decomposed_inv
        if f["labialised"] and b in bc_set and _has_unmarked_pair(b, f, "labialised")
    ]
    if lab_cons:
        if style == "diacritic_compact":
            feature_strategies["labialisation"] = "ring_above"
        else:
            w_ok = True
            for p, cb, _ in lab_cons:
                bg = assigned.get(cb, cb)
                if _collides(bg + "w", p, assigned, phono, eng, capitalisation) is not None:
                    w_ok = False
                    break
            if w_ok:
                feature_strategies["labialisation"] = "trailing_w"
            elif style == "ascii_only":
                u_ok = all(
                    _collides(assigned.get(cb, cb) + "u", p, assigned, phono, eng, capitalisation) is None
                    for p, cb, _ in lab_cons
                )
                feature_strategies["labialisation"] = "trailing_u" if u_ok else "ascii_apostrophe"
            else:
                feature_strategies["labialisation"] = "ring_above"

    # 5. Vowel Nasalisation (̃): trailing n -> trailing h -> tilde (strictly series-uniform)
    nas_vowels = [
        (p, b, f)
        for p, (b, f) in decomposed_inv
        if f["nasalised"] and b in bv_set and _has_unmarked_pair(b, f, "nasalised")
    ]
    if nas_vowels:
        if style == "diacritic_compact":
            feature_strategies["nasalisation"] = "tilde"
        else:
            n_free = not _grapheme_contains_letter(assigned, "n")
            if n_free:
                n_ok = all(
                    _collides(assigned.get(vb, vb) + "n", p, assigned, phono, eng, capitalisation) is None
                    for p, vb, _ in nas_vowels
                )
            else:
                n_ok = False

            if n_ok:
                feature_strategies["nasalisation"] = "trailing_n"
            else:
                h_free = (
                    not _grapheme_contains_letter(assigned, "h")
                    and feature_strategies.get("aspiration") != "trailing_h"
                )
                h_ok = h_free and all(
                    _collides(assigned.get(vb, vb) + "h", p, assigned, phono, eng, capitalisation) is None
                    for p, vb, _ in nas_vowels
                )
                if h_ok:
                    feature_strategies["nasalisation"] = "trailing_h"
                elif style == "ascii_only":
                    feature_strategies["nasalisation"] = "ascii_tilde"
                elif reserved_prosody_marks:
                    # Channel C ogonek keeps Channel B exclusively reserved for prosody diacritics
                    feature_strategies["nasalisation"] = "ogonek"
                else:
                    feature_strategies["nasalisation"] = "tilde"

    # 6. Consonant Gemination (Cː)
    gem_cons = [
        (p, b, f)
        for p, (b, f) in decomposed_inv
        if f["long"] and b in bc_set and _has_unmarked_pair(b, f, "long")
    ]
    if gem_cons:
        feature_strategies["gemination"] = "doubled"

    # 7. Devoiced Sonorants / Consonants (C̥) — Fix B1-16
    dev_cons = [
        (p, b, f)
        for p, (b, f) in decomposed_inv
        if f.get("devoiced") and b in bc_set and _has_unmarked_pair(b, f, "devoiced")
    ]
    if dev_cons:
        if style == "diacritic_compact":
            feature_strategies["devoicing"] = "ring_below"
        else:
            lead_ok = all(
                _collides("h" + assigned.get(cb, cb), p, assigned, phono, eng, capitalisation) is None
                for p, cb, _ in dev_cons
            )
            if lead_ok:
                feature_strategies["devoicing"] = "leading_h"
            elif style == "ascii_only":
                trail_ok = all(
                    _collides(assigned.get(cb, cb) + "h", p, assigned, phono, eng, capitalisation) is None
                    for p, cb, _ in dev_cons
                )
                feature_strategies["devoicing"] = "trailing_h" if trail_ok else "ascii_apostrophe"
            else:
                feature_strategies["devoicing"] = "ring_below"

    # Materialise every modified phoneme in inventory
    for p, (bp, feats) in decomposed_inv:
        if p in assigned:
            continue
        base_graph = assigned.get(bp, bp)
        active_feats = dict(feats)
        omitted: list[str] = []

        if feats["long"]:
            is_vowel = bp in bv_set or bool(eng.get_features(bp).get("syl"))
            feat_label = "long" if is_vowel else "gemination"
            strat_key = "vowel_length" if is_vowel else "gemination"
            if strat_key not in feature_strategies or not _has_unmarked_pair(bp, feats, "long"):
                active_feats["long"] = False
                omitted.append(feat_label)
        if feats.get("overlong"):
            is_vowel_ol = bp in bv_set or bool(eng.get_features(bp).get("syl"))
            if is_vowel_ol:
                if "vowel_length" not in feature_strategies:
                    active_feats["overlong"] = False
                    omitted.append("overlong")
            else:
                active_feats["overlong"] = False
                active_feats["long"] = True
        if feats["nasalised"] and (
            "nasalisation" not in feature_strategies or not _has_unmarked_pair(bp, feats, "nasalised")
        ):
            active_feats["nasalised"] = False
            omitted.append("nasalisation")
        if feats["sg"] and (
            "aspiration" not in feature_strategies or not _has_unmarked_pair(bp, feats, "sg")
        ):
            active_feats["sg"] = False
            omitted.append("aspiration")
        if feats["palatalised"] and (
            "palatalisation" not in feature_strategies
            or not _has_unmarked_pair(bp, feats, "palatalised")
        ):
            active_feats["palatalised"] = False
            omitted.append("palatalisation")
        if feats["labialised"] and (
            "labialisation" not in feature_strategies
            or not _has_unmarked_pair(bp, feats, "labialised")
        ):
            active_feats["labialised"] = False
            omitted.append("labialisation")
        if feats["ejective"] and (
            "ejective" not in feature_strategies
            or not _has_unmarked_pair(bp, feats, "ejective")
        ):
            active_feats["ejective"] = False
            omitted.append("ejective")
        if feats.get("devoiced") and (
            "devoicing" not in feature_strategies
            or not _has_unmarked_pair(bp, feats, "devoiced")
        ):
            active_feats["devoiced"] = False
            omitted.append("devoicing")

        if omitted and not any(active_feats.values()):
            _record(
                p,
                base_graph,
                "adaptive_primary",
                f"feature omitted: non-contrastive ({', '.join(omitted)})",
            )
            continue

        # Distinct diacritic-bearing base segments (e.g. p̪, t̼, θ̠, ʡ̆) must not collide with bare base
        if not omitted and not any(active_feats.values()) and p != bp and bp in assigned:
            cand_d, src_d, why_d = _pick(p, [])
            _record(p, cand_d, src_d, f"distinct diacritic segment ({why_d})")
            continue

        # Support ASCII q for labialised kʷ only if 'q' is neither assigned nor reserved
        if (
            style == "ascii_only"
            and active_feats.get("labialised")
            and not active_feats.get("sg")
            and not active_feats.get("palatalised")
            and bp == "k"
            and "q" not in reserved_single_letters
            and "q" not in assigned.values()
        ):
            _record(p, "q", "adaptive_primary", "unused ASCII 'q' for /kʷ/")
            continue

        is_vowel = bp in bv_set or bool(eng.get_features(bp).get("syl"))
        prosody_active = bool(reserved_prosody_marks) and is_vowel
        rendered = _compose_modified_grapheme(
            base_graph,
            active_feats,
            feature_strategies,
            style,
            is_vowel=is_vowel,
            prosody_active=prosody_active,
        )
        # Fix B1-13: collision-check EVERY stacked/modified output against ALL assigned graphemes
        # (including phonotactic sequence collisions such as k̊h == /kʷ/+/h/).
        def _has_exact_collision(cand_g: str) -> bool:
            cn = _norm_for_case(cand_g, capitalisation)
            return any(
                k != p and _norm_for_case(v, capitalisation) == cn
                for k, v in assigned.items()
            )

        def _has_collision(cand_g: str) -> bool:
            if active_feats.get("long") and not is_vowel:
                # Geminate consonants (e.g. kʷː -> kkw, tʲː -> tty) intentionally double the base;
                # only treat exact grapheme duplicates as collisions here.
                return _has_exact_collision(cand_g)
            return _collides(cand_g, p, assigned, phono, eng, capitalisation) is not None

        if _has_collision(rendered) or (
            _channel_violation(
                rendered,
                is_vowel=is_vowel,
                prosody_diacritics_active=prosody_active,
            )
            is not None
        ):
            alt_candidates: list[str] = []
            # Try explicit fallback strategies for whichever stacked features are active
            alt_strats_list: list[dict[str, str]] = []
            if active_feats.get("sg"):
                for a_fb in (("ascii_quote", "raised_h") if style == "ascii_only" else ("trailing_h", "dot_above", "raised_h", "ascii_quote")):
                    alt_strats_list.append({**feature_strategies, "aspiration": a_fb})
            if active_feats.get("labialised") and active_feats.get("sg"):
                alt_strats_list.append({
                    **feature_strategies,
                    "labialisation": "trailing_w" if style != "diacritic_compact" else "ring_above",
                    "aspiration": "trailing_h" if style != "ascii_only" else "ascii_quote",
                })
                alt_strats_list.append({
                    **feature_strategies,
                    "labialisation": "trailing_w",
                    "aspiration": "ascii_quote" if style == "ascii_only" else "raised_h",
                })
                alt_strats_list.append({
                    **feature_strategies,
                    "labialisation": "ring_above",
                    "aspiration": "raised_h",
                })
            if active_feats.get("palatalised") and active_feats.get("sg"):
                alt_strats_list.append({
                    **feature_strategies,
                    "palatalisation": "trailing_y" if style != "ascii_only" else "trailing_j",
                    "aspiration": "trailing_h" if style != "ascii_only" else "ascii_quote",
                })
                alt_strats_list.append({
                    **feature_strategies,
                    "palatalisation": "trailing_y" if style != "ascii_only" else "trailing_j",
                    "aspiration": "raised_h",
                })
            if active_feats.get("ejective"):
                for e_fb in ("ascii_quote", "exclamation") if style == "ascii_only" else ("modifier_apostrophe", "ascii_quote", "exclamation"):
                    alt_strats_list.append({**feature_strategies, "ejective": e_fb})
            if active_feats.get("palatalised"):
                for p_fb in ("trailing_j", "ascii_apostrophe") if style == "ascii_only" else ("trailing_y", "trailing_j", "acute"):
                    alt_strats_list.append({**feature_strategies, "palatalisation": p_fb})
            for a_strats in alt_strats_list:
                alt_candidates.append(
                    _compose_modified_grapheme(
                        base_graph,
                        active_feats,
                        a_strats,
                        style,
                        is_vowel=is_vowel,
                        prosody_active=prosody_active,
                    )
                )
            for ac in alt_candidates:
                if (
                    not _has_collision(ac)
                    and _channel_violation(
                        ac,
                        is_vowel=is_vowel,
                        prosody_diacritics_active=prosody_active,
                    )
                    is None
                ):
                    rendered = ac
                    break
            else:
                for ac in alt_candidates:
                    if not _has_exact_collision(ac):
                        rendered = ac
                        break

        applied_tags = [k for k, v in active_feats.items() if v]
        src_kind: Literal["adaptive_primary", "adaptive_fallback"] = (
            "adaptive_fallback"
            if any(
                feature_strategies.get(sk)
                in {"tilde", "apostrophe", "acute", "ring_above", "macron", "ascii_tilde", "ascii_apostrophe", "dot_above", "ascii_quote"}
                for sk in ("nasalisation", "aspiration", "palatalisation", "labialisation", "vowel_length")
            )
            else "adaptive_primary"
        )
        reason_parts = [f"contrastive {', '.join(applied_tags)}"]
        if omitted:
            reason_parts.append(f"non-contrastive omitted: {', '.join(omitted)}")
        _record(p, rendered, src_kind, "; ".join(reason_parts))

    # Prune synthetic bare bases that were only created to compute non-contrastive modified phones
    keep_phones = inv_set | custom_rule_phones
    final_phoneme_map = {p: g for p, g in assigned.items() if p in keep_phones}

    # Preserve declared monophonemic diphthongs as natural vowel digraphs (E1-2)
    if phonology.diphthongs:
        for dp in phonology.diphthongs:
            clean_dp = PhonologyConfig._strip_suprasegmental_for_ortho(dp)
            if not clean_dp or clean_dp in final_phoneme_map:
                continue
            ds = parse_segment(clean_dp)
            v1 = ds.parts[0] if ds.parts else ""
            v2 = ds.offglide[0] if ds.offglide else (ds.parts[1] if len(ds.parts) >= 2 else "")
            if not v1:
                continue
            g1 = final_phoneme_map.get(v1) or assigned.get(v1) or v1
            g2 = (final_phoneme_map.get(v2) or assigned.get(v2) or v2) if v2 else ""
            d_graph = f"{g1}{g2}"
            final_phoneme_map[clean_dp] = d_graph
            keep_phones.add(clean_dp)
            if clean_dp not in entries_by_ipa:
                entries_by_ipa[clean_dp] = PhonemeMappingEntry(
                    ipa=clean_dp,
                    grapheme=d_graph,
                    source="adaptive_primary",
                    reason="declared monophonemic diphthong",
                )
            if clean_dp not in raw_inventory:
                raw_inventory.append(clean_dp)

    # Preserve inventory ordering in entries
    ordered_entries: list[PhonemeMappingEntry] = []
    seen_entry: set[str] = set()
    for p in raw_inventory:
        if p in keep_phones and p in entries_by_ipa and p not in seen_entry:
            ordered_entries.append(entries_by_ipa[p])
            seen_entry.add(p)
    for p, ent in entries_by_ipa.items():
        if p in keep_phones and p not in seen_entry:
            ordered_entries.append(ent)

    return ResolvedOrthography(
        mode=mode,
        style=style,
        phoneme_map=final_phoneme_map,
        entries=ordered_entries,
        feature_strategies=feature_strategies,
        notes=notes,
    )


def render_unlisted_phone(
    raw_phone: str,
    resolved: ResolvedOrthography,
    phonology: PhonologyConfig,
    engine: FeatureEngine | None = None,
) -> str:
    """Render an out-of-inventory phone (e.g. a fresh mutation target) cleanly via active strategies."""
    eng = engine or get_feature_engine()
    clean = PhonologyConfig._strip_suprasegmental_for_ortho(raw_phone)
    if clean in resolved.phoneme_map:
        return resolved.phoneme_map[clean]

    base, feats = _decompose_phone(clean, eng)
    base_graph = resolved.phoneme_map.get(base)
    if base_graph is None:
        base_graph = _DEFAULT_IPA_TO_ORTHO.get(base, base)
        if resolved.style == "diacritic_compact":
            base_graph = {
                "ʃ": "š",
                "ʒ": "ž",
                "t͡ʃ": "č",
                "θ": "þ",
                "ð": "ð",
                "ŋ": "ŋ",
                "ɲ": "ñ",
                "x": "x",
            }.get(base, base_graph)
        elif resolved.style == "ascii_only":
            base_graph = {"y": "y", "ç": "hy"}.get(base, base_graph)
            if any(ord(ch) >= 128 for ch in base_graph):
                base_graph = _latin_anchor_for_phone(base) + "^"

    is_vowel = base in phonology.vowels or bool(eng.get_features(base).get("syl"))
    # Geminate consonant Cː -> CC
    if feats["long"] and not is_vowel:
        gem = unicodedata.normalize("NFC", base_graph + base_graph)
        no_long = dict(feats)
        no_long["long"] = False
        if any(no_long.values()):
            return _compose_modified_grapheme(gem, no_long, resolved.feature_strategies, resolved.style)
        return gem

    # Unlisted vowel/consonant suprasegmentals follow active strategies with sensible defaults
    eff_strats = dict(resolved.feature_strategies)
    eff_strats.setdefault(
        "nasalisation",
        "ascii_tilde" if resolved.style == "ascii_only" else "tilde",
    )
    eff_strats.setdefault(
        "vowel_length",
        "colon" if resolved.style == "ascii_only" else "macron",
    )
    eff_strats.setdefault("aspiration", "apostrophe")
    eff_strats.setdefault(
        "palatalisation",
        "ascii_apostrophe" if resolved.style == "ascii_only" else "acute",
    )
    eff_strats.setdefault(
        "labialisation",
        "ascii_apostrophe" if resolved.style == "ascii_only" else "ring_above",
    )
    return _compose_modified_grapheme(
        base_graph,
        feats,
        eff_strats,
        resolved.style,
        is_vowel=is_vowel,
        prosody_active=bool(
            phonology.prosody.effective_orthography_marking() == "diacritics"
        )
        and is_vowel,
    )


def detect_rule_collisions(
    rule: OrthographyRule,
    phonology: PhonologyConfig,
    engine: FeatureEngine | None = None,
) -> list[str]:
    """Check whether adding `rule` creates a homograph or phonotactic sequence collision."""
    if rule.left_env is not None or rule.right_env is not None:
        return []
    eng = engine or get_feature_engine()
    if len(rule.ipa_pattern) != 1:
        # Multi-phone custom ligature/digraph: check against single phoneme_map entries AND
        # phonotactically valid 2-phone concatenations (Fix B1-17).
        resolved = phonology.resolve_orthography()
        g_norm = _norm_for_case(rule.grapheme, phonology.capitalisation)
        hits = [
            f"grapheme '{unicodedata.normalize('NFC', rule.grapheme)}' collides with /{p}/"
            for p, g in resolved.phoneme_map.items()
            if _norm_for_case(g, phonology.capitalisation) == g_norm
        ]
        target_seq = tuple(
            PhonologyConfig._strip_suprasegmental_for_ortho(x) for x in rule.ipa_pattern
        )
        pm_items = list(resolved.phoneme_map.items())
        for p1, g1 in pm_items:
            if not g1:
                continue
            g1n = _norm_for_case(g1, phonology.capitalisation)
            if not g_norm.startswith(g1n) or g1n == g_norm:
                continue
            rem = g_norm[len(g1n) :]
            for p2, g2 in pm_items:
                if _norm_for_case(g2, phonology.capitalisation) != rem:
                    continue
                if (p1, p2) == target_seq:
                    continue
                if phonology.phonotactics.can_sequence_occur(p1, p2, eng):
                    hits.append(
                        f"grapheme '{unicodedata.normalize('NFC', rule.grapheme)}' collides with sequence /{p1}{p2}/"
                    )
        return hits

    target_p = PhonologyConfig._strip_suprasegmental_for_ortho(rule.ipa_pattern[0])
    # Evaluate against base resolution excluding any previous rule on target_p
    without_self = phonology.model_copy(
        update={
            "orthography_rules": [
                r
                for r in phonology.orthography_rules
                if not (
                    r.left_env is None
                    and r.right_env is None
                    and [PhonologyConfig._strip_suprasegmental_for_ortho(x) for x in r.ipa_pattern]
                    == [target_p]
                )
            ]
        }
    )
    resolved = resolve_orthography(without_self, eng)
    err = _collides(
        rule.grapheme,
        target_p,
        resolved.phoneme_map,
        phonology.phonotactics,
        eng,
        phonology.capitalisation,
    )
    return [err] if err else []
