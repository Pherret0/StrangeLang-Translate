"""Permissive-first external pronunciation and semantic-domain auto-cache & lookup."""

from __future__ import annotations

import http.client
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import contextvars
import threading
from pathlib import Path
from typing import Any, Callable

from strangelang_translate.models.phonology import IPASegmenter
from strangelang_translate.runtime.kaikki_index import KaikkiOfflineIndex

DEFAULT_NETWORK_COOLDOWN_SECONDS: float = 60.0
_DOWNLOAD_COOLDOWNS: dict[str, float] = {}
_CACHE_IO_LOCK = threading.RLock()
_ACTIVE_KAIKKI_SCOPE: contextvars.ContextVar[dict[str, Any] | None] = contextvars.ContextVar(
    "_ACTIVE_KAIKKI_SCOPE", default=None
)


def begin_kaikki_request_scope(
    rate_limiter: Callable[[str], tuple[bool, str | None]] | None = None,
    allow_live_kaikki: bool = True,
    on_offline_stale_hit: Callable[[str, str], None] | None = None,
) -> tuple[contextvars.Token[dict[str, Any] | None], dict[str, Any]]:
    """Attach a per-request rate-limiter and telemetry collector for concurrent translations."""
    scope: dict[str, Any] = {
        "rate_limiter": rate_limiter,
        "allow_live_kaikki": allow_live_kaikki,
        "on_offline_stale_hit": on_offline_stale_hit,
        "rate_limited_words": [],
        "rate_limit_tiers": [],
        "stale_offline_words": [],
        "offline_hits": 0,
        "live_hits": 0,
    }
    tok = _ACTIVE_KAIKKI_SCOPE.set(scope)
    return tok, scope


def _record_offline_stale_hit(word: str, lookup: str, target_list: list[str]) -> None:
    """Record a word that missed the mounted offline Kaikki DB but resolved live."""
    if word not in target_list:
        target_list.append(word)
    scope = _ACTIVE_KAIKKI_SCOPE.get()
    if scope is not None:
        stale = scope.setdefault("stale_offline_words", [])
        if word not in stale:
            stale.append(word)
        cb = scope.get("on_offline_stale_hit")
        if cb is not None:
            cb(word, lookup)


def end_kaikki_request_scope(token: contextvars.Token[dict[str, Any] | None]) -> None:
    _ACTIVE_KAIKKI_SCOPE.reset(token)


_DEFAULT_DATASET_RECORDER: Callable[[Path, str, str, str, str], bool] | None = None


def register_default_dataset_recorder(
    recorder: Callable[[Path, str, str, str, str], bool] | None,
) -> None:
    """Register an optional default dataset-usage persistence callback (e.g. for Studio)."""
    global _DEFAULT_DATASET_RECORDER
    _DEFAULT_DATASET_RECORDER = recorder


def _is_download_paused(dataset_key: str) -> bool:
    """Return True while *dataset_key* is within its transient-network cooldown window."""
    until = _DOWNLOAD_COOLDOWNS.get(dataset_key)
    if until is None:
        return False
    if time.monotonic() >= until:
        _DOWNLOAD_COOLDOWNS.pop(dataset_key, None)
        return False
    return True


def _pause_download(dataset_key: str, cooldown_seconds: float = DEFAULT_NETWORK_COOLDOWN_SECONDS) -> None:
    """Temporarily pause downloads for *dataset_key* after repeated network errors."""
    _DOWNLOAD_COOLDOWNS[dataset_key] = time.monotonic() + cooldown_seconds


def _clear_download_pause(dataset_key: str | None = None) -> None:
    """Clear active network cooldown for *dataset_key* (or all keys if None)."""
    if dataset_key is None:
        _DOWNLOAD_COOLDOWNS.clear()
    else:
        _DOWNLOAD_COOLDOWNS.pop(dataset_key, None)

DATASET_METADATA: dict[str, dict[str, str]] = {
    "britfone": {
        "dataset_id": "britfone",
        "name": "Britfone (British English RP IPA Dictionary v3.0.1)",
        "licence": "MIT",
        "url": "https://raw.githubusercontent.com/JoseLlarena/Britfone/master/britfone.main.3.0.1.csv",
    },
    "wiktionary_rp": {
        "dataset_id": "wiktionary_rp",
        "name": "Wiktionary / Kaikki English Pronunciation Data",
        "licence": "CC BY-SA 4.0",
        "url": "https://kaikki.org/dictionary/English/",
    },
    "cmudict_rp": {
        "dataset_id": "cmudict_rp",
        "name": "CMU Pronouncing Dictionary (RP-adapted)",
        "licence": "CMU Permissive (BSD-style)",
        "url": "https://raw.githubusercontent.com/cmusphinx/cmudict/master/cmudict.dict",
    },
    "xwnd_30": {
        "dataset_id": "xwnd_30",
        "name": "Princeton WordNet 3.0 Lexical & Hypernym Database (moos/wordnet-db)",
        "licence": "Princeton WordNet 3.0 Permissive Licence",
        "url": "https://raw.githubusercontent.com/moos/wordnet-db/master/dict/",
    },
}

_WORDNET_DATA_URLS: dict[str, str] = {
    "n": "https://raw.githubusercontent.com/moos/wordnet-db/master/dict/data.noun",
    "v": "https://raw.githubusercontent.com/moos/wordnet-db/master/dict/data.verb",
    "a": "https://raw.githubusercontent.com/moos/wordnet-db/master/dict/data.adj",
    "r": "https://raw.githubusercontent.com/moos/wordnet-db/master/dict/data.adv",
}

_WORDNET_INDEX_URLS: dict[str, str] = {
    "n": "https://raw.githubusercontent.com/moos/wordnet-db/master/dict/index.noun",
    "v": "https://raw.githubusercontent.com/moos/wordnet-db/master/dict/index.verb",
    "a": "https://raw.githubusercontent.com/moos/wordnet-db/master/dict/index.adj",
    "r": "https://raw.githubusercontent.com/moos/wordnet-db/master/dict/index.adv",
}

_WIKT_POS_TO_UPOS: dict[str, str] = {
    "noun": "NOUN",
    "verb": "VERB",
    "adj": "ADJ",
    "adv": "ADV",
    "prep": "ADP",
    "conj": "CCONJ",
    "intj": "INTJ",
    "pron": "PRON",
    "det": "DET",
    "num": "NUM",
    "name": "PROPN",
}

_WN_POS_CHAR_TO_UPOS: dict[str, str] = {
    "n": "NOUN",
    "v": "VERB",
    "a": "ADJ",
    "r": "ADV",
}

_ARPA_VOWEL_BASES = {
    "AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY", "IH", "IY", "OW", "OY", "UH", "UW"
}

_ARPA_CONSONANTS: dict[str, str] = {
    "B": "b",
    "CH": "t͡ʃ",
    "D": "d",
    "DH": "ð",
    "F": "f",
    "G": "ɡ",
    "HH": "h",
    "JH": "d͡ʒ",
    "K": "k",
    "L": "l",
    "M": "m",
    "N": "n",
    "NG": "ŋ",
    "P": "p",
    "R": "ɹ",
    "S": "s",
    "SH": "ʃ",
    "T": "t",
    "TH": "θ",
    "V": "v",
    "W": "w",
    "Y": "j",
    "Z": "z",
    "ZH": "ʒ",
}

_BRITFONE_TOKEN_MAP: dict[str, list[str]] = {
    "tʃ": ["t͡ʃ"],
    "dʒ": ["d͡ʒ"],
    "aɪ": ["a", "j"],
    "aʊ": ["a", "w"],
    "eɪ": ["e", "j"],
    "əʊ": ["ə", "w"],
    "oʊ": ["ə", "w"],
    "ɔɪ": ["ɔ", "j"],
    "ɪə": ["ɪ", "ə"],
    "ɛə": ["ɛ", "ə"],
    "eə": ["ɛ", "ə"],
    "ʊə": ["ʊ", "ə"],
    "ɐ": ["ʌ"],
    "r": ["ɹ"],
    "g": ["ɡ"],
    "ɚ": ["ə"],
    "ɝ": ["ɜː"],
    "e": ["e"],
    "ɛ": ["e"],
}

# Residual arbitrary vowel-only English POS homographs where stress and final voicing do not decide.
_VOWEL_HOMOGRAPH_HINTS: dict[tuple[str, str], str] = {
    ("tear", "VERB"): "ɛə",
    ("tear", "NOUN"): "ɪə",
    ("wind", "VERB"): "aɪ",
    ("wind", "NOUN"): "ɪ",
    ("lead", "NOUN"): "ɛ",
    ("lead", "VERB"): "iː",
    ("live", "ADJ"): "aɪ",
    ("live", "VERB"): "ɪ",
    ("bow", "VERB"): "aʊ",
    ("bow", "NOUN"): "əʊ",
    ("sow", "NOUN"): "aʊ",
    ("sow", "VERB"): "əʊ",
    ("dove", "VERB"): "əʊ",
    ("dove", "NOUN"): "ɐ",
    ("wound", "VERB"): "aʊ",
    ("wound", "NOUN"): "uː",
    ("minute", "ADJ"): "aɪ",
    ("minute", "NOUN"): "ɪ",
    ("read", "PAST"): "ɛ",
    ("read", "VERB"): "iː",
    ("bass", "NOUN"): "eɪ",
    ("polish", "VERB"): "ɒ",
}

_UPOS_TO_WIKT = {
    "NOUN": "noun",
    "VERB": "verb",
    "ADJ": "adj",
    "ADV": "adv",
    "PRON": "pron",
    "DET": "det",
    "ADP": "prep",
    "AUX": "verb",
    "CCONJ": "conj",
    "SCONJ": "conj",
    "PART": "part",
    "NUM": "num",
}

_VOICELESS_FINAL_FRICATIVES = {"s", "f", "θ"}
_VOICED_FINAL_FRICATIVES = {"z", "v", "ð"}
_FRICATIVE_PAIRS = {("s", "z"), ("f", "v"), ("θ", "ð")}

# Anchor synset names mapped to StrangeLang's 15 canonical WOLD domains for WordNet 3.0 hypernym walks.
_WN_HYPERNYM_ANCHORS: dict[str, tuple[str, ...]] = {
    "warfare": (
        "weapon", "weaponry", "arms", "artillery", "warship", "military_unit", "armed_force",
        "military_service", "fortification", "defensive_structure", "combatant", "soldier",
        "military_officer", "battle", "war", "warfare", "siege", "catapult", "firearm",
        "ammunition", "projectile", "missile", "armor", "armour", "knight", "regiment",
    ),
    "maritime": (
        "ship", "vessel", "watercraft", "boat", "warship", "sailor", "mariner", "seaman",
        "seaport", "port", "harbor", "harbour", "navigation", "nautical", "anchor", "mast",
        "rudder", "rigging", "cargo", "supercargo", "ocean", "sea", "voyage", "wharf", "pier",
    ),
    "governance_law": (
        "legislature", "parliament", "government", "law", "statute", "legislation",
        "cabinet_minister", "minister", "chancellor", "monarch", "sovereign", "ruler",
        "nobility", "aristocrat", "magistrate", "judge", "court", "tribunal", "verdict",
        "treaty", "tax", "revenue", "municipality", "state", "jurisdiction", "police",
    ),
    "religion": (
        "religion", "church", "place_of_worship", "religious_residence", "monastery",
        "clergyman", "priest", "bishop", "deity", "god", "saint", "sacrament", "liturgy",
        "prayer", "scripture", "theology", "faith", "shrine", "altar", "relic", "doctrine",
    ),
    "trade_economy": (
        "commerce", "trade", "merchant", "market", "marketplace", "bank", "financial_institution",
        "money", "currency", "coinage", "security_interest", "mortgage", "debt", "loan",
        "assets", "property", "tax", "tariff", "price", "payment", "wage", "profit",
        "contract", "ledger", "account", "warehouse", "guild", "auction",
    ),
    "arts_scholarship": (
        "musical_instrument", "music", "book", "publication", "reference_book", "almanac",
        "literature", "poetry", "poem", "drama", "theatre", "theater", "painting",
        "sculpture", "science", "discipline", "philosophy", "mathematics", "astronomy",
        "medicine", "medical_practitioner", "physician", "university", "school", "writing",
        "library", "manuscript", "grammar", "language", "linguistics",
    ),
    "cuisine_agriculture": (
        "food", "foodstuff", "nutrient", "beverage", "drink", "dish", "meal", "bread",
        "baked_goods", "bakery", "meat", "fruit", "vegetable", "grain", "cereal", "dairy",
        "wine", "beer", "alcohol", "agriculture", "farming", "crop", "livestock", "farm",
        "orchard", "pasture", "cooking", "kitchen", "tavern", "feast",
    ),
    "craft_tech": (
        "tool", "implement", "instrumentality", "machine", "mechanism", "mechanical_device",
        "vehicle", "conveyance", "building", "structure", "clothing", "garment", "fabric",
        "cloth", "metal", "alloy", "pottery", "carpentry", "masonry", "smithy", "bridge",
        "furniture", "container", "lamp", "clock", "wheel", "railway", "engine",
    ),
    "kinship": (
        "relative", "relation", "kin", "family", "parent", "child", "sibling", "spouse",
        "ancestor", "descendant", "marriage",
    ),
    "core_body": (
        "body_part", "organ", "limb", "extremity", "tissue", "bone", "anatomy",
        "anatomical_structure", "sense_organ", "internal_organ", "bodily_fluid",
    ),
    "calendar_time": (
        "time_period", "calendar_month", "day_of_the_week", "season", "time_unit",
        "clock_time", "holiday", "chronology", "calendar",
    ),
    "emotion_cognition": (
        "feeling", "emotion", "passion", "cognition", "knowledge", "idea", "belief",
        "memory", "thought", "attitude", "desire", "mood", "trait",
    ),
    "nature": (
        "animal", "vertebrate", "mammal", "bird", "fish", "reptile", "insect", "organism",
        "plant", "tree", "flower", "flora", "fauna", "geological_formation", "mountain",
        "body_of_water", "river", "lake", "weather", "atmospheric_phenomenon", "precipitation",
        "celestial_body", "star", "planet", "mineral", "rock", "soil", "forest",
    ),
}

# Fallback mapping from Princeton WordNet lexicographer file number (`lex_filenum`)
_WN_LEXNUM_TO_WOLD: dict[str, list[str]] = {
    "04": ["action_motion"],       # noun.act
    "05": ["nature"],              # noun.animal
    "06": ["craft_tech"],          # noun.artifact
    "08": ["core_body"],           # noun.body
    "09": ["emotion_cognition"],   # noun.cognition
    "12": ["emotion_cognition"],   # noun.feeling
    "13": ["cuisine_agriculture"], # noun.food
    "14": ["governance_law"],      # noun.group
    "17": ["nature"],              # noun.object
    "19": ["nature"],              # noun.phenomenon
    "20": ["nature"],              # noun.plant
    "21": ["trade_economy"],       # noun.possession
    "28": ["calendar_time"],       # noun.time
    "31": ["emotion_cognition"],   # verb.cognition
    "34": ["cuisine_agriculture"], # verb.consumption
    "37": ["emotion_cognition"],   # verb.emotion
    "38": ["action_motion"],       # verb.motion
}


def get_cache_dir(cache_dir: Path | None = None) -> Path:
    """Return local user cache directory for external pronunciation and domain datasets."""
    if cache_dir is not None:
        return Path(cache_dir)
    env_dir = os.environ.get("STRANGELANG_CACHE_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    return Path.home() / ".strangelang" / "cache"


def network_allowed(allow_network: bool = True) -> bool:
    """Return True if automatic dataset downloads are permitted."""
    if not allow_network:
        return False
    offline_env = os.environ.get("STRANGELANG_OFFLINE", "").strip().lower()
    return offline_env not in {"1", "true", "yes"}


def _download_bytes(url: str, timeout: float = 12.0) -> bytes:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "StrangeLang/0.1 (linguistic-conlang-studio)"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _normalise_britfone_tokens(raw_tokens: list[str]) -> list[str]:
    phones: list[str] = []
    flat_segs: list[str] = []
    for tok in raw_tokens:
        clean = tok.replace("ˈ", "").replace("ˌ", "").replace(".", "").strip()
        if not clean:
            continue
        if clean in _BRITFONE_TOKEN_MAP:
            flat_segs.extend(_BRITFONE_TOKEN_MAP[clean])
        else:
            for p in IPASegmenter.segment(clean):
                flat_segs.append(p.replace("r", "ɹ").replace("g", "ɡ").replace("ɐ", "ʌ"))

    i = 0
    while i < len(flat_segs):
        if i + 1 < len(flat_segs):
            pair = flat_segs[i] + flat_segs[i + 1]
            if pair in _BRITFONE_TOKEN_MAP:
                phones.extend(_BRITFONE_TOKEN_MAP[pair])
                i += 2
                continue
        cur = flat_segs[i]
        if cur in _BRITFONE_TOKEN_MAP:
            phones.extend(_BRITFONE_TOKEN_MAP[cur])
        else:
            phones.append(cur)
        i += 1
    return phones


def _has_primary_stress(raw_tokens: list[str]) -> bool:
    return any("ˈ" in tok for tok in raw_tokens)


def _is_initial_stress(raw_tokens: list[str]) -> bool | None:
    """Return True if ˈ falls on the first vowel token, False if on a later vowel token, else None."""
    if not _has_primary_stress(raw_tokens):
        return None
    vowel_chars = set("aæɑɒɔeəɜɛɪiʊuʌɐ")
    first_vowel_seen = False
    for tok in raw_tokens:
        stripped = tok.replace("ˈ", "").replace("ˌ", "")
        if any(ch in vowel_chars for ch in stripped):
            if not first_vowel_seen:
                first_vowel_seen = True
                if "ˈ" in tok:
                    return True
            elif "ˈ" in tok:
                return False
    return None


def _select_britfone_variant_for_pos(
    word: str,
    variants: list[list[str]],
    pos: str | None = None,
    wiktionary_hint: list[str] | None = None,
) -> list[str]:
    """Resolve multi-variant Britfone entries using generalised POS, stress, and voicing rules."""
    if len(variants) <= 1:
        return _normalise_britfone_tokens(variants[0]) if variants else []

    w_low = word.strip().lower()
    pos_up = (pos or "").strip().upper()
    pool = list(variants)

    # 1. Strong (citation) vs weak function-word forms (always prefer primary stress except 'the'/'a' DET)
    if (w_low, pos_up) in {("the", "DET"), ("a", "DET")}:
        unstressed = [v for v in pool if not _has_primary_stress(v)]
        if unstressed:
            return _normalise_britfone_tokens(unstressed[0])
    else:
        stressed = [v for v in pool if _has_primary_stress(v)]
        if stressed:
            pool = stressed

    if len(pool) == 1 or not pos_up:
        return _normalise_britfone_tokens(pool[0])

    # 2. Diatonic stress-shift rule (e.g. DESERT, OBJECT, PRESENT, RECORD, PERMIT, PROTEST...)
    stress_flags = [_is_initial_stress(v) for v in pool]
    if True in stress_flags and False in stress_flags:
        if pos_up in {"NOUN", "ADJ", "PROPN"}:
            pool = [v for v, init_s in zip(pool, stress_flags) if init_s is True] or pool
        elif pos_up == "VERB":
            pool = [v for v, init_s in zip(pool, stress_flags) if init_s is False] or pool
        if len(pool) == 1:
            return _normalise_britfone_tokens(pool[0])

    # 3. Final fricative voicing rule (e.g. CLOSE, USE, HOUSE, EXCUSE, ABUSE, REFUSE, MOUTH...)
    norm_pool = [_normalise_britfone_tokens(v) for v in pool]
    finals = [np[-1] if np else "" for np in norm_pool]
    final_set = set(finals)
    for vl, vd in _FRICATIVE_PAIRS:
        if vl in final_set and vd in final_set:
            if pos_up in {"NOUN", "ADJ", "ADV"}:
                filtered = [v for v, fin in zip(pool, finals) if fin == vl]
                if filtered:
                    pool = filtered
                    break
            elif pos_up == "VERB":
                filtered = [v for v, fin in zip(pool, finals) if fin == vd]
                if filtered:
                    pool = filtered
                    break
    if len(pool) == 1:
        return _normalise_britfone_tokens(pool[0])

    # 4. Residual vowel-only POS homographs: small authoritative table first, else optional Kaikki hint
    hint_sub = _VOWEL_HOMOGRAPH_HINTS.get((w_low, pos_up))
    if hint_sub:
        for v in pool:
            joined_clean = "".join(t.replace("ˈ", "").replace("ˌ", "") for t in v)
            if hint_sub in joined_clean:
                return _normalise_britfone_tokens(v)

    if wiktionary_hint:
        for v in pool:
            if _normalise_britfone_tokens(v) == wiktionary_hint:
                return _normalise_britfone_tokens(v)

    return _normalise_britfone_tokens(pool[0])


def parse_britfone_csv_variants(text: str) -> dict[str, list[list[str]]]:
    """Parse ``britfone.main.*.csv`` preserving all variants and stress marks per lowercase lemma."""
    variants: dict[str, list[list[str]]] = {}
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or "," not in stripped:
            continue
        raw_word, raw_ipa = stripped.split(",", 1)
        word_clean = re.sub(r"\(\d+\)$", "", raw_word.strip()).lower().replace("_", " ")
        raw_tokens = raw_ipa.strip().split()
        if word_clean and raw_tokens:
            variants.setdefault(word_clean, []).append(raw_tokens)
    return variants


def parse_britfone_csv(text: str) -> dict[str, list[str]]:
    """Parse ``britfone.main.*.csv`` into lowercase word -> primary normalised RP IPA phone list."""
    var_map = parse_britfone_csv_variants(text)
    return {
        word: _select_britfone_variant_for_pos(word, vs, pos=None)
        for word, vs in var_map.items()
    }


def arpabet_to_rp_ipa(arpabet_tokens: list[str]) -> list[str]:
    """Convert CMUdict ARPAbet phoneme tokens to non-rhotic British English (RP) IPA."""
    tokens = [t.strip().upper() for t in arpabet_tokens if t.strip()]
    out: list[str] = []
    i = 0
    n = len(tokens)

    def _is_vowel(tok: str) -> bool:
        base = re.sub(r"\d$", "", tok)
        return base in _ARPA_VOWEL_BASES

    while i < n:
        tok = tokens[i]
        m = re.match(r"^([A-Z]+)(\d?)$", tok)
        if not m:
            i += 1
            continue
        base, stress = m.group(1), m.group(2)
        next_tok = tokens[i + 1] if i + 1 < n else ""
        next_next_tok = tokens[i + 2] if i + 2 < n else ""
        next_is_coda_r = next_tok == "R" and (not next_next_tok or not _is_vowel(next_next_tok))

        # Non-rhotic vowel + coda R mergers
        if next_is_coda_r:
            if base == "AA":
                out.append("ɑː")
                i += 2
                continue
            if base == "AO":
                out.append("ɔː")
                i += 2
                continue
            if base == "IH":
                out.extend(["ɪ", "ə"])
                i += 2
                continue
            if base == "EH":
                out.extend(["ɛ", "ə"])
                i += 2
                continue
            if base == "UH":
                out.extend(["ʊ", "ə"])
                i += 2
                continue
            if base == "AY":
                out.extend(["a", "j", "ə"])
                i += 2
                continue
            if base == "AW":
                out.extend(["a", "w", "ə"])
                i += 2
                continue

        if base == "R":
            if next_tok and _is_vowel(next_tok):
                out.append("ɹ")
            i += 1
            continue

        if base == "ER":
            out.append("ɜː" if stress in {"1", "2"} else "ə")
            i += 1
            continue

        if base in _ARPA_CONSONANTS:
            out.append(_ARPA_CONSONANTS[base])
            i += 1
            continue

        if base == "AE":
            out.append("æ")
        elif base == "AA":
            out.append("ɒ")
        elif base == "AO":
            out.append("ɔː")
        elif base == "AH":
            out.append("ʌ" if stress in {"1", "2"} else "ə")
        elif base == "EH":
            out.append("e")
        elif base == "IH":
            out.append("ɪ")
        elif base == "IY":
            out.append("iː")
        elif base == "UH":
            out.append("ʊ")
        elif base == "UW":
            out.append("uː")
        elif base == "AY":
            out.extend(["a", "j"])
        elif base == "AW":
            out.extend(["a", "w"])
        elif base == "OY":
            out.extend(["ɔ", "j"])
        elif base == "EY":
            out.extend(["e", "j"])
        elif base == "OW":
            out.extend(["ə", "w"])
        i += 1

    return out


def _cmu_is_initial_stress(arpabet_tokens: list[str]) -> bool | None:
    first_v = False
    for tok in arpabet_tokens:
        base = re.sub(r"\d$", "", tok)
        if base in _ARPA_VOWEL_BASES:
            has_prim = tok.endswith("1")
            if not first_v:
                first_v = True
                if has_prim:
                    return True
            elif has_prim:
                return False
    return None


def parse_cmudict_variants(text: str) -> dict[str, list[tuple[list[str], bool | None]]]:
    """Parse ``cmudict.dict`` preserving numbered variants for diatonic & voicing selection."""
    variants: dict[str, list[tuple[list[str], bool | None]]] = {}
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith(";;;"):
            continue
        if "#" in stripped:
            stripped = stripped.split("#", 1)[0].strip()
        parts = stripped.split()
        if len(parts) < 2:
            continue
        word = re.sub(r"\(\d+\)$", "", parts[0]).lower()
        phones = arpabet_to_rp_ipa(parts[1:])
        if word and phones:
            variants.setdefault(word, []).append((phones, _cmu_is_initial_stress(parts[1:])))
    return variants


def parse_cmudict_text(text: str) -> dict[str, list[str]]:
    """Parse ``cmudict.dict`` text into lowercase word -> primary RP-adapted IPA phone list."""
    var_map = parse_cmudict_variants(text)
    return {w: vs[0][0] for w, vs in var_map.items()}


def _select_cmu_variant(
    word: str,
    variants: list[tuple[list[str], bool | None]],
    pos: str | None = None,
) -> list[str]:
    if len(variants) <= 1 or not pos:
        return list(variants[0][0])
    pos_up = pos.strip().upper()
    pool = list(variants)

    # Diatonic stress shift
    init_flags = [s for _, s in pool]
    if True in init_flags and False in init_flags:
        if pos_up in {"NOUN", "ADJ", "PROPN"}:
            pool = [item for item in pool if item[1] is True] or pool
        elif pos_up == "VERB":
            pool = [item for item in pool if item[1] is False] or pool
        if len(pool) == 1:
            return list(pool[0][0])

    # Final fricative voicing
    finals = [p[-1] if p else "" for p, _ in pool]
    fset = set(finals)
    for vl, vd in _FRICATIVE_PAIRS:
        if vl in fset and vd in fset:
            if pos_up in {"NOUN", "ADJ", "ADV"}:
                filtered = [item for item, fin in zip(pool, finals) if fin == vl]
                if filtered:
                    pool = filtered
                    break
            elif pos_up == "VERB":
                filtered = [item for item, fin in zip(pool, finals) if fin == vd]
                if filtered:
                    pool = filtered
                    break
    return list(pool[0][0])


def extract_wiktionary_rp_ipa(payload: Any, pos: str | None = None) -> list[str] | None:
    """Extract British English (RP / UK) IPA from a Kaikki/Wiktionary English JSON/JSONL payload."""
    if isinstance(payload, str):
        entries = [json.loads(ln) for ln in payload.splitlines() if ln.strip()]
    elif isinstance(payload, list):
        entries = payload
    elif isinstance(payload, dict):
        entries = [payload]
    else:
        entries = []

    target_wikt_pos = _UPOS_TO_WIKT.get((pos or "").strip().upper())

    def _collect(subset: list[dict[str, Any]]) -> list[str] | None:
        rp_cands: list[str] = []
        uk_cands: list[str] = []
        any_cands: list[str] = []
        for entry in subset:
            for sound in entry.get("sounds", []) or []:
                if not isinstance(sound, dict):
                    continue
                ipa_str = sound.get("ipa")
                if not ipa_str or not isinstance(ipa_str, str):
                    continue
                tags = {str(t).strip().lower() for t in (sound.get("tags") or [])}
                if "received-pronunciation" in tags or "rp" in tags:
                    rp_cands.append(ipa_str)
                elif "uk" in tags or "british" in tags:
                    uk_cands.append(ipa_str)
                elif "us" not in tags and "general-american" not in tags:
                    any_cands.append(ipa_str)
                elif not any_cands:
                    any_cands.append(ipa_str)
        chosen = (rp_cands or uk_cands or any_cands or [None])[0]
        if not chosen:
            return None
        cleaned = re.sub(r"\([ɹr]\)", "", chosen.strip().strip("/[]"))
        cleaned = cleaned.replace("ˈ", "").replace("ˌ", "").replace(".", "")
        cleaned = cleaned.replace("(", "").replace(")", "")
        cleaned = re.sub(r"[\u031c\u031d\u031e\u031f\u0320\u0325\u0329\u032a\u032f\u0334\u0339]", "", cleaned)
        tokens = IPASegmenter.segment(cleaned)
        return _normalise_britfone_tokens(tokens) or None

    dict_entries = [e for e in entries if isinstance(e, dict)]
    if target_wikt_pos:
        pos_matched = [
            e for e in dict_entries if str(e.get("pos", "")).strip().lower() == target_wikt_pos
        ]
        if pos_matched:
            hit = _collect(pos_matched)
            if hit:
                return hit
    return _collect(dict_entries)


def parse_wordnet30_pos_index(index_texts: dict[str, str]) -> dict[str, str]:
    """Build a compact single-word ``lemma -> sorted POS chars`` table from WordNet 3.0 index files."""
    pos_chars: dict[str, set[str]] = {}
    for pos_char, raw_text in index_texts.items():
        if pos_char not in _WN_POS_CHAR_TO_UPOS:
            continue
        for line in raw_text.splitlines():
            if not line or line.startswith(" "):
                continue
            lemma = line.split(" ", 1)[0].strip().lower()
            if not lemma or "_" in lemma or not lemma.isalpha():
                continue
            pos_chars.setdefault(lemma, set()).add(pos_char)
    return {lm: "".join(sorted(chars)) for lm, chars in pos_chars.items()}


def _clean_wikt_template_part(raw: Any) -> str:
    if not isinstance(raw, str):
        return ""
    cleaned = re.sub(r"<[^>]*>", "", raw).strip().lower()
    return cleaned


def extract_wiktionary_lexical_meta(
    raw_jsonl_or_obj: str | dict[str, Any] | list[dict[str, Any]],
) -> dict[str, Any]:
    """Extract POS tags, ``form_of``, ``alt_of``, and English synchronic morpheme splits from Kaikki data."""
    entries: list[dict[str, Any]] = []
    if isinstance(raw_jsonl_or_obj, dict):
        entries = [raw_jsonl_or_obj]
    elif isinstance(raw_jsonl_or_obj, list):
        entries = [e for e in raw_jsonl_or_obj if isinstance(e, dict)]
    elif isinstance(raw_jsonl_or_obj, str):
        for line in raw_jsonl_or_obj.splitlines():
            s = line.strip()
            if not s:
                continue
            try:
                parsed = json.loads(s)
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict):
                entries.append(parsed)

    pos_tags: set[str] = set()
    form_of: dict[str, str] = {}
    alt_of: list[str] = []
    morphemes: list[dict[str, Any]] = []
    seen_morphs: set[tuple[str, tuple[str, ...]]] = set()

    for entry in entries:
        wikt_pos = str(entry.get("pos", "")).strip().lower()
        upos = _WIKT_POS_TO_UPOS.get(wikt_pos)
        if upos:
            pos_tags.add(upos)

        for sense in entry.get("senses") or []:
            if not isinstance(sense, dict):
                continue
            for fo in sense.get("form_of") or []:
                if not isinstance(fo, dict):
                    continue
                target = str(fo.get("word", "")).strip().lower()
                if upos and upos not in form_of and target.isalpha() and len(target) >= 2:
                    form_of[upos] = target
            for ao in sense.get("alt_of") or []:
                if not isinstance(ao, dict):
                    continue
                target = str(ao.get("word", "")).strip().lower()
                if target.isalpha() and len(target) >= 2 and target not in alt_of:
                    alt_of.append(target)

        for tpl in entry.get("etymology_templates") or []:
            if not isinstance(tpl, dict):
                continue
            t_name = str(tpl.get("name", "")).strip().lower()
            args = tpl.get("args")
            if not isinstance(args, dict):
                continue
            if str(args.get("1", "")).strip().lower() != "en":
                continue

            kind = ""
            raw_parts: list[str] = []
            if t_name == "ety" and str(args.get("2", "")).strip().lower() == ":af":
                kind = "af"
                idx = 3
                while str(idx) in args:
                    raw_parts.append(_clean_wikt_template_part(args[str(idx)]))
                    idx += 1
            elif t_name in {"af", "affix"}:
                kind = "af"
                idx = 2
                while str(idx) in args:
                    raw_parts.append(_clean_wikt_template_part(args[str(idx)]))
                    idx += 1
            elif t_name in {"prefix", "pref"}:
                p2 = _clean_wikt_template_part(args.get("2", ""))
                p3 = _clean_wikt_template_part(args.get("3", ""))
                if p2 and p3:
                    kind = "pref"
                    raw_parts = [p2 if p2.endswith("-") else f"{p2}-", p3]
            elif t_name in {"suffix", "suf"}:
                p2 = _clean_wikt_template_part(args.get("2", ""))
                p3 = _clean_wikt_template_part(args.get("3", ""))
                if p2 and p3:
                    kind = "suf"
                    raw_parts = [p2, p3 if p3.startswith("-") else f"-{p3}"]
            elif t_name in {"compound", "com"}:
                kind = "compound"
                idx = 2
                while str(idx) in args:
                    raw_parts.append(_clean_wikt_template_part(args[str(idx)]))
                    idx += 1

            if not kind or len(raw_parts) < 2:
                continue
            # Reject templates referencing foreign languages (e.g. 'la:', 'fr:', 'ang:') or empty fragments
            if any(not p or ":" in p for p in raw_parts):
                continue
            if kind == "compound" and any("-" in p or not p.isalpha() for p in raw_parts):
                continue
            if not all(p.strip("-").isalpha() and len(p.strip("-")) >= 1 for p in raw_parts):
                continue

            sig = (kind, tuple(raw_parts))
            if sig not in seen_morphs:
                seen_morphs.add(sig)
                morphemes.append({"kind": kind, "parts": raw_parts})
                if len(morphemes) >= 4:
                    break

    return {
        "pos": sorted(pos_tags),
        "form_of": form_of,
        "alt_of": alt_of,
        "morphemes": morphemes,
    }


def parse_wordnet_index_and_xwnd(
    wn_index_texts: dict[str, str],
    xwnd_tsv_texts: dict[str, str],
    xwnd_to_wold: dict[str, list[str]],
    valid_domains: set[str],
    min_score: float = 0.0,
) -> dict[str, list[str]]:
    """Build a compact English lemma -> WOLD domain list table from WordNet index + XWND TSV."""
    synset_domains: dict[str, list[tuple[str, float]]] = {}
    for dom_name, raw_text in xwnd_tsv_texts.items():
        clean_dom = re.sub(r"[^a-z0-9_]+", "_", dom_name.strip().lower()).strip("_")
        if not clean_dom or clean_dom == "factotum":
            continue
        mapped = [clean_dom] if clean_dom in valid_domains else xwnd_to_wold.get(clean_dom, [])
        mapped = [d for d in mapped if d in valid_domains and d != "function_grammar"]
        if not mapped:
            continue
        for line in raw_text.splitlines():
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split()
            if len(parts) < 2:
                continue
            syn_key = parts[0].lower()
            try:
                score = float(parts[1])
            except ValueError:
                continue
            if score <= min_score:
                continue
            bucket = synset_domains.setdefault(syn_key, [])
            for d in mapped:
                bucket.append((d, score))

    lemma_scores: dict[str, dict[str, float]] = {}
    for pos_char, idx_text in wn_index_texts.items():
        for line in idx_text.splitlines():
            if not line or line.startswith(" "):
                continue
            parts = line.strip().split()
            if len(parts) < 6:
                continue
            lemma = parts[0].lower()
            try:
                synset_cnt = int(parts[2])
            except ValueError:
                continue
            if synset_cnt <= 0 or len(parts) < synset_cnt:
                continue
            offsets = parts[-synset_cnt:]
            for off in offsets:
                syn_key = f"{off}-{pos_char}".lower()
                for wold_dom, sc in synset_domains.get(syn_key, []):
                    d_scores = lemma_scores.setdefault(lemma, {})
                    if sc > d_scores.get(wold_dom, 0.0):
                        d_scores[wold_dom] = sc

    out: dict[str, list[str]] = {}
    for lemma, d_scores in lemma_scores.items():
        ranked = sorted(d_scores.items(), key=lambda kv: kv[1], reverse=True)
        doms = [d for d, _ in ranked[:2]]
        if doms:
            out[lemma] = doms
    return out


def parse_wordnet30_domains(
    data_texts: dict[str, str],
    valid_domains: set[str],
) -> dict[str, list[str]]:
    """Classify WordNet 3.0 lemmas into canonical WOLD domains via hypernym walks + lexnames."""
    anchor_to_dom: dict[str, str] = {}
    for dom, names in _WN_HYPERNYM_ANCHORS.items():
        if dom in valid_domains:
            for nm in names:
                anchor_to_dom.setdefault(nm, dom)

    # syn_key -> (lex_filenum, head_lemma, lemmas_list, target_syn_keys)
    synsets: dict[str, tuple[str, list[str], list[str]]] = {}
    lemma_to_syns: dict[str, list[str]] = {}

    for pos_char, raw_text in data_texts.items():
        for line in raw_text.splitlines():
            if not line or line.startswith(" "):
                continue
            left = line.split("|", 1)[0].split()
            if len(left) < 6:
                continue
            offset = left[0]
            lexnum = left[1]
            try:
                w_cnt = int(left[3], 16)
            except ValueError:
                continue
            idx = 4
            lemmas: list[str] = []
            for _ in range(w_cnt):
                if idx + 1 >= len(left):
                    break
                w_raw = left[idx].lower()
                if w_raw not in lemmas:
                    lemmas.append(w_raw)
                idx += 2
            if idx >= len(left):
                continue
            try:
                p_cnt = int(left[idx])
            except ValueError:
                continue
            idx += 1
            targets: list[str] = []
            for _ in range(p_cnt):
                if idx + 3 >= len(left):
                    break
                sym, t_off, t_pos = left[idx], left[idx + 1], left[idx + 2]
                idx += 4
                if sym in {"@", "@i", ";c"}:
                    targets.append(f"{t_off}-{t_pos}")
            syn_key = f"{offset}-{pos_char}"
            synsets[syn_key] = (lexnum, lemmas, targets)
            for lm in lemmas:
                lemma_to_syns.setdefault(lm, []).append(syn_key)

    syn_domain_cache: dict[str, list[str]] = {}

    def _classify_synset(start_key: str) -> list[str]:
        if start_key in syn_domain_cache:
            return syn_domain_cache[start_key]
        visited: set[str] = set()
        queue: list[tuple[str, int]] = [(start_key, 0)]
        hits: list[str] = []
        while queue:
            cur, depth = queue.pop(0)
            if cur in visited or depth > 8:
                continue
            visited.add(cur)
            entry = synsets.get(cur)
            if entry is None:
                continue
            _, sy_lemmas, sy_targets = entry
            for lm in sy_lemmas:
                if lm in anchor_to_dom:
                    d = anchor_to_dom[lm]
                    if d not in hits:
                        hits.append(d)
            if len(hits) >= 2:
                break
            for tgt in sy_targets:
                if tgt not in visited:
                    queue.append((tgt, depth + 1))

        if not hits and start_key in synsets:
            lexnum = synsets[start_key][0]
            for d in _WN_LEXNUM_TO_WOLD.get(lexnum, []):
                if d in valid_domains and d not in hits:
                    hits.append(d)

        syn_domain_cache[start_key] = hits[:2]
        return syn_domain_cache[start_key]

    out: dict[str, list[str]] = {}
    for lm, syn_keys in lemma_to_syns.items():
        scores: dict[str, float] = {}
        for pos_rank, sk in enumerate(syn_keys[:5]):
            doms = _classify_synset(sk)
            weight = 1.0 / (pos_rank + 1)
            for d in doms:
                scores[d] = scores.get(d, 0.0) + weight
        if scores:
            ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
            out[lm] = [d for d, _ in ranked[:2]]
    return out


def _normalise_lookup_word(word: str) -> str:
    """Normalise typographic apostrophes/ligatures and outer punctuation for lexicon lookup."""
    s = word.strip().lower()
    s = s.replace("\u2019", "'").replace("\u2018", "'").replace("\u02bc", "'").replace("\u2032", "'")
    s = s.replace("\u0153", "oe").replace("\u00e6", "ae")
    s = re.sub(r"^[^\w'_ -]+|[^\w'_ -]+$", "", s)
    return s.strip()


def _uk_us_spelling_variants(word: str) -> list[str]:
    """Generate ordered unique British <-> American spelling equivalents (excluding *word*)."""
    variants: list[str] = []

    def _add(cand: str) -> None:
        if cand and cand != word and cand not in variants:
            variants.append(cand)

    # -lful(ly|ness)? <-> -llful(ly|ness)? (e.g. skilfully <-> skillfully)
    m = re.match(r"^(.+?)(ll?ful(?:ly|ness)?)$", word)
    if m:
        stem, tail = m.group(1), m.group(2)
        _add(stem + ("ll" + tail[1:] if not tail.startswith("ll") else tail[1:]))

    # -our(s|ed|ing|able)? <-> -or(s|ed|ing|able)?
    m = re.match(r"^(.+?)(ou?r(s|ed|ing|able)?)$", word)
    if m:
        stem, tail, sfx = m.group(1), m.group(2), m.group(3) or ""
        _add(stem + ("or" + sfx if tail.startswith("our") else "our" + sfx))

    # -is(e|ed|es|ing|ation|er|ers) <-> -iz(e|ed|es|ing|ation|er|ers)
    m = re.match(r"^(.+?)i([sz])(e|ed|es|ing|ation|er|ers)$", word)
    if m:
        stem, mid, sfx = m.group(1), m.group(2), m.group(3)
        alt = "z" if mid == "s" else "s"
        _add(f"{stem}i{alt}{sfx}")

    # -re <-> -er (centre <-> center, manoeuvre <-> maneuver)
    if word.endswith("re") and len(word) > 3:
        _add(word[:-2] + "er")
    elif word.endswith("er") and len(word) > 3:
        _add(word[:-2] + "re")

    # -ogue(s)? <-> -og(s)?
    m = re.match(r"^(.+?)og(ues?|s?)$", word)
    if m:
        stem, tail = m.group(1), m.group(2)
        if tail.startswith("ue"):
            _add(f"{stem}og" + ("s" if tail.endswith("s") else ""))
        elif tail in {"", "s"}:
            _add(f"{stem}ogue{tail}")

    # -ence <-> -ense
    if word.endswith("ence") and len(word) > 5:
        _add(word[:-4] + "ense")
    elif word.endswith("ense") and len(word) > 5:
        _add(word[:-4] + "ence")

    # -ll(ing|ed|er|ers|ous) <-> -l(ing|ed|er|ers|ous)
    m = re.match(r"^(.+?)([aeio])(ll?)(ing|ed|er|ers|ous)$", word)
    if m:
        stem, vow, ll, sfx = m.group(1), m.group(2), m.group(3), m.group(4)
        alt_l = "l" if ll == "ll" else "ll"
        _add(f"{stem}{vow}{alt_l}{sfx}")

    # ae/oe ligature spellings <-> e (manoeuvre -> maneuver, anaemia -> anemia)
    if "oe" in word:
        _add(word.replace("oe", "e"))
        if word.endswith("oeuvre"):
            _add(word.replace("oeuvre", "euver"))
    if "ae" in word:
        _add(word.replace("ae", "e"))

    return variants


_DERIVATIONAL_PREFIXES: tuple[tuple[str, list[str]], ...] = (
    ("under", ["ʌ", "n", "d", "ə"]),
    ("over", ["ə", "w", "v", "ə"]),
    ("anti", ["æ", "n", "t", "i"]),
    ("semi", ["s", "e", "m", "i"]),
    ("fore", ["f", "ɔː"]),
    ("pre", ["p", "ɹ", "iː"]),
    ("dis", ["d", "ɪ", "s"]),
    ("mis", ["m", "ɪ", "s"]),
    ("non", ["n", "ɒ", "n"]),
    ("out", ["a", "w", "t"]),
    ("sub", ["s", "ʌ", "b"]),
    ("un", ["ʌ", "n"]),
    ("re", ["ɹ", "iː"]),
)


def _valid_ortho_stems_drop_e(base: str) -> list[str]:
    """Generate orthographic stem candidates when stripping a silent-e-dropping suffix (-ing/-ed/-er/-est)."""
    cands: list[str] = []
    # English words virtually never end in bare -v or -j without silent -e
    if not base.endswith(("v", "j")):
        cands.append(base)
    suppress_e = (
        base.endswith(("w", "x", "y", "ck", "ng"))
        or (len(base) >= 2 and base[-1] == base[-2])
    )
    if not suppress_e:
        cands.append(f"{base}e")
    if (
        len(base) >= 4
        and base[-1] == base[-2]
        and base[-1] in {"b", "d", "g", "l", "m", "n", "p", "r", "t"}
    ):
        cands.append(base[:-1])
    if base.endswith(("v", "j")):
        cands.append(base)
    return [c for c in dict.fromkeys(cands) if len(c) >= 4]


def _suffix_decompositions(word: str) -> list[tuple[list[str], str]]:
    """Return ordered ``(stem_candidates, suffix_kind)`` tuples for productive regular suffixes."""
    out: list[tuple[list[str], str]] = []
    if word.endswith("iness") and len(word) >= 9:
        out.append(([f"{word[:-5]}y"], "ness"))
    elif word.endswith("ness") and len(word) >= 8:
        out.append(([word[:-4]], "ness"))

    if word.endswith("iless") and len(word) >= 9:
        out.append(([f"{word[:-5]}y"], "less"))
    elif word.endswith("less") and len(word) >= 8:
        out.append(([word[:-4]], "less"))

    if word.endswith("ment") and len(word) >= 8:
        base = word[:-4]
        out.append(([c for c in (base, f"{base}e") if len(c) >= 4], "ment"))

    if word.endswith("iful") and len(word) >= 8:
        out.append(([f"{word[:-4]}y"], "ful"))
    elif word.endswith("ful") and len(word) >= 7:
        out.append(([word[:-3]], "ful"))

    if word.endswith("ing") and len(word) >= 7:
        stems = _valid_ortho_stems_drop_e(word[:-3])
        if stems:
            out.append((stems, "ing"))

    if word.endswith("iest") and len(word) >= 8:
        out.append(([f"{word[:-4]}y"], "est"))
    elif word.endswith("est") and len(word) >= 7:
        stems = _valid_ortho_stems_drop_e(word[:-3])
        if stems:
            out.append((stems, "est"))

    if word.endswith("ily") and len(word) >= 7:
        out.append(([f"{word[:-3]}y"], "ly"))
    elif word.endswith("ly") and len(word) >= 6:
        ly_cands = [word[:-2]]
        if word.endswith("le") is False and len(word) >= 5:
            ly_cands.append(f"{word[:-1]}e")
        out.append(([c for c in ly_cands if len(c) >= 4], "ly"))

    if word.endswith("ied") and len(word) >= 7:
        out.append(([f"{word[:-3]}y"], "ed"))
    elif word.endswith("ed") and len(word) >= 6:
        stems = _valid_ortho_stems_drop_e(word[:-2])
        if stems:
            out.append((stems, "ed"))

    if word.endswith("ier") and len(word) >= 7:
        out.append(([f"{word[:-3]}y"], "er"))
    elif word.endswith("er") and len(word) >= 6:
        stems = _valid_ortho_stems_drop_e(word[:-2])
        if stems:
            out.append((stems, "er"))

    if word.endswith("ies") and len(word) >= 7:
        out.append(([f"{word[:-3]}y"], "s"))
    elif word.endswith("es") and len(word) >= 6:
        es_cands = [word[:-2], word[:-1]]
        out.append(([c for c in dict.fromkeys(es_cands) if len(c) >= 4], "s"))
    elif word.endswith("s") and not word.endswith(("ss", "us", "is")) and len(word) >= 5:
        out.append(([word[:-1]], "s"))

    return out


def _suffix_allomorph_phones(stem_phones: list[str], kind: str) -> list[str]:
    """Compute British RP suffix IPA allomorph given *stem_phones* and suffix *kind*."""
    last = stem_phones[-1] if stem_phones else ""
    if kind == "ing":
        return ["ɪ", "ŋ"]
    if kind == "ly":
        return ["l", "i"]
    if kind == "ness":
        return ["n", "ə", "s"]
    if kind == "less":
        return ["l", "ə", "s"]
    if kind == "ful":
        return ["f", "ə", "l"]
    if kind == "ment":
        return ["m", "ə", "n", "t"]
    if kind == "er":
        return ["ə"]
    if kind == "est":
        return ["ɪ", "s", "t"]
    if kind == "ed":
        if last in {"t", "d"}:
            return ["ɪ", "d"]
        if last in {"p", "k", "f", "θ", "s", "ʃ", "t͡ʃ"}:
            return ["t"]
        return ["d"]
    if kind == "s":
        if last in {"s", "z", "ʃ", "ʒ", "t͡ʃ", "d͡ʒ"}:
            return ["ɪ", "z"]
        if last in {"p", "t", "k", "f", "θ"}:
            return ["s"]
        return ["z"]
    return []


class CachedWordNetPOSLookup:
    """Auto-cached permissive Princeton WordNet 3.0 lemma -> POS lookup table."""

    def __init__(self, cache_dir: Path | None = None, allow_network: bool = True) -> None:
        self.cache_dir = get_cache_dir(cache_dir)
        self.allow_network = allow_network
        self._index: dict[str, str] | None = None

    def _ensure_index(self) -> dict[str, str]:
        if self._index is not None:
            return self._index
        cache_path = self.cache_dir / "wordnet_pos_v1.json"
        if (
            not cache_path.exists()
            and network_allowed(self.allow_network)
            and not _is_download_paused("wordnet_pos_30")
        ):
            try:
                idx_texts: dict[str, str] = {}
                for pos_char, url in _WORDNET_INDEX_URLS.items():
                    idx_texts[pos_char] = _download_bytes(url, timeout=15.0).decode(
                        "utf-8", errors="ignore"
                    )
                built = parse_wordnet30_pos_index(idx_texts)
                if built:
                    cache_path.parent.mkdir(parents=True, exist_ok=True)
                    cache_path.write_text(json.dumps(built, ensure_ascii=False), encoding="utf-8")
            except (urllib.error.URLError, TimeoutError, OSError):
                _pause_download("wordnet_pos_30")
        if cache_path.exists():
            try:
                loaded = json.loads(cache_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    self._index = {str(k): str(v) for k, v in loaded.items()}
                    return self._index
            except (OSError, json.JSONDecodeError, UnicodeDecodeError):
                pass
        self._index = {}
        return self._index

    def lookup_pos(self, word: str) -> set[str]:
        idx = self._ensure_index()
        w = _normalise_lookup_word(word)
        if not idx or not w:
            return set()
        chars = idx.get(w, "")
        return {_WN_POS_CHAR_TO_UPOS[c] for c in chars if c in _WN_POS_CHAR_TO_UPOS}


def _record_dataset_usage(
    datasets_used: list[str],
    project_dir: Path | None,
    recorder: Callable[[Path, str, str, str, str], bool] | None,
    dataset_id: str,
) -> None:
    if dataset_id not in datasets_used:
        datasets_used.append(dataset_id)
    eff_recorder = recorder or _DEFAULT_DATASET_RECORDER
    if project_dir is not None and eff_recorder is not None and dataset_id in DATASET_METADATA:
        meta = DATASET_METADATA[dataset_id]
        eff_recorder(
            project_dir,
            meta["dataset_id"],
            meta["name"],
            meta["licence"],
            meta["url"],
        )


class LexicalMetadataResolver:
    """Two-tier lexical metadata resolver (permissive WordNet 3.0 + lemminflect, optional ShareAlike Kaikki)."""

    def __init__(
        self,
        licence_policy: str = "allow_sharealike",
        cache_dir: Path | None = None,
        allow_network: bool = True,
        project_dir: Path | None = None,
        dataset_recorder: Callable[[Path, str, str, str, str], bool] | None = None,
        wn_pos_lookup: CachedWordNetPOSLookup | None = None,
        kaikki_offline_db: Path | None = None,
        kaikki_index: KaikkiOfflineIndex | None = None,
        allow_live_kaikki: bool = True,
        kaikki_rate_limiter: Callable[[str], tuple[bool, str | None]] | None = None,
    ) -> None:
        self.licence_policy = licence_policy
        self.cache_dir = get_cache_dir(cache_dir)
        self.allow_network = allow_network
        self.allow_live_kaikki = allow_live_kaikki
        self.kaikki_rate_limiter = kaikki_rate_limiter
        self.project_dir = Path(project_dir) if project_dir is not None else None
        self._recorder = dataset_recorder
        self.datasets_used: list[str] = []
        self.rate_limited_words: list[str] = []
        self.rate_limit_tiers: list[str] = []
        self.stale_offline_words: list[str] = []
        self._wn_pos = wn_pos_lookup or CachedWordNetPOSLookup(
            cache_dir=self.cache_dir, allow_network=self.allow_network
        )
        self._kaikki_index: KaikkiOfflineIndex | None = (
            kaikki_index if self.licence_policy == "allow_sharealike" else None
        )
        if (
            self._kaikki_index is None
            and self.licence_policy == "allow_sharealike"
            and kaikki_offline_db is not None
            and Path(kaikki_offline_db).exists()
        ):
            self._kaikki_index = KaikkiOfflineIndex(Path(kaikki_offline_db))
        self._wikt_meta_cache: dict[str, dict[str, Any] | None] | None = None
        self._wikt_net_failures: int = 0

    def close(self) -> None:
        if self._kaikki_index is not None:
            self._kaikki_index.close()
            self._kaikki_index = None

    def _record_used(self, dataset_id: str) -> None:
        _record_dataset_usage(self.datasets_used, self.project_dir, self._recorder, dataset_id)

    def lookup_wordnet_pos(self, word: str) -> set[str]:
        pos_set = self._wn_pos.lookup_pos(word)
        if pos_set:
            self._record_used("xwnd_30")
        return pos_set

    def _load_wiktionary_meta_cache(self) -> dict[str, dict[str, Any] | None]:
        if self._wikt_meta_cache is not None:
            return self._wikt_meta_cache
        cache_path = self.cache_dir / "wiktionary_meta_cache.json"
        if cache_path.exists():
            try:
                loaded = json.loads(cache_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    self._wikt_meta_cache = loaded
                    return self._wikt_meta_cache
            except (OSError, json.JSONDecodeError, UnicodeDecodeError):
                pass
        self._wikt_meta_cache = {}
        return self._wikt_meta_cache

    def _save_wiktionary_meta_cache(self) -> None:
        if self._wikt_meta_cache is None or self.licence_policy != "allow_sharealike":
            return
        with _CACHE_IO_LOCK:
            cache_path = self.cache_dir / "wiktionary_meta_cache.json"
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(
                json.dumps(self._wikt_meta_cache, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

    def _check_live_kaikki_allowed(self, word: str) -> bool:
        scope = _ACTIVE_KAIKKI_SCOPE.get()
        if scope is not None and not scope.get("allow_live_kaikki", True):
            return False
        if not self.allow_live_kaikki:
            return False
        limiter = (scope.get("rate_limiter") if scope is not None else None) or self.kaikki_rate_limiter
        if limiter is None:
            return True
        allowed, tier = limiter(word)
        if not allowed:
            if word not in self.rate_limited_words:
                self.rate_limited_words.append(word)
            if tier and tier not in self.rate_limit_tiers:
                self.rate_limit_tiers.append(tier)
            if scope is not None:
                if word not in scope["rate_limited_words"]:
                    scope["rate_limited_words"].append(word)
                if tier and tier not in scope["rate_limit_tiers"]:
                    scope["rate_limit_tiers"].append(tier)
            return False
        return True

    def cache_wiktionary_meta_from_raw(self, word: str, raw_text: str) -> dict[str, Any] | None:
        """Parse and cache structured Kaikki metadata from an already-fetched JSONL payload."""
        if self.licence_policy != "allow_sharealike":
            return None
        w = _normalise_lookup_word(word)
        if not w:
            return None
        meta = extract_wiktionary_lexical_meta(raw_text)
        cache = self._load_wiktionary_meta_cache()
        cache[w] = meta
        try:
            self._save_wiktionary_meta_cache()
        except OSError:
            pass
        return meta

    def cache_wiktionary_404(self, word: str) -> None:
        """Record a 404 miss in metadata cache when already observed by pronunciation lookup."""
        if self.licence_policy != "allow_sharealike":
            return
        w = _normalise_lookup_word(word)
        if not w:
            return
        cache = self._load_wiktionary_meta_cache()
        if w not in cache:
            cache[w] = None
            try:
                self._save_wiktionary_meta_cache()
            except OSError:
                pass

    def lookup_wiktionary_meta(self, word: str) -> dict[str, Any] | None:
        """Fetch or read cached Kaikki lexical metadata (strictly gated on allow_sharealike)."""
        if self.licence_policy != "allow_sharealike":
            return None
        w = _normalise_lookup_word(word)
        if not w or not w[0].isalpha() or any(ch.isspace() for ch in w):
            return None
        cache = self._load_wiktionary_meta_cache()
        if w in cache:
            entry = cache[w]
            if entry:
                self._record_used("wiktionary_rp")
            return entry
        offline_missed = False
        if self._kaikki_index is not None:
            idx_hit = self._kaikki_index.lookup_meta(w)
            if idx_hit:
                self._record_used("wiktionary_rp")
                scope = _ACTIVE_KAIKKI_SCOPE.get()
                if scope is not None:
                    scope["offline_hits"] = int(scope["offline_hits"]) + 1
                return idx_hit
            offline_missed = True
        if (
            not network_allowed(self.allow_network)
            or _is_download_paused("wiktionary_rp_net")
            or not self._check_live_kaikki_allowed(w)
        ):
            return None
        scope = _ACTIVE_KAIKKI_SCOPE.get()
        if scope is not None:
            scope["live_hits"] = int(scope["live_hits"]) + 1
        c1 = urllib.parse.quote(w[0], safe="")
        c1c2 = urllib.parse.quote(w[:2] if len(w) >= 2 else w, safe="")
        w_enc = urllib.parse.quote(w, safe="")
        url = f"https://kaikki.org/dictionary/English/meaning/{c1}/{c1c2}/{w_enc}.jsonl"
        try:
            raw = _download_bytes(url, timeout=6.0)
            self._wikt_net_failures = 0
            _clear_download_pause("wiktionary_rp_net")
            meta = self.cache_wiktionary_meta_from_raw(w, raw.decode("utf-8", errors="ignore"))
            if meta:
                self._record_used("wiktionary_rp")
                if offline_missed and (
                    meta.get("form_of") or meta.get("alt_of") or meta.get("morphemes")
                ):
                    _record_offline_stale_hit(w, "meta", self.stale_offline_words)
            return meta
        except urllib.error.HTTPError as exc:
            self._wikt_net_failures = 0
            _clear_download_pause("wiktionary_rp_net")
            if exc.code == 404:
                self.cache_wiktionary_404(w)
            return None
        except (urllib.error.URLError, TimeoutError, OSError):
            self._wikt_net_failures += 1
            if self._wikt_net_failures >= 3:
                _pause_download("wiktionary_rp_net")
            return None
        except (http.client.HTTPException, UnicodeError, json.JSONDecodeError, ValueError):
            return None

    def verify_uncertain_token(
        self,
        surface: str,
        guessed_lemma: str,
        upos: str,
        tag: str,
        known_pos_lemmas: set[str],
    ) -> tuple[str, str]:
        """Verify uncertain POS/lemma using permissive Tier-1 (lemminflect + WordNet 3.0), then ShareAlike Kaikki."""
        low = surface.strip().lower()
        if not low or not low.isalpha():
            return upos, guessed_lemma

        # Tier 1a: permissive MIT lemminflect on irregular/OOV inflections
        if upos in {"NOUN", "VERB"} and tag in {"NNS", "VBD", "VBN", "VBG"}:
            try:
                import lemminflect

                cands = lemminflect.getLemma(low, upos=upos)
                if cands:
                    cand = cands[0].lower()
                    if cand != low and cand.isalpha():
                        if (
                            cand in known_pos_lemmas
                            or upos in self.lookup_wordnet_pos(cand)
                            or guessed_lemma == low
                        ):
                            return upos, cand
            except ImportError:
                pass

        # Tier 1b: permissive WordNet 3.0 POS disambiguation
        wn_surf = self.lookup_wordnet_pos(low)
        wn_lem = self.lookup_wordnet_pos(guessed_lemma)
        if (
            upos == "VERB"
            and tag in {"VBG", "VBN"}
            and "VERB" not in wn_surf
            and "VERB" not in wn_lem
            and "ADJ" in wn_surf
        ):
            return "ADJ", low

        # Tier 2: ShareAlike Kaikki metadata (form_of + POS verification)
        if self.licence_policy == "allow_sharealike":
            meta = self.lookup_wiktionary_meta(low)
            if meta:
                form_map = meta.get("form_of") or {}
                if upos in form_map and isinstance(form_map[upos], str):
                    f_lem = form_map[upos]
                    if f_lem and f_lem != guessed_lemma:
                        return upos, f_lem
                w_pos = set(meta.get("pos") or [])
                if upos == "VERB" and tag in {"VBG", "VBN"} and "VERB" not in w_pos and "ADJ" in w_pos:
                    return "ADJ", low

        return upos, guessed_lemma


class PronunciationResolver:
    """Licence-aware, local-first OOV English RP pronunciation resolver with permanent caching."""

    def __init__(
        self,
        licence_policy: str = "allow_sharealike",
        cache_dir: Path | None = None,
        allow_network: bool = True,
        project_dir: Path | None = None,
        dataset_recorder: Callable[[Path, str, str, str, str], bool] | None = None,
        meta_resolver: LexicalMetadataResolver | None = None,
        kaikki_offline_db: Path | None = None,
        allow_live_kaikki: bool = True,
        kaikki_rate_limiter: Callable[[str], tuple[bool, str | None]] | None = None,
    ) -> None:
        self.licence_policy = licence_policy
        self.cache_dir = get_cache_dir(cache_dir)
        self.allow_network = allow_network
        self.allow_live_kaikki = allow_live_kaikki
        self.kaikki_rate_limiter = kaikki_rate_limiter
        self.project_dir = Path(project_dir) if project_dir is not None else None
        self._recorder = dataset_recorder
        self.warnings: list[str] = []
        self.datasets_used: list[str] = []
        self.rate_limited_words: list[str] = []
        self.rate_limit_tiers: list[str] = []
        self.stale_offline_words: list[str] = []

        self._kaikki_index: KaikkiOfflineIndex | None = None
        if (
            self.licence_policy == "allow_sharealike"
            and kaikki_offline_db is not None
            and Path(kaikki_offline_db).exists()
        ):
            self._kaikki_index = KaikkiOfflineIndex(Path(kaikki_offline_db))

        self._britfone_variants: dict[str, list[list[str]]] | None = None
        self._cmudict_variants: dict[str, list[tuple[list[str], bool | None]]] | None = None
        self._wikt_cache: dict[str, list[str] | None] | None = None
        self._warned_words: set[str] = set()
        self._wikt_net_failures: int = 0
        self._meta_resolver = meta_resolver or LexicalMetadataResolver(
            licence_policy=self.licence_policy,
            cache_dir=self.cache_dir,
            allow_network=self.allow_network,
            project_dir=self.project_dir,
            dataset_recorder=self._recorder,
            kaikki_offline_db=kaikki_offline_db,
            kaikki_index=self._kaikki_index,
            allow_live_kaikki=self.allow_live_kaikki,
            kaikki_rate_limiter=self.kaikki_rate_limiter,
        )

    def close(self) -> None:
        """Close any opened SQLite connection handles cleanly (important on Windows)."""
        if self._meta_resolver._kaikki_index is not None and self._meta_resolver._kaikki_index is not self._kaikki_index:
            self._meta_resolver.close()
        if self._kaikki_index is not None:
            self._kaikki_index.close()
            self._kaikki_index = None
            self._meta_resolver._kaikki_index = None

    def _record_used(self, dataset_id: str) -> None:
        _record_dataset_usage(self.datasets_used, self.project_dir, self._recorder, dataset_id)

    def _ensure_britfone(self) -> dict[str, list[list[str]]]:
        if self._britfone_variants is not None:
            return self._britfone_variants
        cache_path = self.cache_dir / "britfone.main.3.0.1.csv"
        if not cache_path.exists() and network_allowed(self.allow_network) and not _is_download_paused("britfone"):
            try:
                raw = _download_bytes(DATASET_METADATA["britfone"]["url"], timeout=10.0)
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                cache_path.write_bytes(raw)
            except (urllib.error.URLError, TimeoutError, OSError):
                _pause_download("britfone")
        if cache_path.exists():
            self._britfone_variants = parse_britfone_csv_variants(
                cache_path.read_text(encoding="utf-8", errors="ignore")
            )
        else:
            self._britfone_variants = {}
        return self._britfone_variants

    def _ensure_cmudict(self) -> dict[str, list[tuple[list[str], bool | None]]]:
        if self._cmudict_variants is not None:
            return self._cmudict_variants
        cache_path = self.cache_dir / "cmudict.dict"
        if not cache_path.exists() and network_allowed(self.allow_network) and not _is_download_paused("cmudict_rp"):
            try:
                raw = _download_bytes(DATASET_METADATA["cmudict_rp"]["url"], timeout=12.0)
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                cache_path.write_bytes(raw)
            except (urllib.error.URLError, TimeoutError, OSError):
                _pause_download("cmudict_rp")
        if cache_path.exists():
            self._cmudict_variants = parse_cmudict_variants(
                cache_path.read_text(encoding="utf-8", errors="ignore")
            )
        else:
            self._cmudict_variants = {}
        return self._cmudict_variants

    def _load_wiktionary_cache(self) -> dict[str, list[str] | None]:
        if self._wikt_cache is not None:
            return self._wikt_cache
        cache_path = self.cache_dir / "wiktionary_rp_cache.json"
        if cache_path.exists():
            try:
                self._wikt_cache = json.loads(cache_path.read_text(encoding="utf-8"))
                return self._wikt_cache  # type: ignore[return-value]
            except (OSError, json.JSONDecodeError, UnicodeDecodeError):
                pass
        self._wikt_cache = {}
        return self._wikt_cache

    def _save_wiktionary_cache(self) -> None:
        if self._wikt_cache is None:
            return
        with _CACHE_IO_LOCK:
            cache_path = self.cache_dir / "wiktionary_rp_cache.json"
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(self._wikt_cache, ensure_ascii=False, indent=2), encoding="utf-8")

    def _check_live_kaikki_allowed(self, word: str) -> bool:
        scope = _ACTIVE_KAIKKI_SCOPE.get()
        if scope is not None and not scope.get("allow_live_kaikki", True):
            return False
        if not self.allow_live_kaikki:
            return False
        limiter = (scope.get("rate_limiter") if scope is not None else None) or self.kaikki_rate_limiter
        if limiter is None:
            return True
        allowed, tier = limiter(word)
        if not allowed:
            if word not in self.rate_limited_words:
                self.rate_limited_words.append(word)
            if tier and tier not in self.rate_limit_tiers:
                self.rate_limit_tiers.append(tier)
            if scope is not None:
                if word not in scope["rate_limited_words"]:
                    scope["rate_limited_words"].append(word)
                if tier and tier not in scope["rate_limit_tiers"]:
                    scope["rate_limit_tiers"].append(tier)
            return False
        return True

    def _lookup_wiktionary_rp(self, word: str, pos: str | None = None) -> list[str] | None:
        w = _normalise_lookup_word(word)
        if not w or not w[0].isalpha() or any(ch.isspace() for ch in w):
            return None
        pos_key = (pos or "").strip().upper()
        cache_key = f"{w}|{pos_key}" if pos_key else w
        cache = self._load_wiktionary_cache()
        if cache_key in cache:
            return list(cache[cache_key]) if cache[cache_key] else None
        if not pos_key and w in cache:
            return list(cache[w]) if cache[w] else None
        # Allow bare word fallback for un-tagged test caches when pos-specific key missing
        if pos_key and cache_key not in cache and w in cache and not network_allowed(self.allow_network):
            return list(cache[w]) if cache[w] else None
        if self.licence_policy != "allow_sharealike":
            return None
        offline_missed = False
        if self._kaikki_index is not None:
            idx_ipa = self._kaikki_index.lookup_ipa(w, pos=pos)
            if idx_ipa:
                cache[cache_key] = idx_ipa
                scope = _ACTIVE_KAIKKI_SCOPE.get()
                if scope is not None:
                    scope["offline_hits"] = int(scope["offline_hits"]) + 1
                return list(idx_ipa)
            offline_missed = True
        if (
            not network_allowed(self.allow_network)
            or _is_download_paused("wiktionary_rp_net")
            or not self._check_live_kaikki_allowed(w)
        ):
            return None
        scope = _ACTIVE_KAIKKI_SCOPE.get()
        if scope is not None:
            scope["live_hits"] = int(scope["live_hits"]) + 1
        c1 = urllib.parse.quote(w[0], safe="")
        c1c2 = urllib.parse.quote(w[:2] if len(w) >= 2 else w, safe="")
        w_enc = urllib.parse.quote(w, safe="")
        url = f"https://kaikki.org/dictionary/English/meaning/{c1}/{c1c2}/{w_enc}.jsonl"
        try:
            raw = _download_bytes(url, timeout=6.0)
            self._wikt_net_failures = 0
            _clear_download_pause("wiktionary_rp_net")
            raw_text = raw.decode("utf-8", errors="ignore")
            self._meta_resolver.cache_wiktionary_meta_from_raw(w, raw_text)
            ipa = extract_wiktionary_rp_ipa(raw_text, pos=pos)
            cache[cache_key] = ipa
            try:
                self._save_wiktionary_cache()
            except OSError:
                pass
            if ipa and offline_missed:
                _record_offline_stale_hit(w, "ipa", self.stale_offline_words)
            return list(ipa) if ipa else None
        except urllib.error.HTTPError as exc:
            self._wikt_net_failures = 0
            _clear_download_pause("wiktionary_rp_net")
            if exc.code == 404:
                self._meta_resolver.cache_wiktionary_404(w)
                cache[cache_key] = None
                try:
                    self._save_wiktionary_cache()
                except OSError:
                    pass
            return None
        except (urllib.error.URLError, TimeoutError, OSError):
            self._wikt_net_failures += 1
            if self._wikt_net_failures >= 3:
                _pause_download("wiktionary_rp_net")
            return None
        except (http.client.HTTPException, UnicodeError, json.JSONDecodeError, ValueError):
            return None

    def _lookup_local_only(self, key: str, pos: str | None = None) -> tuple[list[str] | None, str]:
        """Lookup exact *key* using only local dictionaries/caches (zero network requests)."""
        brit = self._ensure_britfone()
        if key in brit:
            self._record_used("britfone")
            chosen = _select_britfone_variant_for_pos(key, brit[key], pos=pos)
            return chosen, "britfone"

        if self.licence_policy == "allow_sharealike":
            cache = self._load_wiktionary_cache()
            pos_key = (pos or "").strip().upper()
            c_hit: list[str] | None = None
            if pos_key and cache.get(f"{key}|{pos_key}"):
                c_hit = list(cache[f"{key}|{pos_key}"] or [])
            elif cache.get(key):
                c_hit = list(cache[key] or [])
            elif pos_key:
                # Match any cached POS entry for the same word if specific POS isn't cached
                for k, v in cache.items():
                    if k.startswith(f"{key}|") and v:
                        c_hit = list(v)
                        break
            if c_hit:
                self._record_used("wiktionary_rp")
                return c_hit, "wiktionary_rp"
            if self._kaikki_index is not None:
                idx_ipa = self._kaikki_index.lookup_ipa(key, pos=pos)
                if idx_ipa:
                    self._record_used("wiktionary_rp")
                    scope = _ACTIVE_KAIKKI_SCOPE.get()
                    if scope is not None:
                        scope["offline_hits"] = int(scope["offline_hits"]) + 1
                    return list(idx_ipa), "wiktionary_rp"

        cmu = self._ensure_cmudict()
        if key in cmu:
            self._record_used("cmudict_rp")
            return _select_cmu_variant(key, cmu[key], pos=pos), "cmudict_rp"

        return None, "fallback_g2p"

    def _resolve_closed_compound(self, key: str) -> tuple[list[str] | None, str]:
        """Split a closed alphabetic compound into two known constituent words (local first, <=2 Kaikki probes)."""
        if len(key) < 6 or not key.isalpha():
            return None, "fallback_g2p"

        brit = self._ensure_britfone()
        cmu = self._ensure_cmudict()
        wikt_cache = self._load_wiktionary_cache() if self.licence_policy == "allow_sharealike" else {}

        def _has_local(part: str) -> bool:
            if len(part) == 3:
                return part in brit
            if part in brit or part in cmu:
                return True
            if wikt_cache:
                if wikt_cache.get(part):
                    return True
                for ck, cv in wikt_cache.items():
                    if ck.startswith(f"{part}|") and cv:
                        return True
            if (
                self.licence_policy == "allow_sharealike"
                and self._kaikki_index is not None
                and self._kaikki_index.lookup_ipa(part)
            ):
                return True
            return False

        # Pass 1: local-only split
        local_candidates: list[tuple[tuple[int, int], str, str]] = []
        for i in range(3, len(key) - 2):
            left, right = key[:i], key[i:]
            if _has_local(left) and _has_local(right):
                score = (int(left in brit) + int(right in brit), min(len(left), len(right)))
                local_candidates.append((score, left, right))

        if local_candidates:
            local_candidates.sort(key=lambda item: item[0], reverse=True)
            _, best_l, best_r = local_candidates[0]
            l_phones, l_src = self._lookup_local_only(best_l)
            r_phones, r_src = self._lookup_local_only(best_r)
            if l_phones and r_phones:
                srcs = {l_src, r_src}
                out_src = "cmudict_rp" if "cmudict_rp" in srcs else ("wiktionary_rp" if "wiktionary_rp" in srcs else "britfone")
                return l_phones + r_phones, out_src

        # Pass 2: at most 2 targeted Kaikki probes when one half is a strong >=4-char Britfone word
        if (
            self.licence_policy == "allow_sharealike"
            and network_allowed(self.allow_network)
            and not _is_download_paused("wiktionary_rp_net")
        ):
            probe_cands: list[tuple[tuple[int, int], str, str, bool]] = []
            for i in range(3, len(key) - 2):
                left, right = key[:i], key[i:]
                if len(left) >= 4 and left in brit and len(right) >= 3:
                    probe_cands.append(((len(left), min(len(left), len(right))), left, right, False))
                if len(right) >= 4 and right in brit and len(left) >= 3:
                    probe_cands.append(((len(right), min(len(left), len(right))), left, right, True))
            probe_cands.sort(key=lambda item: item[0], reverse=True)
            probed_unknowns: set[str] = set()
            for _, left, right, probe_left in probe_cands:
                unknown = left if probe_left else right
                known = right if probe_left else left
                if unknown in probed_unknowns:
                    continue
                if len(probed_unknowns) >= 2:
                    break
                probed_unknowns.add(unknown)
                unk_phones = self._lookup_wiktionary_rp(unknown)
                if unk_phones:
                    known_phones, _ = self._lookup_local_only(known)
                    if known_phones:
                        self._record_used("britfone")
                        self._record_used("wiktionary_rp")
                        combined = (unk_phones + known_phones) if probe_left else (known_phones + unk_phones)
                        return combined, "wiktionary_rp"

        return None, "fallback_g2p"

    def _lookup_single_word(self, key: str, pos: str | None = None) -> tuple[list[str] | None, str]:
        brit = self._ensure_britfone()
        if key in brit:
            self._record_used("britfone")
            vars_list = brit[key]
            wikt_hint: list[str] | None = None
            # Only consult Wiktionary as a disambiguating hint if residual vowel ambiguity isn't covered
            if (
                self.licence_policy == "allow_sharealike"
                and len(vars_list) > 1
                and pos
                and (key, pos.strip().upper()) not in _VOWEL_HOMOGRAPH_HINTS
                and (key, pos.strip().upper()) not in {("the", "DET"), ("a", "DET")}
            ):
                # Re-run rules 1-3 via _select to avoid unnecessary Kaikki calls when already unambiguous
                s_pass = _select_britfone_variant_for_pos(key, vars_list, pos=pos)
                if len(vars_list) > 2 and s_pass == _normalise_britfone_tokens(vars_list[0]):
                    wikt_hint = self._lookup_wiktionary_rp(key, pos=pos)
                    if wikt_hint:
                        self._record_used("wiktionary_rp")
            chosen = _select_britfone_variant_for_pos(key, vars_list, pos=pos, wiktionary_hint=wikt_hint)
            return chosen, "britfone"

        if self.licence_policy == "allow_sharealike":
            wikt_ipa = self._lookup_wiktionary_rp(key, pos=pos)
            if wikt_ipa:
                self._record_used("wiktionary_rp")
                return list(wikt_ipa), "wiktionary_rp"

        cmu = self._ensure_cmudict()
        if key in cmu:
            self._record_used("cmudict_rp")
            return _select_cmu_variant(key, cmu[key], pos=pos), "cmudict_rp"

        return None, "fallback_g2p"

    def _resolve_affixed_word(self, key: str) -> tuple[list[str] | None, str]:
        """Decompose regular stress-neutral English derivational prefixes/suffixes (local-first, <=2 Kaikki probes)."""
        if len(key) < 6 or not key.isalpha():
            return None, "fallback_g2p"

        # Tier 1 candidates: (prefix_phones, stem, suffix_kind)
        tier1: list[tuple[list[str], str, str]] = []
        # 1a. Suffix only
        for stems, s_kind in _suffix_decompositions(key):
            for st in stems:
                tier1.append(([], st, s_kind))

        # 1b. One prefix + optional one suffix
        tier2: list[tuple[list[str], str, str]] = []
        for pref, p_phones in _DERIVATIONAL_PREFIXES:
            if key.startswith(pref) and len(key) - len(pref) >= 4:
                rest = key[len(pref) :]
                for stems, s_kind in _suffix_decompositions(rest):
                    for st in stems:
                        tier1.append((list(p_phones), st, s_kind))
                tier1.append((list(p_phones), rest, ""))

                # Tier 2 (local-only): second stress-neutral prefix + optional suffix
                for pref2, p2_phones in _DERIVATIONAL_PREFIXES:
                    if rest.startswith(pref2) and len(rest) - len(pref2) >= 4:
                        rest2 = rest[len(pref2) :]
                        combo_pref = list(p_phones) + list(p2_phones)
                        for stems2, s2_kind in _suffix_decompositions(rest2):
                            for st2 in stems2:
                                tier2.append((combo_pref, st2, s2_kind))
                        tier2.append((combo_pref, rest2, ""))

        # Pass 1: Tier 1 local-only lookup (zero network)
        for p_phones, stem, s_kind in tier1:
            st_phones, st_src = self._lookup_local_only(stem)
            if st_phones:
                suf = _suffix_allomorph_phones(st_phones, s_kind) if s_kind else []
                return p_phones + st_phones + suf, st_src

        # Pass 2: at most 2 targeted Kaikki probes on Tier 1 stems (sharealike + network enabled)
        if (
            self.licence_policy == "allow_sharealike"
            and network_allowed(self.allow_network)
            and not _is_download_paused("wiktionary_rp_net")
        ):
            probed: set[str] = set()
            for p_phones, stem, s_kind in tier1:
                if len(stem) < 4 or stem in probed:
                    continue
                if len(probed) >= 2:
                    break
                probed.add(stem)
                w_phones = self._lookup_wiktionary_rp(stem)
                if w_phones:
                    self._record_used("wiktionary_rp")
                    suf = _suffix_allomorph_phones(w_phones, s_kind) if s_kind else []
                    return p_phones + w_phones + suf, "wiktionary_rp"

        # Pass 3: Tier 2 (double prefix + optional suffix) local-only lookup
        for p_phones, stem, s_kind in tier2:
            st_phones, st_src = self._lookup_local_only(stem)
            if st_phones:
                suf = _suffix_allomorph_phones(st_phones, s_kind) if s_kind else []
                return p_phones + st_phones + suf, st_src

        return None, "fallback_g2p"

    def _resolve_via_wiktionary_etymology(
        self,
        token: str,
        pos: str | None = None,
        _depth: int = 0,
        _visited: frozenset[str] = frozenset(),
    ) -> tuple[list[str] | None, str]:
        """Follow bounded synchronic Kaikki ``alt_of`` and English ``etymology_templates`` (ShareAlike only)."""
        if self.licence_policy != "allow_sharealike" or _depth >= 2 or token in _visited:
            return None, "fallback_g2p"

        meta = self._meta_resolver.lookup_wiktionary_meta(token)
        if not meta:
            return None, "fallback_g2p"

        next_visited = _visited | {token}

        # 1. Explicit spelling-variant redirects (e.g. 'shew' -> 'show')
        for alt in (meta.get("alt_of") or [])[:2]:
            if isinstance(alt, str) and alt.isalpha() and alt not in next_visited:
                a_phones, _ = self._resolve_single_token(
                    alt, pos=pos, _depth=_depth + 1, _visited=next_visited
                )
                if a_phones:
                    self._record_used("wiktionary_rp")
                    return a_phones, "wiktionary_rp"

        # 2. Modern English synchronic compound/affix templates (strictly stress-neutral suffixes only)
        prefix_ipa_map = dict(_DERIVATIONAL_PREFIXES)
        stress_neutral_suffixes = {
            "ing": "ing",
            "ly": "ly",
            "ness": "ness",
            "less": "less",
            "ful": "ful",
            "ment": "ment",
            "ed": "ed",
            "er": "er",
            "est": "est",
            "s": "s",
            "es": "s",
        }
        for entry in meta.get("morphemes") or []:
            parts = entry.get("parts") or []
            if not (2 <= len(parts) <= 3):
                continue

            # Validate every morpheme before resolving (rejects stress-shifting suffixes like -tion/-ic/-ity)
            valid = True
            has_root = False
            for part in parts:
                if not isinstance(part, str) or not part:
                    valid = False
                    break
                if part.endswith("-"):
                    if part[:-1] not in prefix_ipa_map:
                        valid = False
                        break
                elif part.startswith("-"):
                    if part[1:] not in stress_neutral_suffixes:
                        valid = False
                        break
                else:
                    if not part.isalpha() or len(part) < 3 or part in next_visited:
                        valid = False
                        break
                    has_root = True
            if not valid or not has_root:
                continue

            combined: list[str] = []
            all_ok = True
            for part in parts:
                if part.endswith("-"):
                    combined.extend(prefix_ipa_map[part[:-1]])
                elif part.startswith("-"):
                    if not combined:
                        all_ok = False
                        break
                    combined.extend(_suffix_allomorph_phones(combined, stress_neutral_suffixes[part[1:]]))
                else:
                    r_phones, _ = self._resolve_single_token(
                        part, pos=None, _depth=_depth + 1, _visited=next_visited
                    )
                    if not r_phones:
                        all_ok = False
                        break
                    combined.extend(r_phones)
            if all_ok and combined:
                self._record_used("wiktionary_rp")
                return combined, "wiktionary_rp"

        return None, "fallback_g2p"

    def _resolve_single_token(
        self,
        token: str,
        pos: str | None = None,
        _depth: int = 0,
        _visited: frozenset[str] = frozenset(),
    ) -> tuple[list[str] | None, str]:
        phones, src = self._lookup_single_word(token, pos=pos)
        if phones:
            return phones, src

        variants = _uk_us_spelling_variants(token)
        for var in variants:
            v_phones, v_src = self._lookup_local_only(var, pos=pos)
            if v_phones:
                return v_phones, v_src
        if self.licence_policy == "allow_sharealike":
            for var in variants:
                wikt_ipa = self._lookup_wiktionary_rp(var, pos=pos)
                if wikt_ipa:
                    self._record_used("wiktionary_rp")
                    return list(wikt_ipa), "wiktionary_rp"

        if _depth >= 2 or token in _visited:
            return None, "fallback_g2p"

        if self.licence_policy == "allow_sharealike":
            ety_phones, ety_src = self._resolve_via_wiktionary_etymology(
                token, pos=pos, _depth=_depth, _visited=_visited
            )
            if ety_phones:
                return ety_phones, ety_src

        comp_phones, comp_src = self._resolve_closed_compound(token)
        if comp_phones:
            return comp_phones, comp_src

        return self._resolve_affixed_word(token)

    def _resolve_candidate(self, cand: str, pos: str | None = None) -> tuple[list[str] | None, str]:
        norm = _normalise_lookup_word(cand)
        if not norm:
            return None, "fallback_g2p"

        if any(sep in norm for sep in (" ", "_", "-")):
            # Check local exact forms (without sending whitespace to single-word Kaikki URL)
            loc_phones, loc_src = self._lookup_local_only(norm, pos=pos)
            if loc_phones:
                return loc_phones, loc_src
            if "_" in norm:
                spaced = norm.replace("_", " ")
                loc_phones, loc_src = self._lookup_local_only(spaced, pos=pos)
                if loc_phones:
                    return loc_phones, loc_src

            parts = [p for p in re.split(r"[\s_-]+", norm) if p]
            if len(parts) > 1:
                combined: list[str] = []
                part_sources: set[str] = set()
                all_resolved = True
                for idx, part in enumerate(parts):
                    p_pos = pos if idx == 0 else None
                    p_phones, p_src = self._resolve_single_token(part, pos=p_pos)
                    if not p_phones:
                        all_resolved = False
                        break
                    combined.extend(p_phones)
                    part_sources.add(p_src)
                if all_resolved and combined:
                    chosen_src = (
                        "cmudict_rp"
                        if "cmudict_rp" in part_sources
                        else ("wiktionary_rp" if "wiktionary_rp" in part_sources else next(iter(part_sources)))
                    )
                    return combined, chosen_src
            return None, "fallback_g2p"

        return self._resolve_single_token(norm, pos=pos)

    def lookup(
        self,
        word: str,
        pos: str | None = None,
        fallback_forms: list[str] | None = None,
    ) -> tuple[list[str] | None, str]:
        """Resolve British English (RP) IPA for *word* via the configured licence tier order."""
        phones, src = self._resolve_candidate(word, pos=pos)
        if phones:
            return phones, src

        if fallback_forms:
            for fb in fallback_forms:
                fb_phones, fb_src = self._resolve_candidate(fb, pos=pos)
                if fb_phones:
                    return fb_phones, fb_src

        key = _normalise_lookup_word(word).replace("_", " ") or word.strip().lower()
        if key and key not in self._warned_words:
            self._warned_words.add(key)
            if len(self.warnings) < 200:
                self.warnings.append(
                    f"Used offline rule-based G2P pronunciation fallback for '{key}' "
                    f"(external pronunciation datasets unavailable or entry absent)."
                )
        return None, "fallback_g2p"


class CachedXWNDLookup:
    """Auto-cached Princeton WordNet 3.0 hypernym + lexname semantic-domain lookup."""

    def __init__(
        self,
        xwnd_to_wold: dict[str, list[str]],
        valid_domains: set[str],
        cache_dir: Path | None = None,
        allow_network: bool = True,
    ) -> None:
        self._xwnd_to_wold = xwnd_to_wold
        self._valid_domains = valid_domains
        self.cache_dir = get_cache_dir(cache_dir)
        self.allow_network = allow_network
        self._index: dict[str, list[str]] | None = None

    def _ensure_index(self) -> dict[str, list[str]]:
        if self._index is not None:
            return self._index
        cache_path = self.cache_dir / "wordnet_domains_v1.json"
        if not cache_path.exists() and network_allowed(self.allow_network) and not _is_download_paused("xwnd_30"):
            try:
                data_texts: dict[str, str] = {}
                for pos_char, url in _WORDNET_DATA_URLS.items():
                    data_texts[pos_char] = _download_bytes(url, timeout=15.0).decode(
                        "utf-8", errors="ignore"
                    )
                built = parse_wordnet30_domains(data_texts, self._valid_domains)
                if built:
                    cache_path.parent.mkdir(parents=True, exist_ok=True)
                    cache_path.write_text(json.dumps(built, ensure_ascii=False), encoding="utf-8")
            except (urllib.error.URLError, TimeoutError, OSError):
                _pause_download("xwnd_30")
        if cache_path.exists():
            try:
                self._index = json.loads(cache_path.read_text(encoding="utf-8"))
                return self._index  # type: ignore[return-value]
            except (OSError, json.JSONDecodeError, UnicodeDecodeError):
                pass
        self._index = {}
        return self._index

    def lookup(self, concept_id: str) -> list[str]:
        idx = self._ensure_index()
        if not idx:
            return []
        lemma = concept_id.split("|", 1)[0].strip().lower()
        exact = idx.get(lemma) or idx.get(lemma.replace(" ", "_"))
        if exact:
            return list(exact)

        if lemma.isalpha():
            for var in _uk_us_spelling_variants(lemma):
                if var in idx:
                    return list(idx[var])

            stem_cands: list[str] = []
            for stems, _ in _suffix_decompositions(lemma):
                stem_cands.extend(stems)
            for pref, _ in _DERIVATIONAL_PREFIXES:
                if lemma.startswith(pref) and len(lemma) - len(pref) >= 4:
                    rest = lemma[len(pref) :]
                    stem_cands.append(rest)
                    for stems, _ in _suffix_decompositions(rest):
                        stem_cands.extend(stems)

            for cand in stem_cands:
                if cand in idx:
                    return list(idx[cand])

            try:
                import lemminflect

                all_lems = lemminflect.getAllLemmas(lemma)
                for lems in all_lems.values():
                    for cand in lems:
                        c_low = cand.lower()
                        if c_low in idx:
                            return list(idx[c_low])
            except ImportError:
                pass
        return []



def prebake_permissive_dictionaries(cache_dir: Path | None = None) -> dict[str, Path]:
    """Download and verify permissive local caches (Britfone, CMUdict, WordNet 3.0) into *cache_dir*."""
    target_dir = get_cache_dir(cache_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    resolver = PronunciationResolver(
        licence_policy="permissive_only",
        cache_dir=target_dir,
        allow_network=True,
    )
    resolver._ensure_britfone()
    resolver._ensure_cmudict()
    resolver._meta_resolver._wn_pos._ensure_index()
    CachedXWNDLookup(
        xwnd_to_wold={},
        valid_domains=set(),
        cache_dir=target_dir,
        allow_network=True,
    )._ensure_index()
    out: dict[str, Path] = {}
    for fname in ("britfone.main.3.0.1.csv", "cmudict.dict", "wordnet30_pos_v1.json", "wordnet_domains_v1.json"):
        p = target_dir / fname
        if p.exists():
            out[fname] = p
    return out
