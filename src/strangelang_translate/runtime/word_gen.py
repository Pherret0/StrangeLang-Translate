"""Pure, deterministic phonological word, affix, compound, and OOV root synthesis."""

from __future__ import annotations

import hashlib
import random
from typing import Any, Literal

from strangelang_translate.models.lexicon import Lexeme, UniversalPOS
from strangelang_translate.models.morphosyntax import SyntaxProfile
from strangelang_translate.models.phonology import (
    TONE_TO_FEATURE,
    FeatureEngine,
    PhonologyConfig,
    RegisterComplex,
    WordGenConfig,
    get_feature_engine,
)
from strangelang_translate.models.segment import parse_segment
from strangelang_translate.runtime.oov_eval import apply_word_normalisation
from strangelang_translate.runtime.sound_eval import _sonority_rank

# Curated cross-linguistic transparent compounds: lemma -> list of candidate (modifier, head) pairs.
# Multiple pairs let each proto-language pick the first pair present in its lexicon.
TRANSPARENT_COMPOUNDS: dict[str, list[tuple[str, str]]] = {
    "campfire": [("fire", "camp"), ("cook", "fire"), ("cook", "heat"), ("fire", "wood")],
    "firewood": [("fire", "wood"), ("burn", "wood")],
    "woodland": [("wood", "land"), ("tree", "land")],
    "forest": [("tree", "land"), ("many", "tree")],
    "highland": [("high", "land"), ("mountain", "land")],
    "lowland": [("low", "land"), ("flat", "land")],
    "homeland": [("home", "land"), ("house", "earth")],
    "farmland": [("farm", "land"), ("field", "earth")],
    "farmhouse": [("farm", "house"), ("field", "house")],
    "watchtower": [("watch", "tower"), ("see", "tower")],
    "lighthouse": [("light", "house"), ("fire", "tower")],
    "seashore": [("sea", "shore"), ("water", "land")],
    "seabird": [("sea", "bird"), ("water", "bird")],
    "shipyard": [("ship", "yard"), ("ship", "house"), ("ship", "place")],
    "warship": [("war", "ship"), ("fight", "ship")],
    "battlefield": [("battle", "field"), ("war", "land"), ("fight", "earth")],
    "sunrise": [("sun", "rise"), ("day", "start")],
    "sunset": [("sun", "set"), ("sun", "fall"), ("day", "end")],
    "sunlight": [("sun", "light"), ("day", "light")],
    "sunbeam": [("sun", "light"), ("sun", "ray")],
    "moonlight": [("moon", "light"), ("night", "light")],
    "starlight": [("star", "light")],
    "starship": [("star", "ship")],
    "daylight": [("day", "light"), ("sun", "light")],
    "daybreak": [("day", "break"), ("sun", "rise")],
    "midnight": [("middle", "night"), ("dark", "night")],
    "waterfall": [("water", "fall"), ("river", "fall")],
    "raindrop": [("rain", "drop"), ("rain", "water")],
    "rainbow": [("rain", "bow"), ("sky", "bow")],
    "snowstorm": [("snow", "storm"), ("snow", "wind")],
    "windstorm": [("wind", "storm"), ("strong", "wind")],
    "thunderstorm": [("thunder", "storm"), ("thunder", "rain")],
    "earthquake": [("earth", "shake"), ("land", "shake"), ("earth", "move")],
    "wildfire": [("wild", "fire"), ("great", "fire")],
    "windmill": [("wind", "mill"), ("wind", "wheel")],
    "blacksmith": [("iron", "make"), ("black", "smith"), ("iron", "worker")],
    "goldsmith": [("gold", "make"), ("gold", "smith")],
    "silversmith": [("silver", "make"), ("silver", "smith")],
    "bloodline": [("blood", "line"), ("blood", "path")],
    "graveyard": [("grave", "yard"), ("dead", "field"), ("die", "place")],
    "footstep": [("foot", "step"), ("foot", "walk")],
    "doorway": [("door", "way"), ("door", "path")],
    "pathway": [("path", "way"), ("walk", "way")],
    "roadway": [("road", "way")],
    "crossroads": [("cross", "road"), ("two", "road")],
    "hilltop": [("hill", "top"), ("hill", "head")],
    "mountain": [("high", "stone"), ("great", "hill")],
    "swordfish": [("sword", "fish")],
    "bookshelf": [("book", "shelf"), ("book", "wood")],
    "frostbite": [("frost", "bite"), ("cold", "bite")],
    "snowball": [("snow", "ball"), ("snow", "stone")],
    "riverbank": [("river", "bank"), ("river", "edge")],
    "headline": [("head", "line")],
    "heartbeat": [("heart", "beat"), ("heart", "hit")],
    "handshake": [("hand", "shake")],
    "homework": [("home", "work"), ("house", "work")],
    "workplace": [("work", "place")],
    "market": [("buy", "place"), ("trade", "place")],
    "marketplace": [("market", "place"), ("trade", "place")],
    "bakery": [("bread", "house"), ("bread", "place")],
    "library": [("book", "house"), ("book", "place")],
    "temple": [("god", "house"), ("sacred", "house")],
    "palace": [("king", "house"), ("great", "house")],
    "kingdom": [("king", "land"), ("king", "world")],
    "village": [("small", "town"), ("many", "house")],
    "harbour": [("ship", "place"), ("sea", "door")],
    "harbor": [("ship", "place"), ("sea", "door")],
    "bridge": [("water", "road"), ("river", "path")],
    "spring": [("water", "eye"), ("water", "source")],
    "island": [("sea", "land"), ("water", "earth")],
    "desert": [("dry", "land"), ("sand", "land")],
    "valley": [("low", "land"), ("river", "land")],
    "meadow": [("grass", "land"), ("green", "field")],
    "orchard": [("fruit", "field"), ("apple", "tree")],
    "garden": [("flower", "land"), ("plant", "field")],
    "kitchen": [("cook", "room"), ("food", "house")],
    "bedroom": [("sleep", "room"), ("bed", "house")],
    "classroom": [("learn", "room"), ("book", "room")],
    "workshop": [("work", "house"), ("make", "house")],
    "prison": [("dark", "house"), ("stone", "house")],
    "hospital": [("sick", "house"), ("heal", "house")],
    "blackbird": [("black", "bird")],
    "bluebird": [("blue", "bird")],
    "songbird": [("song", "bird"), ("sing", "bird")],
    "seahorse": [("sea", "horse")],
    "starfish": [("star", "fish")],
    "shellfish": [("shell", "fish")],
    "sandstorm": [("sand", "storm"), ("sand", "wind")],
    "hailstone": [("ice", "stone"), ("rain", "stone")],
    "raincoat": [("rain", "coat"), ("rain", "cloth")],
    "footprint": [("foot", "mark"), ("foot", "sign")],
    "fingerprint": [("finger", "mark"), ("hand", "mark")],
    "earring": [("ear", "ring"), ("ear", "gold")],
    "necklace": [("neck", "ring"), ("neck", "gold")],
    "bracelet": [("arm", "ring"), ("hand", "ring")],
    "eyebrow": [("eye", "hair"), ("eye", "edge")],
    "eyelid": [("eye", "skin"), ("eye", "door")],
    "teardrop": [("eye", "water"), ("cry", "water")],
    "notebook": [("write", "book"), ("word", "book")],
    "letter": [("write", "word"), ("hand", "word")],
    "dictionary": [("word", "book"), ("language", "book")],
    "storybook": [("story", "book"), ("tale", "book")],
    "birthday": [("birth", "day"), ("life", "day")],
    "weekday": [("work", "day")],
    "weekend": [("week", "end")],
    "yearbook": [("year", "book")],
    "sunflower": [("sun", "flower")],
    "moonrise": [("moon", "rise")],
    "watershed": [("water", "hill"), ("river", "divide")],
    "bloodshed": [("blood", "fall"), ("war", "blood")],
    "shipwreck": [("ship", "break"), ("broken", "ship")],
    "gateway": [("gate", "way"), ("door", "way")],
    "doorstep": [("door", "step"), ("door", "stone")],
    "keyhole": [("key", "hole")],
    "window": [("wind", "eye"), ("light", "hole")],
    "nostril": [("nose", "hole")],
    "breakfast": [("break", "fast"), ("morning", "food")],
    "afternoon": [("after", "noon"), ("late", "day")],
    "evening": [("sun", "fall"), ("night", "edge")],
    "tomorrow": [("next", "day"), ("new", "day")],
    "yesterday": [("last", "day"), ("past", "day")],
    "forever": [("all", "time"), ("long", "time")],
    "astronaut": [("star", "sailor"), ("sky", "travel"), ("star", "walk")],
    "telescope": [("far", "see"), ("star", "eye")],
    "aircraft": [("sky", "ship"), ("air", "ship")],
    "submarine": [("under", "sea"), ("deep", "ship")],
    "firefighter": [("fire", "fight"), ("fire", "man")],
    "policeman": [("law", "man")],
    "fisherman": [("fish", "man")],
    "sailor": [("sea", "man"), ("ship", "man")],
    "hunter": [("hunt", "man"), ("arrow", "man")],
    "teacher": [("know", "give"), ("learn", "man")],
    "writer": [("write", "man")],
    "singer": [("sing", "man"), ("song", "man")],
    "soldier": [("war", "man"), ("sword", "man")],
    "farmer": [("farm", "man"), ("earth", "man")],
    "merchant": [("trade", "man"), ("buy", "man")],
    "shepherd": [("sheep", "keep"), ("sheep", "man")],
    "swordsmith": [("sword", "make")],
    "watchman": [("watch", "man"), ("night", "watch")],
    "waterwheel": [("water", "wheel")],
    "headache": [("head", "pain")],
    "toothache": [("tooth", "pain")],
    "backache": [("back", "pain")],
    "backbone": [("back", "bone")],
    "jawbone": [("jaw", "bone"), ("mouth", "bone")],
    "treetop": [("tree", "top"), ("tree", "head")],
    "woodpecker": [("wood", "bird"), ("tree", "bird")],
    "nightfall": [("night", "fall")],
    "twilight": [("two", "light"), ("half", "light")],
    "iceberg": [("ice", "mountain")],
    "snowfall": [("snow", "fall")],
    "rainfall": [("rain", "fall")],
    "daydream": [("day", "dream")],
    "nightmare": [("night", "fear"), ("dark", "dream")],
    "hearthstone": [("fire", "stone"), ("home", "stone")],
    "cobblestone": [("road", "stone")],
    "gemstone": [("bright", "stone"), ("red", "stone")],
    "ironwork": [("iron", "work")],
    "clockwork": [("time", "work"), ("clock", "work")],
}

# Sound-symbolic & onomatopoeic phonaesthetic profiles (strictly projected onto language inventory).
ONOMATOPOEIA_PROFILES: dict[str, dict[str, Any]] = {
    # Sibilant / fricative / airy concepts
    "whisper": {"c": {"fricative": True, "strid": True, "glottal": True}, "v": {"hi": True, "front": True}, "syl": 2, "redup": False},
    "hiss": {"c": {"strid": True, "fricative": True, "voi": False}, "v": {"hi": True, "front": True}, "syl": 1, "coda_pref": True},
    "sigh": {"c": {"glottal": True, "fricative": True}, "v": {"lo": True, "back": True}, "syl": 1},
    "wind": {"c": {"fricative": True, "lab": True, "son": True}, "v": {"hi": True, "front": True}, "syl": 1},
    "blow": {"c": {"lab": True, "fricative": True}, "v": {"round": True, "back": True}, "syl": 1},
    "breathe": {"c": {"glottal": True, "fricative": True, "voi": True}, "v": {"lo": True}, "syl": 2},
    "sneeze": {"c": {"strid": True, "affricate": True, "fricative": True}, "v": {"hi": True, "front": True}, "syl": 1},
    "whistle": {"c": {"strid": True, "fricative": True, "lat": True}, "v": {"hi": True, "round": True}, "syl": 2},
    "rustle": {"c": {"strid": True, "fricative": True, "lat": True, "rhotic": True}, "v": {"mid": True}, "syl": 2},
    # Low / resonant / thunderous concepts
    "thunder": {"c": {"stop": True, "voi": True, "velar": True, "rhotic": True, "trill": True}, "v": {"back": True, "round": True, "lo": True}, "syl": 2},
    "roar": {"c": {"rhotic": True, "trill": True, "uvular": True, "velar": True}, "v": {"back": True, "round": True, "lo": True}, "syl": 1},
    "growl": {"c": {"velar": True, "rhotic": True, "voi": True, "lat": True}, "v": {"back": True, "round": True}, "syl": 1},
    "boom": {"c": {"lab": True, "stop": True, "voi": True, "nas": True}, "v": {"back": True, "round": True, "hi": True}, "syl": 1, "coda_pref": True},
    "drum": {"c": {"stop": True, "voi": True, "nas": True, "rhotic": True}, "v": {"back": True, "round": True}, "syl": 1, "coda_pref": True},
    "rumble": {"c": {"rhotic": True, "trill": True, "lab": True, "stop": True, "voi": True}, "v": {"back": True, "round": True}, "syl": 2},
    "howl": {"c": {"glottal": True, "lat": True, "lab": True}, "v": {"back": True, "round": True}, "syl": 1},
    "bark": {"c": {"stop": True, "voi": True, "lab": True, "velar": True, "rhotic": True}, "v": {"lo": True, "back": True}, "syl": 1, "coda_pref": True},
    # Crisp percussive / abrupt concepts
    "crack": {"c": {"stop": True, "voi": False, "velar": True, "ejective": True, "click": True}, "v": {"lo": True, "front": True}, "syl": 1, "coda_pref": True},
    "snap": {"c": {"stop": True, "voi": False, "ejective": True, "nas": True}, "v": {"lo": True}, "syl": 1, "coda_pref": True},
    "clap": {"c": {"stop": True, "voi": False, "lat": True, "lab": True}, "v": {"lo": True}, "syl": 1, "coda_pref": True},
    "knock": {"c": {"stop": True, "voi": False, "velar": True, "click": True}, "v": {"round": True, "back": True}, "syl": 1, "coda_pref": True},
    "tap": {"c": {"stop": True, "voi": False, "click": True, "tap": True}, "v": {"lo": True}, "syl": 1, "coda_pref": True},
    "click": {"c": {"click": True, "ejective": True, "stop": True, "voi": False, "lat": True}, "v": {"hi": True, "front": True}, "syl": 1, "coda_pref": True},
    "cough": {"c": {"velar": True, "uvular": True, "fricative": True, "stop": True, "voi": False}, "v": {"round": True, "back": True}, "syl": 1},
    # Liquid / splashy concepts
    "splash": {"c": {"lab": True, "lat": True, "strid": True, "fricative": True}, "v": {"lo": True}, "syl": 1},
    "drip": {"c": {"stop": True, "rhotic": True, "lab": True}, "v": {"hi": True, "front": True}, "syl": 1, "coda_pref": True},
    "drop": {"c": {"stop": True, "rhotic": True, "lab": True}, "v": {"round": True, "back": True}, "syl": 1, "coda_pref": True},
    "bubble": {"c": {"lab": True, "stop": True, "voi": True, "lat": True}, "v": {"round": True, "back": True}, "syl": 2, "redup": True},
    "pour": {"c": {"lab": True, "rhotic": True}, "v": {"round": True, "back": True}, "syl": 1},
    # High / buzzing / ringing / animal calls
    "chirp": {"c": {"affricate": True, "palatal": True, "rhotic": True, "stop": True, "voi": False}, "v": {"hi": True, "front": True}, "syl": 1},
    "squeak": {"c": {"strid": True, "velar": True, "voi": False}, "v": {"hi": True, "front": True}, "syl": 1},
    "buzz": {"c": {"strid": True, "fricative": True, "voi": True, "lab": True}, "v": {"mid": True, "back": True}, "syl": 1, "coda_pref": True},
    "hum": {"c": {"glottal": True, "nas": True, "lab": True}, "v": {"mid": True, "back": True, "round": True}, "syl": 1, "coda_pref": True},
    "murmur": {"c": {"nas": True, "lab": True, "rhotic": True}, "v": {"mid": True, "back": True}, "syl": 2, "redup": True},
    "ring": {"c": {"rhotic": True, "nas": True, "velar": True}, "v": {"hi": True, "front": True}, "syl": 1, "coda_pref": True},
    "bell": {"c": {"lab": True, "stop": True, "voi": True, "lat": True}, "v": {"mid": True, "front": True}, "syl": 1},
    "laugh": {"c": {"lat": True, "glottal": True, "fricative": True}, "v": {"lo": True}, "syl": 2, "redup": True},
    "crow": {"c": {"velar": True, "rhotic": True}, "v": {"round": True, "back": True}, "syl": 1},
    "owl": {"c": {"glottal": True, "lat": True}, "v": {"hi": True, "back": True, "round": True}, "syl": 1},
    "bee": {"c": {"lab": True, "stop": True, "voi": True, "strid": True}, "v": {"hi": True, "front": True}, "syl": 1},
    "snake": {"c": {"strid": True, "fricative": True, "voi": False, "nas": True}, "v": {"hi": True, "front": True}, "syl": 1},
    # Subtle bouba / kiki size-shape symbolism
    "round": {"c": {"lab": True, "nas": True, "son": True}, "v": {"round": True, "back": True}, "syl": 1},
    "soft": {"c": {"lab": True, "fricative": True, "nas": True, "lat": True}, "v": {"round": True, "lo": True}, "syl": 1},
    "smooth": {"c": {"lab": True, "nas": True, "fricative": True, "son": True}, "v": {"round": True, "hi": True}, "syl": 1},
    "sharp": {"c": {"stop": True, "voi": False, "strid": True, "affricate": True}, "v": {"hi": True, "front": True}, "syl": 1},
    "small": {"c": {"nas": True, "lat": True}, "v": {"hi": True, "front": True}, "syl": 1},
    "tiny": {"c": {"stop": True, "voi": False, "nas": True}, "v": {"hi": True, "front": True}, "syl": 1},
    "big": {"c": {"stop": True, "voi": True, "velar": True, "lab": True}, "v": {"lo": True, "back": True}, "syl": 2},
    "huge": {"c": {"stop": True, "voi": True, "velar": True, "glottal": True}, "v": {"lo": True, "back": True, "round": True}, "syl": 2},
}

# Cross-linguistic kinship nursery patterns & deictic vowel-height contrasts (strictly inventory-bounded).
KINSHIP_AND_DEICTIC_PROFILES: dict[str, dict[str, Any]] = {
    "mother": {"c": {"nas": True, "lab": True}, "c_fallback": {"nas": True}, "v": {"lo": True}, "redup": True, "syl": 2},
    "mama": {"c": {"nas": True, "lab": True}, "c_fallback": {"nas": True}, "v": {"lo": True}, "redup": True, "syl": 2},
    "mom": {"c": {"nas": True, "lab": True}, "c_fallback": {"nas": True}, "v": {"lo": True}, "redup": True, "syl": 2},
    "father": {"c": {"stop": True, "voi": False, "lab": True}, "c_fallback": {"stop": True}, "v": {"lo": True}, "redup": True, "syl": 2},
    "papa": {"c": {"stop": True, "voi": False, "lab": True}, "c_fallback": {"stop": True}, "v": {"lo": True}, "redup": True, "syl": 2},
    "dad": {"c": {"stop": True, "voi": True, "ant": True}, "c_fallback": {"stop": True}, "v": {"lo": True}, "redup": True, "syl": 2},
    "baby": {"c": {"stop": True, "lab": True}, "c_fallback": {"nas": True}, "v": {"lo": True}, "redup": True, "syl": 2},
    "grandmother": {"c": {"nas": True}, "v": {"lo": True}, "redup": True, "syl": 2},
    "grandfather": {"c": {"stop": True}, "v": {"lo": True, "back": True}, "redup": True, "syl": 2},
    "milk": {"c": {"nas": True, "lab": True}, "v": {"hi": True, "front": True}, "syl": 1},
    "breast": {"c": {"nas": True, "lab": True}, "v": {"lo": True}, "redup": True, "syl": 2},
    # Proximal vs distal vowel-height symbolism (front/high = near, low/back = far)
    "this": {"c": {"ant": True, "cor": True}, "v": {"hi": True, "front": True}, "syl": 1},
    "here": {"c": {"ant": True, "glottal": True, "cor": True}, "v": {"hi": True, "front": True}, "syl": 1},
    "that": {"c": {"ant": True, "cor": True}, "v": {"lo": True, "back": True}, "syl": 1},
    "there": {"c": {"ant": True, "cor": True}, "v": {"lo": True, "back": True}, "syl": 1},
}

_FUNCTION_POS = frozenset({"PRON", "DET", "ADP", "PART", "CCONJ", "SCONJ", "AUX"})
_COMPOUND_PROPENSITY: dict[str, float] = {
    "isolating": 0.75,
    "agglutinative": 0.65,
    "fusional": 0.40,
    "polysynthetic": 0.70,
    "templatic": 0.25,
}


def compute_base_zipf_weight(
    phone: str,
    engine: FeatureEngine | None = None,
) -> float:
    """Compute the naturalistic cross-linguistic Zipf baseline weight for a single phone."""
    eng = engine or get_feature_engine()
    base, flags, _ = eng.split_phone(phone)
    feats = eng.get_features(phone)
    seg = parse_segment(phone)
    rank = eng.get_rank(phone)

    if feats.get("diphthong") or seg.is_diphthong:
        w = 0.90
        if flags.get("overlong"):
            w *= 0.25
        elif flags.get("long"):
            w *= 0.45
        elif flags.get("half_long") or flags.get("extra_short"):
            w *= 0.55
        if flags.get("nasalised"):
            w *= 0.40
        if flags.get("breathy") or flags.get("creaky"):
            w *= 0.45
        return max(0.01, w)

    if feats.get("syl"):
        if base in {"a", "i", "u"}:
            w = 4.2
        elif base in {"e", "o"}:
            w = 3.0
        elif base in {"ə", "ɛ", "ɔ", "ɪ", "ʊ"}:
            w = 1.8
        elif feats.get("front") and feats.get("round"):
            w = 0.85
        else:
            w = 1.3
        if rank >= 8:
            w *= 0.45
        elif rank == 2 and base not in {"ə", "ɛ", "ɔ", "ɪ", "ʊ"}:
            w *= 0.80
        if flags.get("overlong"):
            w *= 0.25
        elif flags.get("long"):
            w *= 0.45
        elif flags.get("half_long") or flags.get("extra_short"):
            w *= 0.55
        if flags.get("nasalised"):
            w *= 0.40
        if flags.get("breathy") or flags.get("creaky"):
            w *= 0.45
        if flags.get("rhoticised"):
            w *= 0.50
        return max(0.01, w)

    # Consonant baseline
    if base in {"t", "n", "s", "k", "m", "p", "l", "r", "ɾ", "ɹ"}:
        w = 3.8
    elif base in {"d", "b", "ɡ", "g", "j", "w", "h", "f", "v", "z"}:
        w = 2.4
    elif feats.get("nas"):
        w = 2.2
    elif feats.get("stop") and not feats.get("voi"):
        w = 2.3
    elif feats.get("stop") and feats.get("voi"):
        w = 1.7
    elif feats.get("fricative"):
        w = 1.4
    elif feats.get("affricate"):
        w = 0.9
    else:
        w = 1.2

    is_click = bool(feats.get("click"))
    is_implosive = bool(feats.get("implosive"))
    is_uvul_phar_epi = bool(
        feats.get("uvular") or feats.get("pharyngeal") or feats.get("epiglottal")
    )
    is_retroflex = bool(feats.get("retroflex"))

    if is_click:
        w *= 0.25
    if is_implosive:
        w *= 0.35
    if flags.get("ejective") or feats.get("ejective"):
        w *= 0.35
    if is_uvul_phar_epi:
        w *= 0.45
    if is_retroflex:
        w *= 0.55

    if not is_click and not is_implosive:
        if rank >= 8:
            w *= 0.55 if is_uvul_phar_epi else 0.30
        elif rank == 3 and not is_uvul_phar_epi:
            w *= 0.45
        elif rank == 2 and not is_uvul_phar_epi and not is_retroflex:
            w *= 0.75

    if flags.get("sg") or "\u02b0" in phone:
        w *= 0.45
    if flags.get("palatalised"):
        w *= 0.45
    if flags.get("labialised"):
        w *= 0.50
    if flags.get("velarised"):
        w *= 0.50
    if flags.get("pharyngealised"):
        w *= 0.45
    if flags.get("breathy") or flags.get("creaky"):
        w *= 0.45
    if flags.get("long"):
        w *= 0.50
    if seg.pre_gesture:
        w *= 0.50
    if any(
        flags.get(k)
        for k in (
            "dentolabial",
            "fortis",
            "lenis",
            "whistled",
            "ingressive",
            "nasal_escape",
            "velopharyngeal_friction",
        )
    ):
        w *= 0.45
    return max(0.01, w)


def compute_zipf_weights(
    phones: list[str],
    overrides: dict[str, float] | None = None,
    engine: FeatureEngine | None = None,
    *,
    mode: Literal["multiplier", "override"] = "multiplier",
) -> list[tuple[str, float]]:
    """Compute naturalistic cross-linguistic phoneme frequency weights using FeatureEngine."""
    if not phones:
        return []
    eng = engine or get_feature_engine()
    ov = overrides or {}
    out: list[tuple[str, float]] = []
    for p in phones:
        w = compute_base_zipf_weight(p, eng)
        val = ov.get(p)
        if val is not None:
            if mode == "override":
                w = max(0.01, float(val))
            else:
                w = max(0.01, float(val) * w)
        out.append((p, max(0.01, w)))
    return out


def _weighted_choice(rng: random.Random, items: list[tuple[str, float]]) -> str:
    if len(items) == 1:
        return items[0][0]
    total = sum(w for _, w in items)
    if total <= 0:
        return items[0][0]
    roll = rng.random() * total
    acc = 0.0
    for val, w in items:
        acc += w
        if roll <= acc:
            return val
    return items[-1][0]


def partition_vowel_harmony(
    vowels: list[str],
    mode: str,
    engine: FeatureEngine | None = None,
) -> tuple[list[str], list[str], list[str]]:
    """Split vowels into ``(group_a, group_b, neutral)`` for active vowel harmony axes."""
    eng = engine or get_feature_engine()
    if mode == "front_back":
        front: list[str] = []
        back: list[str] = []
        neutral: list[str] = []
        for v in vowels:
            feats = eng.get_features(v)
            base, _, _ = eng.split_phone(v)
            if feats.get("front") and not feats.get("round") and base in {"i", "e"}:
                neutral.append(v)
            elif base in {"a", "ɑ"}:
                back.append(v)
            elif feats.get("front"):
                front.append(v)
            elif feats.get("back") or feats.get("lo"):
                back.append(v)
            else:
                neutral.append(v)
        # Keep i/e in front when no other front vowels exist (e.g. classic 5-vowel a/e/i/o/u)
        if not front and neutral:
            front = [v for v in neutral if eng.get_features(v).get("front")]
            neutral = [v for v in neutral if v not in front]
        return front or list(vowels), back or list(vowels), neutral
    if mode == "rounding":
        rnd: list[str] = []
        unrnd: list[str] = []
        for v in vowels:
            if eng.get_features(v).get("round"):
                rnd.append(v)
            else:
                unrnd.append(v)
        return rnd or list(vowels), unrnd or list(vowels), []
    if mode == "atr":
        plus_atr: list[str] = []
        minus_atr: list[str] = []
        neutral = []
        for v in vowels:
            feats = eng.get_features(v)
            base, _, _ = eng.split_phone(v)
            if feats.get("atr"):
                plus_atr.append(v)
            elif feats.get("rtr") or base in {"ɪ", "ʊ", "ɛ", "ɔ", "ʏ", "œ", "ʌ", "æ", "ɑ"}:
                minus_atr.append(v)
            elif base in {"a", "ə", "ɐ"}:
                neutral.append(v)
            elif base in {"i", "u", "e", "o", "y", "ø", "ɤ", "ɯ"}:
                plus_atr.append(v)
            else:
                neutral.append(v)
        if not minus_atr and neutral:
            minus_atr = list(neutral)
            neutral = []
        return plus_atr or list(vowels), minus_atr or list(vowels), neutral
    if mode == "height":
        high: list[str] = []
        mid_low: list[str] = []
        neutral = []
        for v in vowels:
            feats = eng.get_features(v)
            base, _, _ = eng.split_phone(v)
            if feats.get("hi") or feats.get("near_high"):
                high.append(v)
            elif base == "a":
                neutral.append(v)
            elif feats.get("mid") or feats.get("lo") or feats.get("near_low"):
                mid_low.append(v)
            else:
                neutral.append(v)
        if not mid_low and neutral:
            mid_low = list(neutral)
            neutral = []
        return high or list(vowels), mid_low or list(vowels), neutral
    if mode == "nasal":
        nas: list[str] = []
        oral: list[str] = []
        for v in vowels:
            if eng.get_features(v).get("nasalised"):
                nas.append(v)
            else:
                oral.append(v)
        return nas or list(vowels), oral or list(vowels), []
    if mode == "pharyngeal":
        phar: list[str] = []
        plain: list[str] = []
        neutral = []
        for v in vowels:
            feats = eng.get_features(v)
            base, _, _ = eng.split_phone(v)
            if base == "ə":
                neutral.append(v)
            elif (
                feats.get("pharyngealised")
                or feats.get("rtr")
                or feats.get("pharyngeal")
                or base in {"ɑ", "ɒ", "ɔ", "ʌ"}
            ):
                phar.append(v)
            else:
                plain.append(v)
        return phar or list(vowels), plain or list(vowels), neutral
    return list(vowels), list(vowels), []


def partition_consonant_harmony(
    consonants: list[str],
    mode: str,
    engine: FeatureEngine | None = None,
) -> tuple[list[str], list[str], list[str]]:
    """Split consonants into ``(group_a, group_b, neutral)`` for active consonant harmony axes."""
    eng = engine or get_feature_engine()
    if mode == "sibilant":
        ant_sib: list[str] = []
        post_sib: list[str] = []
        neutral: list[str] = []
        for c in consonants:
            f = eng.get_features(c)
            if f.get("strid") and (f.get("fricative") or f.get("affricate")):
                if f.get("ant") or f.get("alveolar") or f.get("dental"):
                    ant_sib.append(c)
                else:
                    post_sib.append(c)
            else:
                neutral.append(c)
        return ant_sib, post_sib, neutral
    if mode == "laryngeal":
        marked: list[str] = []
        plain: list[str] = []
        neutral = []
        for c in consonants:
            f = eng.get_features(c)
            if f.get("stop") or f.get("affricate"):
                if f.get("ejective") or f.get("sg") or f.get("breathy") or f.get("creaky"):
                    marked.append(c)
                else:
                    plain.append(c)
            else:
                neutral.append(c)
        return marked, plain, neutral
    if mode == "nasal":
        nas: list[str] = []
        oral: list[str] = []
        neutral = []
        for c in consonants:
            f = eng.get_features(c)
            if f.get("nas"):
                nas.append(c)
            elif f.get("voi") and (f.get("stop") or f.get("liquid")):
                oral.append(c)
            else:
                neutral.append(c)
        return nas, oral, neutral
    if mode == "liquid":
        lats: list[str] = []
        rhos: list[str] = []
        neutral = []
        for c in consonants:
            f = eng.get_features(c)
            if f.get("lat") and not f.get("fricative"):
                lats.append(c)
            elif f.get("rhotic") or f.get("trill") or f.get("tap"):
                rhos.append(c)
            else:
                neutral.append(c)
        return lats, rhos, neutral
    if mode == "dorsal":
        vel: list[str] = []
        uv: list[str] = []
        neutral = []
        for c in consonants:
            f = eng.get_features(c)
            if f.get("uvular"):
                uv.append(c)
            elif f.get("velar"):
                vel.append(c)
            else:
                neutral.append(c)
        return vel, uv, neutral
    return list(consonants), list(consonants), []


def has_valid_vowel_harmony_contrast(
    vowels: list[str],
    mode: str,
    engine: FeatureEngine | None = None,
) -> bool:
    """Return True iff *vowels* yields two non-empty raw harmony groups before fallback."""
    if not vowels or mode not in {"front_back", "rounding", "atr", "height", "nasal", "pharyngeal"}:
        return False
    eng = engine or get_feature_engine()
    if mode == "front_back":
        front: list[str] = []
        back: list[str] = []
        neutral: list[str] = []
        for v in vowels:
            feats = eng.get_features(v)
            base, _, _ = eng.split_phone(v)
            if feats.get("front") and not feats.get("round") and base in {"i", "e"}:
                neutral.append(v)
            elif base in {"a", "ɑ"}:
                back.append(v)
            elif feats.get("front"):
                front.append(v)
            elif feats.get("back") or feats.get("lo"):
                back.append(v)
            else:
                neutral.append(v)
        if not front and neutral:
            front = [v for v in neutral if eng.get_features(v).get("front")]
        return bool(front and back)
    if mode == "rounding":
        rnd = [v for v in vowels if eng.get_features(v).get("round")]
        unrnd = [v for v in vowels if not eng.get_features(v).get("round")]
        return bool(rnd and unrnd)
    if mode == "atr":
        plus_atr: list[str] = []
        minus_atr: list[str] = []
        neutral = []
        for v in vowels:
            feats = eng.get_features(v)
            base, _, _ = eng.split_phone(v)
            if feats.get("atr"):
                plus_atr.append(v)
            elif feats.get("rtr") or base in {"ɪ", "ʊ", "ɛ", "ɔ", "ʏ", "œ", "ʌ", "æ", "ɑ"}:
                minus_atr.append(v)
            elif base in {"a", "ə", "ɐ"}:
                neutral.append(v)
            elif base in {"i", "u", "e", "o", "y", "ø", "ɤ", "ɯ"}:
                plus_atr.append(v)
            else:
                neutral.append(v)
        if not minus_atr and neutral:
            minus_atr = list(neutral)
        return bool(plus_atr and minus_atr)
    if mode == "height":
        high: list[str] = []
        mid_low: list[str] = []
        neutral = []
        for v in vowels:
            feats = eng.get_features(v)
            base, _, _ = eng.split_phone(v)
            if feats.get("hi") or feats.get("near_high"):
                high.append(v)
            elif base == "a":
                neutral.append(v)
            elif feats.get("mid") or feats.get("lo") or feats.get("near_low"):
                mid_low.append(v)
            else:
                neutral.append(v)
        if not mid_low and neutral:
            mid_low = list(neutral)
        return bool(high and mid_low)
    if mode == "nasal":
        nas = [v for v in vowels if eng.get_features(v).get("nasalised")]
        oral = [v for v in vowels if not eng.get_features(v).get("nasalised")]
        return bool(nas and oral)
    if mode == "pharyngeal":
        phar: list[str] = []
        plain: list[str] = []
        for v in vowels:
            feats = eng.get_features(v)
            base, _, _ = eng.split_phone(v)
            if base == "ə":
                continue
            elif (
                feats.get("pharyngealised")
                or feats.get("rtr")
                or feats.get("pharyngeal")
                or base in {"ɑ", "ɒ", "ɔ", "ʌ"}
            ):
                phar.append(v)
            else:
                plain.append(v)
        return bool(phar and plain)
    return False


def has_valid_consonant_harmony_contrast(
    consonants: list[str],
    mode: str,
    engine: FeatureEngine | None = None,
) -> bool:
    """Return True iff *consonants* yields two non-empty harmony groups for *mode*."""
    if not consonants or mode not in {"sibilant", "laryngeal", "nasal", "liquid", "dorsal"}:
        return False
    ga, gb, _ = partition_consonant_harmony(consonants, mode, engine)
    return bool(ga and gb)


def apply_register_complex(
    phone: str,
    reg: RegisterComplex,
    engine: FeatureEngine | None = None,
) -> str:
    """Apply a voice-quality + pitch + vowel-shift register complex bundle to *phone*."""
    eng = engine or get_feature_engine()
    muts: dict[str, bool] = {}
    if reg.phonation == "breathy":
        muts["breathy"] = True
    elif reg.phonation == "creaky":
        muts["creaky"] = True
    elif reg.phonation == "slack":
        muts["breathy"] = True
    elif reg.phonation == "stiff":
        muts["creaky"] = True
    if reg.pitch and reg.pitch in TONE_TO_FEATURE:
        muts[TONE_TO_FEATURE[reg.pitch]] = True
    if reg.vowel_shift in {"raised", "lowered", "atr", "rtr"}:
        muts[reg.vowel_shift] = True
    return eng.apply_features(phone, muts) if muts else phone


def _filter_phones_by_features(
    pool: list[str],
    feat_prefs: dict[str, bool],
    engine: FeatureEngine,
) -> list[str]:
    if not feat_prefs:
        return []
    exact = [p for p in pool if all(engine.get_features(p).get(k, False) == v for k, v in feat_prefs.items())]
    if exact:
        return exact
    # Fall back to any phone matching at least one positive preferred feature
    pos_keys = [k for k, v in feat_prefs.items() if v]
    if not pos_keys:
        return []
    return [p for p in pool if any(engine.get_features(p).get(k, False) for k in pos_keys)]


_HARMONIC_STOP_ORDER: dict[str, int] = {
    "p": 0, "b": 0, "p͡f": 0, "b͡v": 0,
    "t": 1, "d": 1, "t͡s": 1, "d͡z": 1, "t͡ʃ": 1, "d͡ʒ": 1,
    "c": 2, "ɟ": 2, "t͡ɕ": 2, "d͡ʑ": 2,
    "k": 3, "ɡ": 3, "g": 3, "q": 4, "ɢ": 4,
}


def _is_harmonic_stop_cluster(cluster: list[str], engine: FeatureEngine) -> bool:
    """Georgian-style harmonic front-to-back stop/affricate cluster (e.g. p t, t k, b d, d ɡ, t͡s k)."""
    if len(cluster) < 2:
        return False
    ranks: list[int] = []
    for p in cluster:
        base, _, _ = engine.split_phone(p)
        r = _HARMONIC_STOP_ORDER.get(base)
        if r is None:
            return False
        ranks.append(r)
    return all(ranks[i] < ranks[i + 1] for i in range(len(ranks) - 1))


def _is_valid_onset_cluster(
    cluster: list[str],
    phonology: PhonologyConfig,
    engine: FeatureEngine,
) -> bool:
    if len(cluster) <= 1:
        return True
    pt = phonology.phonotactics
    max_on = 2 if pt.max_onset is None else int(pt.max_onset)
    if pt.allowed_onset_clusters:
        return cluster in pt.allowed_onset_clusters
    if pt.forbidden_onset_clusters and cluster in pt.forbidden_onset_clusters:
        return False
    ranks = [_sonority_rank(p, engine) for p in cluster]
    if all(ranks[i] < ranks[i + 1] for i in range(len(ranks) - 1)):
        return True
    # Permit SSP-violating sibilant fricative + voiceless stop (+ rising tail) onset clusters (e.g. sp, st, sk, spr, ʃpl)
    if len(cluster) >= 2 and engine.matches(cluster[0], {"strid": True, "fricative": True}):
        rest_ok = len(cluster) == 2 or all(
            ranks[i] < ranks[i + 1] for i in range(1, len(ranks) - 1)
        )
        if rest_ok and engine.matches(cluster[1], {"stop": True, "voi": False}):
            return True
    # Permit Georgian-style harmonic stop/affricate clusters when allowed or max_onset >= 3
    if (pt.allow_harmonic_clusters or max_on >= 3) and _is_harmonic_stop_cluster(cluster, engine):
        return True
    return False


def _is_valid_coda_cluster(
    cluster: list[str],
    phonology: PhonologyConfig,
    engine: FeatureEngine,
) -> bool:
    if len(cluster) <= 1:
        return True
    pt = phonology.phonotactics
    if pt.allowed_coda_clusters:
        return cluster in pt.allowed_coda_clusters
    if pt.forbidden_coda_clusters and cluster in pt.forbidden_coda_clusters:
        return False
    ranks = [_sonority_rank(p, engine) for p in cluster]
    if all(ranks[i] > ranks[i + 1] for i in range(len(ranks) - 1)):
        return True
    # Permit coronal/sibilant coda appendices (e.g. ks, nts, st)
    if len(cluster) >= 2 and (
        engine.matches(cluster[-1], {"strid": True, "fricative": True})
        or engine.matches(cluster[-1], {"stop": True, "cor": True})
    ):
        head = ranks[:-1]
        if len(head) == 1 or all(head[i] > head[i + 1] for i in range(len(head) - 1)):
            return True
    return False


def generate_syllable(
    phonology: PhonologyConfig,
    rng: random.Random,
    *,
    is_initial: bool = True,
    is_final: bool = True,
    prev_had_coda: bool = False,
    allowed_vowels: list[str] | None = None,
    allowed_consonants: list[str] | None = None,
    preferred_onsets: list[str] | None = None,
    preferred_vowels: list[str] | None = None,
    preferred_codas: list[str] | None = None,
    force_coda: bool = False,
    engine: FeatureEngine | None = None,
) -> list[str]:
    """Generate a single phonotactically valid ``(C*)V(C*)`` syllable."""
    eng = engine or get_feature_engine()
    pt = phonology.phonotactics
    max_on = 2 if pt.max_onset is None else int(pt.max_onset)
    max_co = 2 if pt.max_coda is None else int(pt.max_coda)
    wg = phonology.word_gen or WordGenConfig()
    overrides = wg.phoneme_weights
    w_mode = wg.phoneme_weight_mode

    vowels = allowed_vowels or list(phonology.vowels) or ["a", "e", "i", "o", "u"]
    cons = allowed_consonants if allowed_consonants is not None else list(phonology.consonants)
    dis_on = set(pt.disallowed_onsets)
    dis_co = set(pt.disallowed_codas)
    onset_pool = [c for c in cons if c not in dis_on]
    coda_pool = [c for c in cons if c not in dis_co]

    # Onset selection
    max_on = max(0, 2 if pt.max_onset is None else int(pt.max_onset))
    need_onset = bool(onset_pool) and max_on > 0 and (
        wg.require_onset
        or (not is_initial and not prev_had_coda and not wg.allow_hiatus)
    )
    onset_prob = 0.90 if is_initial else 0.85
    onset: list[str] = []
    if onset_pool and max_on > 0 and (need_onset or rng.random() < onset_prob):
        on_len = 1
        if max_on >= 2 and rng.random() < (0.28 if is_initial else 0.14):
            # Geometric decay lifting the legacy <=3 cluster cap up to max_onset (C2-4)
            cap_on = min(6, max_on)
            on_len = 2
            while on_len < cap_on and rng.random() < 0.25:
                on_len += 1
        if on_len > 1 and pt.allowed_onset_clusters:
            valid_c = [
                cl for cl in pt.allowed_onset_clusters
                if len(cl) == on_len and all(c in onset_pool for c in cl)
            ]
            if valid_c:
                onset = list(rng.choice(valid_c))
        if not onset:
            pool_to_use = [c for c in (preferred_onsets or []) if c in onset_pool]
            if not pool_to_use or rng.random() < 0.25:
                pool_to_use = onset_pool
            w_pool = compute_zipf_weights(pool_to_use, overrides, eng, mode=w_mode)
            if on_len == 1:
                onset = [_weighted_choice(rng, w_pool)]
            else:
                all_w = compute_zipf_weights(onset_pool, overrides, eng, mode=w_mode)
                for _ in range(12):
                    cand = [_weighted_choice(rng, w_pool)] + [
                        _weighted_choice(rng, all_w) for _ in range(on_len - 1)
                    ]
                    if len(set(cand)) == len(cand) and _is_valid_onset_cluster(cand, phonology, eng):
                        onset = cand
                        break
                if not onset:
                    onset = [_weighted_choice(rng, w_pool)]

    # Nucleus selection (including declared monophonemic diphthongs at 0.45x default weight)
    v_pool = [v for v in (preferred_vowels or []) if v in vowels]
    if not v_pool or rng.random() < 0.20:
        v_pool = list(vowels)
    w_v_pool = compute_zipf_weights(v_pool, overrides, eng, mode=w_mode)
    if phonology.diphthongs:
        v_pool_set = set(v_pool)
        for dp in phonology.diphthongs:
            ds = parse_segment(dp)
            head_v = ds.parts[0] if ds.parts else ""
            if not v_pool_set or head_v in v_pool_set or any(v.startswith(head_v) for v in v_pool):
                base_d = compute_base_zipf_weight(dp, eng)
                val_d = overrides.get(dp)
                if val_d is not None:
                    d_w = float(val_d) if w_mode == "override" else base_d * float(val_d)
                else:
                    d_w = base_d
                w_v_pool.append((dp, max(0.01, d_w)))
    if pt.allow_obstruent_nuclei and cons and rng.random() < 0.25:
        obstr_pool = [c for c in cons if eng.matches(c, {"cont": True}) or eng.matches(c, {"stop": True})] or list(cons)
        nuc = rng.choice(obstr_pool)
    else:
        nuc = _weighted_choice(rng, w_v_pool)

    # Coda selection (computed before moraic TBU tone assignment so syllable weight is known)
    max_co = max(0, 2 if pt.max_coda is None else int(pt.max_coda))
    coda: list[str] = []
    co_prob = 0.48 if is_final else 0.34
    if coda_pool and max_co > 0 and (force_coda or rng.random() < co_prob):
        co_len = 1
        if max_co >= 2 and rng.random() < (0.20 if is_final else 0.08):
            # Geometric decay lifting the legacy <=3 cluster cap up to max_coda (C2-4)
            cap_co = min(6, max_co)
            co_len = 2
            while co_len < cap_co and rng.random() < 0.22:
                co_len += 1
        if co_len > 1 and pt.allowed_coda_clusters:
            valid_c = [
                cl for cl in pt.allowed_coda_clusters
                if len(cl) == co_len and all(c in coda_pool for c in cl)
            ]
            if valid_c:
                coda = list(rng.choice(valid_c))
        if not coda:
            c_use = [c for c in (preferred_codas or []) if c in coda_pool]
            if not c_use or rng.random() < 0.25:
                c_use = coda_pool
            w_pool = compute_zipf_weights(c_use, overrides, eng, mode=w_mode)
            if co_len == 1:
                coda = [_weighted_choice(rng, w_pool)]
            else:
                all_w = compute_zipf_weights(coda_pool, overrides, eng, mode=w_mode)
                for _ in range(12):
                    cand = [_weighted_choice(rng, w_pool)] + [
                        _weighted_choice(rng, all_w) for _ in range(co_len - 1)
                    ]
                    if len(set(cand)) == len(cand) and _is_valid_coda_cluster(cand, phonology, eng):
                        coda = cand
                        break
                if not coda:
                    coda = [_weighted_choice(rng, w_pool)]

    # Apply register complex if configured (E2-1), otherwise syllable/moraic TBU tone
    if phonology.prosody.register_complexes:
        chosen_reg = rng.choice(phonology.prosody.register_complexes)
        nuc = apply_register_complex(nuc, chosen_reg, eng)
    elif phonology.prosody.system == "tone" and phonology.prosody.tones:
        tones_pool = list(phonology.prosody.tones)
        if phonology.prosody.tbu == "mora":
            nuc_seg = parse_segment(nuc)
            is_heavy = (
                nuc_seg.length in {"long", "overlong"}
                or nuc_seg.is_diphthong
                or (bool(coda) and phonology.coda_weight == "heavy")
            )
            if not is_heavy:
                level_only = [t for t in tones_pool if len(t) == 1 or t in {"HM", "LM"}]
                if level_only:
                    tones_pool = level_only
        tone_code = rng.choice(tones_pool)
        feat_key = TONE_TO_FEATURE.get(tone_code)
        if feat_key:
            nuc = eng.apply_features(nuc, {feat_key: True})

    return onset + [nuc] + coda


def synthesise_word_phones(
    phonology: PhonologyConfig,
    rng: random.Random,
    *,
    target_syllables: int = 2,
    concept_id: str = "",
    pos: str = "NOUN",
    engine: FeatureEngine | None = None,
) -> tuple[list[str], str | None]:
    """Generate a multi-syllable phonotactically valid word with optional sound symbolism & prosody."""
    eng = engine or get_feature_engine()
    wg = phonology.word_gen or WordGenConfig()
    lemma = concept_id.split("|", 1)[0].strip().lower() if concept_id else ""

    vowels = list(phonology.vowels) or ["a", "e", "i", "o", "u"]
    cons = list(phonology.consonants)
    onset_pool = [c for c in cons if c not in set(phonology.phonotactics.disallowed_onsets)]
    coda_pool = [c for c in cons if c not in set(phonology.phonotactics.disallowed_codas)]

    profile: dict[str, Any] | None = None
    if wg.kinship_universals and lemma in KINSHIP_AND_DEICTIC_PROFILES:
        profile = KINSHIP_AND_DEICTIC_PROFILES[lemma]
    elif wg.sound_symbolism and lemma in ONOMATOPOEIA_PROFILES:
        profile = ONOMATOPOEIA_PROFILES[lemma]

    n_syl = max(1, int(target_syllables))
    pref_onsets: list[str] | None = None
    pref_vowels: list[str] | None = None
    pref_codas: list[str] | None = None
    redup = False
    force_coda = False

    if profile is not None:
        if "c" in profile:
            pref_onsets = _filter_phones_by_features(onset_pool, profile["c"], eng)
            if not pref_onsets and "c_fallback" in profile:
                pref_onsets = _filter_phones_by_features(onset_pool, profile["c_fallback"], eng)
        if "v" in profile:
            pref_vowels = _filter_phones_by_features(vowels, profile["v"], eng)
        if profile.get("coda_pref") and coda_pool:
            pref_codas = _filter_phones_by_features(coda_pool, profile.get("c", {}), eng) or coda_pool
            force_coda = True
        redup = bool(profile.get("redup", False))
        if "syl" in profile and pos not in _FUNCTION_POS:
            n_syl = max(wg.min_syllables, min(wg.max_syllables, int(profile["syl"])))
    if pos == "IDEO":
        redup = True
        n_syl = 2

    # Select vowel harmony tier if active
    harm_vowels = list(vowels)
    if wg.vowel_harmony != "none":
        ga, gb, neutral = partition_vowel_harmony(vowels, wg.vowel_harmony, eng)
        if wg.harmony_control == "dominant_recessive":
            chosen_group = ga if rng.random() < 0.6 else gb
        else:
            chosen_group = ga if rng.random() < 0.5 else gb
        harm_vowels = list(dict.fromkeys(chosen_group + neutral)) or list(vowels)

    # Select consonant harmony tier if active (E2-2)
    harm_cons = list(cons)
    if wg.consonant_harmony != "none":
        ca, cb, c_neutral = partition_consonant_harmony(cons, wg.consonant_harmony, eng)
        if ca and cb:
            chosen_c_grp = ca if rng.random() < 0.5 else cb
            harm_cons = list(dict.fromkeys(chosen_c_grp + c_neutral)) or list(cons)
            onset_pool = [c for c in onset_pool if c in harm_cons] or onset_pool
            coda_pool = [c for c in coda_pool if c in harm_cons] or coda_pool

    if redup and n_syl >= 2 and onset_pool and (phonology.phonotactics.max_onset is None or phonology.phonotactics.max_onset > 0):
        # Classic CV-CV nursery / onomatopoeic reduplication (e.g. mama, papa, baba)
        on_cands = pref_onsets or onset_pool
        v_cands = [v for v in (pref_vowels or []) if v in harm_vowels] or harm_vowels
        c_pick = _weighted_choice(rng, compute_zipf_weights(on_cands, wg.phoneme_weights, eng, mode=wg.phoneme_weight_mode))
        v_pick = _weighted_choice(rng, compute_zipf_weights(v_cands, wg.phoneme_weights, eng, mode=wg.phoneme_weight_mode))
        if phonology.prosody.register_complexes:
            v_pick = apply_register_complex(v_pick, rng.choice(phonology.prosody.register_complexes), eng)
        elif phonology.prosody.system == "tone" and phonology.prosody.tones:
            t_feat = TONE_TO_FEATURE.get(rng.choice(phonology.prosody.tones))
            if t_feat:
                v_pick = eng.apply_features(v_pick, {t_feat: True})
        phones = [c_pick, v_pick] * (n_syl if n_syl <= 2 else 2)
        if n_syl > 2:
            phones.extend(
                generate_syllable(
                    phonology, rng, is_initial=False, is_final=True,
                    prev_had_coda=False, allowed_vowels=harm_vowels,
                    allowed_consonants=harm_cons, engine=eng,
                )
            )
    else:
        phones = []
        prev_coda = False
        for idx in range(n_syl):
            syl = generate_syllable(
                phonology,
                rng,
                is_initial=(idx == 0),
                is_final=(idx == n_syl - 1),
                prev_had_coda=prev_coda,
                allowed_vowels=harm_vowels,
                allowed_consonants=harm_cons,
                preferred_onsets=pref_onsets if idx == 0 or profile is not None else None,
                preferred_vowels=pref_vowels,
                preferred_codas=pref_codas if idx == n_syl - 1 else None,
                force_coda=force_coda and idx == n_syl - 1,
                engine=eng,
            )
            # Avoid accidental identical consonant gemination at syllable seam
            if phones and syl and phones[-1] == syl[0] and not eng.matches(syl[0], {"syl": True}):
                alts = [c for c in onset_pool if c != phones[-1]]
                if alts:
                    syl[0] = _weighted_choice(rng, compute_zipf_weights(alts, wg.phoneme_weights, eng, mode=wg.phoneme_weight_mode))
            phones.extend(syl)
            prev_coda = bool(syl) and not eng.matches(syl[-1], {"syl": True})

    # Apply word-level prosody (downstep / lexical stress / pitch accent)
    prosody_accent: str | None = None
    if phonology.prosody.system == "pitch_accent":
        classes = phonology.prosody.accent_classes or ["1", "2"]
        if n_syl == 1 and "1" in classes:
            prosody_accent = "1"
        else:
            prosody_accent = phonology.prosody.default_accent if (rng.random() < 0.55 and phonology.prosody.default_accent) else rng.choice(classes)
    elif phonology.prosody.system == "pitch_drop":
        v_idxs = [i for i, p in enumerate(phones) if eng.matches(p, {"syl": True})]
        if v_idxs and rng.random() < 0.72:
            drop_i = rng.choice(v_idxs)
            phones[drop_i] = eng.apply_features(phones[drop_i], {"downstep": True})
    if phonology.stress_rule == "lexical":
        v_idxs = [i for i, p in enumerate(phones) if eng.matches(p, {"syl": True})]
        if v_idxs:
            st_i = rng.choice(v_idxs)
            base, flags, _ = eng.split_phone(phones[st_i])
            flags["stress"] = True
            phones[st_i] = eng.compose_phone(base, flags, "\u02c8")

    return phones, prosody_accent


def _find_lexeme_for_lemma(
    lemma: str,
    lexicon: dict[str, Lexeme],
) -> Lexeme | None:
    low = lemma.strip().lower()
    if not low:
        return None
    for pos in ("NOUN", "VERB", "ADJ", "ADV", "NUM", "ADP"):
        cid = f"{low}|{pos}"
        for lx in lexicon.values():
            if cid in lx.concepts:
                return lx
    return None


def suggest_compound_decomposition(
    concept_id: str,
    pos: str,
    lexicon: dict[str, Lexeme],
    syntax: SyntaxProfile,
    phonology: PhonologyConfig,
    engine: FeatureEngine | None = None,
) -> dict[str, Any] | None:
    """Propose a transparent compound build from existing lexemes (curated or auto-split)."""
    if not lexicon or pos not in {"NOUN", "VERB", "ADJ"}:
        return None
    eng = engine or get_feature_engine()
    lemma = concept_id.split("|", 1)[0].strip().lower()
    if not lemma or "_" in lemma:
        return None

    chosen_pair: tuple[Lexeme, Lexeme] | None = None
    source = "curated"

    # 1. Curated compound table
    if lemma in TRANSPARENT_COMPOUNDS:
        for mod_l, head_l in TRANSPARENT_COMPOUNDS[lemma]:
            if mod_l == lemma or head_l == lemma:
                continue
            mod_lx = _find_lexeme_for_lemma(mod_l, lexicon)
            head_lx = _find_lexeme_for_lemma(head_l, lexicon)
            if mod_lx is not None and head_lx is not None and mod_lx.lexeme_id != head_lx.lexeme_id:
                chosen_pair = (mod_lx, head_lx)
                break

    # 2. Automatic English closed-compound splitting (both halves >= 3 letters)
    if chosen_pair is None and len(lemma) >= 6:
        for split_i in range(3, len(lemma) - 2):
            left_s, right_s = lemma[:split_i], lemma[split_i:]
            lx_a = _find_lexeme_for_lemma(left_s, lexicon)
            lx_b = _find_lexeme_for_lemma(right_s, lexicon)
            if lx_a is not None and lx_b is not None and lx_a.lexeme_id != lx_b.lexeme_id:
                chosen_pair = (lx_a, lx_b)
                source = "auto_split"
                break

    if chosen_pair is None:
        return None

    mod_lx, head_lx = chosen_pair
    ordered = (mod_lx, head_lx) if syntax.compound_headedness == "right" else (head_lx, mod_lx)
    p1 = list(ordered[0].ipa)
    p2 = list(ordered[1].ipa)

    linker_phones: list[str] = []
    if syntax.compound_linker:
        cond = syntax.compound_linker_condition
        ends_c = bool(p1) and not eng.matches(p1[-1], {"syl": True})
        starts_c = bool(p2) and not eng.matches(p2[0], {"syl": True})
        insert_linker = (
            cond == "always"
            or (cond == "between_consonants" and ends_c and starts_c)
            or (cond == "before_consonant" and starts_c)
            or (cond == "auto" and ends_c and starts_c)
        )
        if insert_linker:
            linker_phones = [s for s in syntax.compound_linker.split() if s]
            # Harmonise compound linker vowel to adjacent stem vowel when vowel harmony is active (C1-7)
            wg_h = phonology.word_gen.vowel_harmony if phonology.word_gen else "none"
            if linker_phones and wg_h != "none" and p1:
                ga, gb, _ = partition_vowel_harmony(list(phonology.vowels) or ["a", "e", "i", "o", "u"], wg_h, eng)
                stem_vs = [ph for ph in p1 if eng.matches(ph, {"syl": True})]
                if stem_vs:
                    lv = stem_vs[-1]
                    target_grp = ga if lv in ga else (gb if lv in gb else None)
                    if target_grp:
                        linker_phones = [
                            eng.closest_in_inventory(lp, target_grp) if eng.matches(lp, {"syl": True}) and lp not in target_grp else lp
                            for lp in linker_phones
                        ]

    combined = p1 + linker_phones + p2
    seam_idx = len(p1) + len(linker_phones)
    bnds = [seam_idx] if 0 < seam_idx < len(combined) else []

    accent: str | None = None
    cn = phonology.compound_normalisation
    if cn is not None and cn.is_active():
        from strangelang_translate.models.state import LanguageMetadata, LanguageState

        tmp_state = LanguageState(
            metadata=LanguageMetadata(node_id="_tmp", name="_tmp"),
            phonology=phonology,
            syntax=syntax,
        )
        combined, accent = apply_word_normalisation(
            combined, tmp_state, cn, boundaries=bnds, is_loan=False, engine=eng
        )
    elif phonology.prosody.system == "pitch_accent":
        accent = "2" if "2" in (phonology.prosody.accent_classes or []) else phonology.prosody.default_accent

    part_cids = [
        ordered[0].concepts[0] if ordered[0].concepts else ordered[0].lexeme_id,
        ordered[1].concepts[0] if ordered[1].concepts else ordered[1].lexeme_id,
    ]
    return {
        "concept_id": concept_id,
        "parts": part_cids,
        "part_lexeme_ids": [ordered[0].lexeme_id, ordered[1].lexeme_id],
        "ipa": combined,
        "boundaries": bnds,
        "accent": accent,
        "source": source,
    }


def synthesise_proto_root(
    concept_id: str,
    pos: str,
    phonology: PhonologyConfig,
    *,
    seed: int | None = None,
    root_id: str | None = None,
    frequency: float = 4.2,
    lexicon: dict[str, Lexeme] | None = None,
    syntax: SyntaxProfile | None = None,
    engine: FeatureEngine | None = None,
) -> tuple[list[str], str | None, dict[str, Any] | None]:
    """Deterministically synthesise a native proto-root from ``(seed, root_id, concept_id)``.

    Returns ``(phones, prosody_accent, compound_info_or_none)``.
    """
    eng = engine or get_feature_engine()
    wg = phonology.word_gen or WordGenConfig()
    eff_seed = wg.seed if seed is None else int(seed)
    eff_root = wg.root_id if root_id is None else str(root_id)

    digest = hashlib.sha256(
        f"sl_synth:{eff_seed}:{eff_root}:{concept_id}".encode("utf-8")
    ).hexdigest()[:16]
    rng = random.Random(int(digest, 16))

    # Typology-aware compound synthesis before rolling fresh syllables
    if lexicon and syntax and wg.compound_synthesis == "auto":
        propensity = _COMPOUND_PROPENSITY.get(wg.morph_type, 0.55)
        comp = suggest_compound_decomposition(concept_id, pos, lexicon, syntax, phonology, eng)
        if comp is not None and rng.random() < propensity:
            return list(comp["ipa"]), comp["accent"], comp

    # Frequency-scaled syllable count
    if pos in _FUNCTION_POS:
        target_syl = 1
    elif frequency >= 5.8:
        target_syl = 1 if rng.random() < 0.45 else 2
    elif frequency >= 5.0:
        target_syl = 1 if rng.random() < 0.18 else (2 if rng.random() < 0.85 else 3)
    else:
        r = rng.random()
        target_syl = 1 if r < 0.08 else (2 if r < 0.65 else 3)
    target_syl = max(wg.min_syllables, min(wg.max_syllables, target_syl))

    phones, accent = synthesise_word_phones(
        phonology,
        rng,
        target_syllables=target_syl,
        concept_id=concept_id,
        pos=pos,
        engine=eng,
    )
    return phones, accent, None


def synthesise_affix_phones(
    phonology: PhonologyConfig,
    rng: random.Random,
    *,
    position: Literal["prefix", "suffix", "infix"] = "suffix",
    existing_affixes: set[tuple[str, ...]] | None = None,
    engine: FeatureEngine | None = None,
) -> list[str]:
    """Generate a concise, phonotactically valid, collision-free bound affix."""
    eng = engine or get_feature_engine()
    seen = existing_affixes or set()
    pt = phonology.phonotactics
    max_on = 2 if pt.max_onset is None else int(pt.max_onset)
    max_co = 2 if pt.max_coda is None else int(pt.max_coda)
    vowels = list(phonology.vowels) or ["a", "e", "i", "o", "u"]
    cons = list(phonology.consonants)
    onset_pool = [c for c in cons if c not in set(pt.disallowed_onsets)]
    coda_pool = [c for c in cons if c not in set(pt.disallowed_codas)]
    wg = phonology.word_gen or WordGenConfig()

    w_v = compute_zipf_weights(vowels, wg.phoneme_weights, eng, mode=wg.phoneme_weight_mode)
    w_on = compute_zipf_weights(onset_pool, wg.phoneme_weights, eng, mode=wg.phoneme_weight_mode) if onset_pool else []
    w_co = compute_zipf_weights(coda_pool, wg.phoneme_weights, eng, mode=wg.phoneme_weight_mode) if coda_pool else []

    for attempt in range(48):
        roll = rng.random()
        cand: list[str] = []
        if position == "prefix":
            if w_on and roll < 0.65:
                cand = [_weighted_choice(rng, w_on), _weighted_choice(rng, w_v)]
            elif roll < 0.85:
                cand = [_weighted_choice(rng, w_v)]
            elif w_on and max_on >= 1:
                cand = [_weighted_choice(rng, w_on)]
            else:
                cand = [_weighted_choice(rng, w_v)]
        else:  # suffix / infix
            if w_on and roll < 0.55:
                cand = [_weighted_choice(rng, w_on), _weighted_choice(rng, w_v)]
            elif w_co and max_co >= 1 and roll < 0.80:
                cand = [_weighted_choice(rng, w_v), _weighted_choice(rng, w_co)]
            elif w_co and max_co >= 1 and roll < 0.92:
                cand = [_weighted_choice(rng, w_co)]
            else:
                cand = [_weighted_choice(rng, w_v)]
        # On later attempts expand to CVC/CVV to guarantee uniqueness in small inventories
        if attempt >= 24 and w_on and w_co and max_co >= 1:
            cand = [
                _weighted_choice(rng, w_on),
                _weighted_choice(rng, w_v),
                _weighted_choice(rng, w_co),
            ]
        key = tuple(cand)
        if cand and key not in seen:
            return cand

    # Guaranteed fallback
    base_v = _weighted_choice(rng, w_v)
    return [base_v, _weighted_choice(rng, w_co)] if w_co else [base_v]


def erode_for_affix(
    source_ipa: list[str],
    phonology: PhonologyConfig,
    *,
    position: Literal["prefix", "suffix", "infix"] = "suffix",
    existing_affixes: set[tuple[str, ...]] | None = None,
    rng: random.Random,
    engine: FeatureEngine | None = None,
) -> list[str]:
    """Phonologically erode a lexical proto-word into a realistic bound affix.

    Shortens long vowels, drops heavy clusters, prefers initial CV/C (suffix) or
    initial/final CV/V (prefix), optionally lenites stops to avoid slot collisions,
    and falls back to :func:`synthesise_affix_phones` if all eroded shapes collide.
    """
    eng = engine or get_feature_engine()
    seen = existing_affixes or set()
    pt = phonology.phonotactics
    max_on = 2 if pt.max_onset is None else int(pt.max_onset)
    max_co = 2 if pt.max_coda is None else int(pt.max_coda)
    inv = set(phonology.vowels) | set(phonology.consonants)

    def _shorten(p: str) -> str:
        base, flags, _ = eng.split_phone(p)
        if flags.get("long"):
            flags["long"] = False
            short = eng.compose_phone(base, flags, "")
            if short in inv:
                return short
        return base if base in inv else p

    cleaned = [_shorten(p) for p in source_ipa if p]
    if not cleaned:
        return synthesise_affix_phones(
            phonology, rng, position=position, existing_affixes=seen, engine=eng
        )

    candidates: list[list[str]] = []
    if position == "suffix":
        # Prefer first CV, then first VC, then last CV, then lone V/C
        for i in range(len(cleaned) - 1):
            a_v = eng.matches(cleaned[i], {"syl": True})
            b_v = eng.matches(cleaned[i + 1], {"syl": True})
            if not a_v and b_v:
                candidates.append([cleaned[i], cleaned[i + 1]])
        for i in range(len(cleaned) - 1):
            a_v = eng.matches(cleaned[i], {"syl": True})
            b_v = eng.matches(cleaned[i + 1], {"syl": True})
            if a_v and not b_v and max_co >= 1 and cleaned[i + 1] not in set(pt.disallowed_codas):
                candidates.append([cleaned[i], cleaned[i + 1]])
        if max_co >= 1:
            for p in cleaned:
                if not eng.matches(p, {"syl": True}) and p not in set(pt.disallowed_codas):
                    candidates.append([p])
        for p in cleaned:
            if eng.matches(p, {"syl": True}):
                candidates.append([p])
    else:  # prefix / infix
        for i in range(len(cleaned) - 1):
            a_v = eng.matches(cleaned[i], {"syl": True})
            b_v = eng.matches(cleaned[i + 1], {"syl": True})
            if not a_v and b_v and cleaned[i] not in set(pt.disallowed_onsets):
                candidates.append([cleaned[i], cleaned[i + 1]])
        for p in cleaned:
            if not eng.matches(p, {"syl": True}) and p not in set(pt.disallowed_onsets):
                candidates.append([p])
        for p in cleaned:
            if eng.matches(p, {"syl": True}):
                candidates.append([p])

    # Add slightly lenited/voiced variants of the primary eroded candidate
    lenited_cands: list[list[str]] = []
    for cand in candidates[:3]:
        for idx, seg in enumerate(cand):
            if eng.matches(seg, {"stop": True, "voi": False}):
                voiced = eng.closest_in_inventory(
                    eng.apply_features(seg, {"voi": True}), list(phonology.consonants)
                )
                if voiced != seg:
                    alt = list(cand)
                    alt[idx] = voiced
                    lenited_cands.append(alt)
    candidates.extend(lenited_cands)

    for cand in candidates:
        key = tuple(cand)
        if cand and key not in seen:
            return cand

    return synthesise_affix_phones(
        phonology, rng, position=position, existing_affixes=seen, engine=eng
    )
