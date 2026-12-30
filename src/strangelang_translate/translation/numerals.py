"""Non-decimal numeral decomposition and composition (E2-5)."""

from __future__ import annotations

from typing import Literal

from strangelang_translate.models.state import LanguageState

_NUM_WORDS: dict[str, int] = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20,
    "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70,
    "eighty": 80, "ninety": 90, "hundred": 100,
}

_INT_TO_CONCEPT: dict[int, str] = {v: f"{k}|NUM" for k, v in _NUM_WORDS.items()}


def parse_english_cardinal(lemma: str) -> int | None:
    """Parse an English numeral word or digit string into an integer."""
    clean = lemma.strip().lower().replace("_", " ")
    if not clean:
        return None
    if clean.isdigit():
        return int(clean)
    if clean in _NUM_WORDS:
        return _NUM_WORDS[clean]
    if "-" in clean:
        parts = [p.strip() for p in clean.split("-") if p.strip()]
        if len(parts) == 2 and parts[0] in _NUM_WORDS and parts[1] in _NUM_WORDS:
            return _NUM_WORDS[parts[0]] + _NUM_WORDS[parts[1]]
    return None


def _lookup_num_lexeme(state: LanguageState, n: int) -> tuple[str, list[str], str] | None:
    cid = _INT_TO_CONCEPT.get(n)
    if cid:
        cands = state.find_lexemes_by_concept(cid, pos="NUM") or state.find_lexemes_by_concept(cid)
        if cands:
            return cid, list(cands[0].ipa), cid.split("|", 1)[0].upper()
    digit_cid = f"{n}|NUM"
    cands = state.find_lexemes_by_concept(digit_cid)
    if cands:
        return digit_cid, list(cands[0].ipa), str(n)
    return None


def _decompose_base(n: int, base: int) -> list[int]:
    """Return additive/multiplicative unit sequence representing *n* in *base*."""
    if n <= 0:
        return [0]
    if n <= base:
        return [n]
    q, r = divmod(n, base)
    seq: list[int] = []
    if q > 1:
        seq.extend(_decompose_base(q, base))
    seq.append(base)
    if r > 0:
        seq.extend(_decompose_base(r, base))
    return seq


_BODY_PART_TALLY_POINTS: tuple[str, ...] = (
    "thumb", "index_finger", "middle_finger", "ring_finger", "little_finger",
    "wrist", "forearm", "inner_elbow", "biceps", "shoulder",
    "neck", "ear", "eye", "nose",
    "opposite_eye", "opposite_ear", "opposite_neck", "opposite_shoulder", "opposite_biceps",
    "opposite_inner_elbow", "opposite_forearm", "opposite_wrist", "opposite_little_finger",
    "opposite_ring_finger", "opposite_middle_finger", "opposite_index_finger", "opposite_thumb",
)


def _greedy_decompose_available(n: int, state: LanguageState) -> list[tuple[str, list[str], str]] | None:
    """Greedily decompose positive integer *n* using available numeral lexemes in *state*."""
    if n <= 0:
        return None
    direct = _lookup_num_lexeme(state, n)
    if direct is not None:
        return [direct]
    available: list[tuple[int, tuple[str, list[str], str]]] = []
    for k in sorted(_INT_TO_CONCEPT.keys(), reverse=True):
        if 0 < k < n:
            hit = _lookup_num_lexeme(state, k)
            if hit is not None:
                available.append((k, hit))
    if not available:
        return None
    out: list[tuple[str, list[str], str]] = []
    rem = n
    for val, entry in available:
        while rem >= val:
            out.append(entry)
            rem -= val
        if rem == 0:
            break
    return out if rem == 0 else None


def compose_numeral_value(
    n: int,
    base: str,
    state: LanguageState,
    subtype: Literal["Card", "Ord", "Dist", "Mult"] = "Card",
) -> list[tuple[str, list[str], str]] | None:
    """Compose integer *n* under *base* using target numeral lexemes."""
    if base == "body_part_tally":
        if 1 <= n <= len(_BODY_PART_TALLY_POINTS):
            pt = _BODY_PART_TALLY_POINTS[n - 1]
            cands = state.find_lexemes_by_concept(f"{pt}|NOUN") or state.find_lexemes_by_concept(
                f"{pt.replace('opposite_', '')}|NOUN"
            )
            if cands and cands[0].ipa:
                return [(cands[0].concepts[0], list(cands[0].ipa), f"TALLY.{n}.{pt.upper()}")]
            hit = _lookup_num_lexeme(state, n)
            if hit is not None and hit[1]:
                return [hit]
            # Never return empty IPA; fall back to greedy decomposition from available numerals
            return _greedy_decompose_available(n, state)
        # Above 27: base-27 recursive decomposition
        q27, r27 = divmod(n, 27)
        parts_out: list[tuple[str, list[str], str]] = []
        if q27 > 0:
            sub_q = compose_numeral_value(q27, "body_part_tally", state, subtype="Card")
            if not sub_q:
                return _greedy_decompose_available(n, state)
            parts_out.extend(sub_q)
            base_hit = compose_numeral_value(27, "body_part_tally", state, subtype="Card")
            if base_hit:
                parts_out.extend(base_hit)
        if r27 > 0:
            sub_r = compose_numeral_value(r27, "body_part_tally", state, subtype="Card")
            if not sub_r:
                return _greedy_decompose_available(n, state)
            parts_out.extend(sub_r)
        return parts_out or None

    if base == "restricted_1_2_many":
        if n >= 3:
            many_cands = state.find_lexemes_by_concept("many|ADJ") or state.find_lexemes_by_concept("many|DET")
            if many_cands:
                return [("many|ADJ", list(many_cands[0].ipa), "MANY")]
            return None
        hit = _lookup_num_lexeme(state, n)
        return [hit] if hit else None

    radix_map = {
        "decimal": 10,
        "vigesimal": 20,
        "quinary": 5,
        "quinary_vigesimal": 20,
        "duodecimal": 12,
        "senary": 6,
    }
    radix = radix_map.get(base, 10)

    if base == "quinary_vigesimal":
        q20, r20 = divmod(n, 20)
        parts_n: list[int] = []
        if q20 > 0:
            if q20 > 1:
                parts_n.extend(_decompose_base(q20, 5))
            parts_n.append(20)
        if r20 > 0:
            parts_n.extend(_decompose_base(r20, 5))
        if not parts_n:
            parts_n = [0]
    else:
        parts_n = _decompose_base(n, radix)

    resolved: list[tuple[str, list[str], str]] = []
    for unit in parts_n:
        item = _lookup_num_lexeme(state, unit)
        if item is not None:
            resolved.append(item)
            continue
        sub = _greedy_decompose_available(unit, state)
        if sub is None:
            return None
        resolved.extend(sub)

    if subtype != "Card" and resolved:
        last_cid, last_ipa, last_gloss = resolved[-1]
        num_par = state.get_paradigm("NUM", "default")
        if num_par is not None:
            from strangelang_translate.models.lexicon import Lexeme

            tmp_lx = Lexeme(lexeme_id="_tmp_num", ipa=last_ipa, pos="NUM", concepts=[last_cid])
            inf_ipa, g_tags = num_par.inflect(tmp_lx, {"NumType": subtype})
            if inf_ipa:
                resolved[-1] = (last_cid, inf_ipa, ".".join([last_gloss, *g_tags]))
    return resolved
