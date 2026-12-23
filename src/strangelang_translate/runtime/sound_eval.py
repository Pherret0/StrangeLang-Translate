"""Minimal read-only declarative sound-rule parser and phonological evaluator."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from strangelang_translate.models.phonology import (
    FeatureEngine,
    IPASegmenter,
    PhonotacticsProfile,
    get_feature_engine,
)

POSITIONAL_SYLLABLE_FEATURES: frozenset[str] = frozenset(
    {"onset", "coda", "nucleus", "open", "closed"}
)

_TONE_SHORTHAND_MAP: dict[str, str] = {
    "H": "high_tone",
    "M": "mid_tone",
    "L": "low_tone",
    "LH": "rising_tone",
    "HL": "falling_tone",
    "LHL": "dipping_tone",
    "HLH": "peaking_tone",
}


def _normalise_rule_feature_key(raw_key: str) -> str:
    stripped = raw_key.strip()
    if stripped in _TONE_SHORTHAND_MAP:
        return _TONE_SHORTHAND_MAP[stripped]
    return stripped


class SoundRuleSyntaxError(ValueError):
    """Raised when a declarative sound rule string has invalid syntax or disallowed directives."""


@dataclass(frozen=True)
class PatternElement:
    """Single element in a phonological target or environment pattern."""

    kind: Literal[
        "boundary", "morpheme_boundary", "syllable_boundary", "literal", "set", "features", "zero"
    ]
    literal: str = ""
    choices: tuple[str, ...] = ()
    features: dict[str, bool] = field(default_factory=dict)
    repeat_star: bool = False


@dataclass(frozen=True)
class ReplacementSpec:
    """Right-hand side of a sound change rule."""

    kind: Literal["zero", "literals", "features"]
    literals: tuple[str, ...] = ()
    features: dict[str, bool] = field(default_factory=dict)


@dataclass(frozen=True)
class SoundRuleAST:
    target: tuple[PatternElement, ...]
    replacement: ReplacementSpec
    left_env: tuple[PatternElement, ...] = ()
    right_env: tuple[PatternElement, ...] = ()
    raw: str = ""


@dataclass(frozen=True)
class SyllableAnalysis:
    """Computed syllable boundaries and segment-position sets for a phone sequence."""

    boundaries: frozenset[int] = field(default_factory=frozenset)
    onset_indices: frozenset[int] = field(default_factory=frozenset)
    nucleus_indices: frozenset[int] = field(default_factory=frozenset)
    coda_indices: frozenset[int] = field(default_factory=frozenset)
    open_syllable_indices: frozenset[int] = field(default_factory=frozenset)
    closed_syllable_indices: frozenset[int] = field(default_factory=frozenset)


_EMPTY_SYLLABLE_ANALYSIS = SyllableAnalysis()


def _sonority_rank(phone: str, engine: FeatureEngine) -> int:
    """Clements 5-level Sonority Sequencing Principle rank (0=obstruent .. 4=vowel)."""
    feats = engine.get_features(phone)
    if feats.get("syl"):
        return 4
    if not feats.get("son"):
        return 0
    if feats.get("nas"):
        return 1
    if feats.get("lat") or feats.get("rhotic") or feats.get("trill") or feats.get("tap"):
        return 2
    return 3


def _valid_sonority_onset(run: list[str], engine: FeatureEngine) -> bool:
    if len(run) <= 1:
        return True
    ranks = [_sonority_rank(p, engine) for p in run]
    return all(ranks[i] < ranks[i + 1] for i in range(len(ranks) - 1))


def syllabify_phones(
    phones: list[str],
    engine: FeatureEngine,
    phonotactics: PhonotacticsProfile | None = None,
) -> SyllableAnalysis:
    """Syllabify *phones* using Sonority-Guided Maximal Onset respecting *phonotactics*."""
    vowel_idxs = [i for i, p in enumerate(phones) if engine.matches(p, {"syl": True})]
    if not vowel_idxs:
        return _EMPTY_SYLLABLE_ANALYSIS

    internal_boundaries: list[int] = []
    has_pt = phonotactics is not None and phonotactics.has_constraints()
    for k in range(len(vowel_idxs) - 1):
        c_start = vowel_idxs[k] + 1
        c_end = vowel_idxs[k + 1]
        run = phones[c_start:c_end]
        if not run:
            internal_boundaries.append(c_start)
            continue

        chosen_s: int | None = None
        if has_pt:
            assert phonotactics is not None
            require_ssp = not bool(phonotactics.allowed_onset_clusters)
            # Pass 1: phonotactics + rising sonority (unless explicit onset clusters override SSP)
            for s in range(len(run) + 1):
                coda_part = run[:s]
                onset_part = run[s:]
                if (
                    phonotactics._coda_ok(coda_part, engine)
                    and phonotactics._onset_ok(onset_part, engine)
                    and (not require_ssp or _valid_sonority_onset(onset_part, engine))
                ):
                    chosen_s = s
                    break
            # Pass 2: phonotactics alone
            if chosen_s is None:
                for s in range(len(run) + 1):
                    if phonotactics._coda_ok(run[:s], engine) and phonotactics._onset_ok(
                        run[s:], engine
                    ):
                        chosen_s = s
                        break
        # Fallback / unconstrained: smallest s with rising-sonority onset
        if chosen_s is None:
            for s in range(len(run) + 1):
                if _valid_sonority_onset(run[s:], engine):
                    chosen_s = s
                    break
        if chosen_s is None:
            chosen_s = len(run)
        internal_boundaries.append(c_start + chosen_s)

    onsets: set[int] = set()
    nuclei: set[int] = set(vowel_idxs)
    codas: set[int] = set()
    open_idxs: set[int] = set()
    closed_idxs: set[int] = set()

    bounds_edges = [0, *internal_boundaries, len(phones)]
    for k, v_idx in enumerate(vowel_idxs):
        start = bounds_edges[k]
        end = bounds_edges[k + 1]
        for idx in range(start, v_idx):
            onsets.add(idx)
        for idx in range(v_idx + 1, end):
            codas.add(idx)
        target_set = open_idxs if (v_idx + 1 == end) else closed_idxs
        for idx in range(start, end):
            target_set.add(idx)

    return SyllableAnalysis(
        boundaries=frozenset(internal_boundaries),
        onset_indices=frozenset(onsets),
        nucleus_indices=frozenset(nuclei),
        coda_indices=frozenset(codas),
        open_syllable_indices=frozenset(open_idxs),
        closed_syllable_indices=frozenset(closed_idxs),
    )


def rule_uses_syllable_info(rule: SoundRuleAST, engine: FeatureEngine) -> bool:
    """Return True if *rule* references `.`/`$` boundaries or syllable-position features."""
    for seq in (rule.target, rule.left_env, rule.right_env):
        for elem in seq:
            if elem.kind == "syllable_boundary":
                return True
            if elem.kind == "features" and any(
                engine.normalise_feature_name(k) in POSITIONAL_SYLLABLE_FEATURES
                for k in elem.features
            ):
                return True
    return False


def _split_top_level_tokens(expr: str) -> list[str]:
    tokens: list[str] = []
    i = 0
    n = len(expr)
    while i < n:
        ch = expr[i]
        if ch.isspace():
            i += 1
            continue
        if ch == "[":
            end = expr.find("]", i)
            if end == -1:
                raise SoundRuleSyntaxError(f"Unclosed '[' in pattern: {expr}")
            tok = expr[i : end + 1]
            i = end + 1
            if i < n and expr[i] == "*":
                tok += "*"
                i += 1
            tokens.append(tok)
        else:
            j = i
            while j < n and not expr[j].isspace() and expr[j] != "[":
                j += 1
            tokens.append(expr[i:j])
            i = j
    return tokens


def _parse_pattern_element(tok: str) -> PatternElement:
    repeat_star = False
    if tok.endswith("*") and len(tok) > 1:
        repeat_star = True
        tok = tok[:-1]

    if tok == "#":
        return PatternElement(kind="boundary")
    if tok == "+":
        return PatternElement(kind="morpheme_boundary")
    if tok in {".", "$"}:
        return PatternElement(kind="syllable_boundary")
    if tok == "0":
        return PatternElement(kind="zero")
    if tok == "V":
        return PatternElement(kind="features", features={"syl": True}, repeat_star=repeat_star)
    if tok == "C":
        return PatternElement(kind="features", features={"syl": False}, repeat_star=repeat_star)
    if tok.startswith("[") and tok.endswith("]"):
        inner = tok[1:-1].strip()
        parts = [p.strip() for p in inner.split(",") if p.strip()]
        if parts and all(p[0] in {"+", "-"} for p in parts):
            feats: dict[str, bool] = {}
            for p in parts:
                feats[_normalise_rule_feature_key(p[1:])] = p[0] == "+"
            return PatternElement(kind="features", features=feats, repeat_star=repeat_star)
        return PatternElement(kind="set", choices=tuple(parts), repeat_star=repeat_star)
    return PatternElement(kind="literal", literal=tok, repeat_star=repeat_star)


def _parse_unbracketed_token(tok: str) -> list[PatternElement]:
    if tok == "0":
        return [PatternElement(kind="zero")]
    elems: list[PatternElement] = []
    i = 0
    n = len(tok)
    while i < n:
        ch = tok[i]
        if ch == "#":
            elems.append(PatternElement(kind="boundary"))
            i += 1
        elif ch == "+":
            elems.append(PatternElement(kind="morpheme_boundary"))
            i += 1
        elif ch in {".", "$"}:
            elems.append(PatternElement(kind="syllable_boundary"))
            i += 1
        elif ch in {"V", "C"}:
            repeat_star = False
            i += 1
            if i < n and tok[i] == "*":
                repeat_star = True
                i += 1
            elems.append(
                PatternElement(
                    kind="features",
                    features={"syl": ch == "V"},
                    repeat_star=repeat_star,
                )
            )
        else:
            j = i
            while j < n and tok[j] not in {"#", "+", ".", "$", "V", "C", "*"}:
                j += 1
            chunk = tok[i:j]
            i = j
            repeat_star = False
            if i < n and tok[i] == "*":
                repeat_star = True
                i += 1
            if not chunk:
                continue
            segs = IPASegmenter.segment(chunk) or [chunk]
            for seg_idx, seg in enumerate(segs):
                elems.append(
                    PatternElement(
                        kind="literal",
                        literal=seg,
                        repeat_star=(repeat_star and seg_idx == len(segs) - 1),
                    )
                )
    return elems


def _parse_pattern_sequence(expr: str) -> tuple[PatternElement, ...]:
    expr = expr.strip()
    if not expr:
        return ()
    out: list[PatternElement] = []
    for tok in _split_top_level_tokens(expr):
        if tok.startswith("["):
            out.append(_parse_pattern_element(tok))
        else:
            out.extend(_parse_unbracketed_token(tok))
    return tuple(out)


def _parse_replacement(expr: str) -> ReplacementSpec:
    expr = expr.strip()
    if expr == "0":
        return ReplacementSpec(kind="zero")
    if expr.startswith("[") and expr.endswith("]"):
        inner = expr[1:-1].strip()
        parts = [p.strip() for p in inner.split(",") if p.strip()]
        if parts and all(p[0] in {"+", "-"} for p in parts):
            feats = {_normalise_rule_feature_key(p[1:]): (p[0] == "+") for p in parts}
            return ReplacementSpec(kind="features", features=feats)
    tokens = _split_top_level_tokens(expr)
    literals: list[str] = []
    for t in tokens:
        literals.extend(IPASegmenter.segment(t) or [t])
    return ReplacementSpec(kind="literals", literals=tuple(literals))


def parse_sound_rule(line: str) -> SoundRuleAST:
    """Parse a single declarative ``sound ...`` line (rejects authoring directives)."""
    stripped = line.strip()
    if not stripped.lower().startswith("sound "):
        raise SoundRuleSyntaxError(f"Only 'sound' rules are supported at runtime: {line}")
    body = stripped[len("sound") :].strip()
    env_part = ""
    if "/" in body:
        rule_part, env_part = body.split("/", 1)
    else:
        rule_part = body
    if "->" not in rule_part:
        raise SoundRuleSyntaxError(f"Expected '->' in sound rule: {line}")
    lhs_str, rhs_str = rule_part.split("->", 1)

    target_elems = _parse_pattern_sequence(lhs_str)
    if not target_elems:
        raise SoundRuleSyntaxError(f"Empty target in sound rule: {line}")
    replacement = _parse_replacement(rhs_str)
    if replacement.kind == "features":
        eng = get_feature_engine()
        bad_feats = sorted(
            eng.normalise_feature_name(k)
            for k in replacement.features
            if eng.normalise_feature_name(k) in POSITIONAL_SYLLABLE_FEATURES
        )
        if bad_feats:
            joined = ", ".join(bad_feats)
            raise SoundRuleSyntaxError(
                f"Syllable-position feature(s) ({joined}) are matching conditions only and "
                f"cannot appear on the right-hand side of '->': {line}"
            )

    left_env: tuple[PatternElement, ...] = ()
    right_env: tuple[PatternElement, ...] = ()
    if env_part.strip():
        if "_" not in env_part:
            raise SoundRuleSyntaxError(f"Expected '_' placeholder in environment: {line}")
        left_str, right_str = env_part.split("_", 1)
        left_env = _parse_pattern_sequence(left_str)
        right_env = _parse_pattern_sequence(right_str)

    return SoundRuleAST(
        target=target_elems,
        replacement=replacement,
        left_env=left_env,
        right_env=right_env,
        raw=stripped,
    )


def parse_sound_rules(text: str) -> list[SoundRuleAST]:
    """Parse one or more ``sound`` lines, skipping blanks and comments."""
    out: list[SoundRuleAST] = []
    for raw in text.splitlines():
        clean = raw.split("#", 1)[0].strip() if raw.lstrip().startswith("#") else raw.strip()
        if not clean:
            continue
        out.append(parse_sound_rule(clean))
    return out


def compute_stressed_vowel_indices(
    phones: list[str], stress_rule: str, engine: FeatureEngine
) -> set[int]:
    """Identify stressed vowel indices via explicit marks or phonological stress_rule."""
    explicit: set[int] = set()
    vowel_indices: list[int] = []
    for idx, p in enumerate(phones):
        if engine.matches(p, {"syl": True}):
            vowel_indices.append(idx)
            if p.startswith("\u02c8") or engine.matches(p, {"stress": True}):
                explicit.add(idx)
        elif p.startswith("\u02c8"):
            for j in range(idx + 1, len(phones)):
                if engine.matches(phones[j], {"syl": True}):
                    explicit.add(j)
                    break

    if explicit:
        return explicit
    if stress_rule in {"none", "lexical"}:
        return set()
    if not vowel_indices:
        return set()
    if len(vowel_indices) == 1:
        return {vowel_indices[0]}
    if stress_rule == "initial":
        return {vowel_indices[0]}
    if stress_rule == "ultimate":
        return {vowel_indices[-1]}
    if stress_rule == "antepenultimate":
        return {vowel_indices[-3] if len(vowel_indices) >= 3 else vowel_indices[0]}
    if stress_rule == "weight_sensitive" and len(vowel_indices) >= 3:
        penult_idx = vowel_indices[-2]
        ult_idx = vowel_indices[-1]
        penult_phone = phones[penult_idx]
        is_long = engine.matches(penult_phone, {"long": True})
        intervening_c = ult_idx - penult_idx - 1
        if is_long or intervening_c >= 2:
            return {penult_idx}
        return {vowel_indices[-3]}
    return {vowel_indices[-2]}


def _match_single_element(
    phones: list[str],
    idx: int,
    elem: PatternElement,
    stressed_indices: set[int],
    engine: FeatureEngine,
    syl_analysis: SyllableAnalysis | None = None,
) -> bool:
    if idx < 0 or idx >= len(phones):
        return False
    phone = phones[idx]
    if elem.kind == "literal":
        base, flags, _ = engine.split_phone(phone)
        lit_base, lit_flags, _ = engine.split_phone(elem.literal)
        if base != lit_base:
            return False
        if lit_flags.get("long") and not flags.get("long"):
            return False
        if lit_flags.get("nasalised") and not flags.get("nasalised"):
            return False
        if lit_flags.get("tone") and any(
            lit_flags.get(k) != flags.get(k)
            for k in (
                "high_tone",
                "mid_tone",
                "low_tone",
                "rising_tone",
                "falling_tone",
                "dipping_tone",
                "peaking_tone",
            )
        ):
            return False
        if lit_flags.get("downstep") and not flags.get("downstep"):
            return False
        if "\u02b0" in elem.literal and "\u02b0" not in phone:
            return False
        if "\u02b0" in phone and "\u02b0" not in elem.literal:
            return False
        return True
    if elem.kind == "set":
        base, flags, _ = engine.split_phone(phone)
        for choice in elem.choices:
            c_base, c_flags, _ = engine.split_phone(choice)
            if base == c_base and (not c_flags.get("long") or flags.get("long")):
                return True
        return False
    if elem.kind == "features":
        for k, expected in elem.features.items():
            norm_k = engine.normalise_feature_name(k)
            if norm_k == "stress":
                if (idx in stressed_indices) != expected:
                    return False
            elif norm_k in POSITIONAL_SYLLABLE_FEATURES:
                if syl_analysis is None:
                    return False
                if norm_k == "onset":
                    actual = idx in syl_analysis.onset_indices
                elif norm_k == "coda":
                    actual = idx in syl_analysis.coda_indices
                elif norm_k == "nucleus":
                    actual = idx in syl_analysis.nucleus_indices
                elif norm_k == "open":
                    actual = idx in syl_analysis.open_syllable_indices
                else:  # "closed"
                    actual = idx in syl_analysis.closed_syllable_indices
                if actual != expected:
                    return False
            else:
                if not engine.matches(phone, {norm_k: expected}):
                    return False
        return True
    return False


def _match_pattern_forward(
    phones: list[str],
    pos: int,
    pattern: tuple[PatternElement, ...],
    pat_idx: int,
    stressed_indices: set[int],
    engine: FeatureEngine,
    boundary_set: frozenset[int] = frozenset(),
    syl_analysis: SyllableAnalysis | None = None,
) -> list[int]:
    if pat_idx == len(pattern):
        return [pos]
    elem = pattern[pat_idx]
    if elem.kind == "boundary":
        if pos == len(phones):
            return _match_pattern_forward(
                phones, pos, pattern, pat_idx + 1, stressed_indices, engine, boundary_set, syl_analysis
            )
        return []
    if elem.kind == "morpheme_boundary":
        if pos in boundary_set or pos == len(phones):
            return _match_pattern_forward(
                phones, pos, pattern, pat_idx + 1, stressed_indices, engine, boundary_set, syl_analysis
            )
        return []
    if elem.kind == "syllable_boundary":
        if (syl_analysis is not None and pos in syl_analysis.boundaries) or pos == len(phones):
            return _match_pattern_forward(
                phones, pos, pattern, pat_idx + 1, stressed_indices, engine, boundary_set, syl_analysis
            )
        return []
    if elem.repeat_star:
        ends: list[int] = []
        cur = pos
        ends.extend(
            _match_pattern_forward(
                phones, cur, pattern, pat_idx + 1, stressed_indices, engine, boundary_set, syl_analysis
            )
        )
        while cur < len(phones) and _match_single_element(
            phones, cur, elem, stressed_indices, engine, syl_analysis
        ):
            cur += 1
            ends.extend(
                _match_pattern_forward(
                    phones, cur, pattern, pat_idx + 1, stressed_indices, engine, boundary_set, syl_analysis
                )
            )
        return ends
    if _match_single_element(phones, pos, elem, stressed_indices, engine, syl_analysis):
        return _match_pattern_forward(
            phones, pos + 1, pattern, pat_idx + 1, stressed_indices, engine, boundary_set, syl_analysis
        )
    return []


def _match_pattern_backward(
    phones: list[str],
    pos: int,
    pattern: tuple[PatternElement, ...],
    pat_idx: int,
    stressed_indices: set[int],
    engine: FeatureEngine,
    boundary_set: frozenset[int] = frozenset(),
    syl_analysis: SyllableAnalysis | None = None,
) -> bool:
    if pat_idx < 0:
        return True
    elem = pattern[pat_idx]
    if elem.kind == "boundary":
        if pos == 0:
            return _match_pattern_backward(
                phones, pos, pattern, pat_idx - 1, stressed_indices, engine, boundary_set, syl_analysis
            )
        return False
    if elem.kind == "morpheme_boundary":
        if pos in boundary_set or pos == 0:
            return _match_pattern_backward(
                phones, pos, pattern, pat_idx - 1, stressed_indices, engine, boundary_set, syl_analysis
            )
        return False
    if elem.kind == "syllable_boundary":
        if (syl_analysis is not None and pos in syl_analysis.boundaries) or pos == 0:
            return _match_pattern_backward(
                phones, pos, pattern, pat_idx - 1, stressed_indices, engine, boundary_set, syl_analysis
            )
        return False
    if elem.repeat_star:
        if _match_pattern_backward(
            phones, pos, pattern, pat_idx - 1, stressed_indices, engine, boundary_set, syl_analysis
        ):
            return True
        cur = pos
        while cur > 0 and _match_single_element(
            phones, cur - 1, elem, stressed_indices, engine, syl_analysis
        ):
            cur -= 1
            if _match_pattern_backward(
                phones, cur, pattern, pat_idx - 1, stressed_indices, engine, boundary_set, syl_analysis
            ):
                return True
        return False
    if pos > 0 and _match_single_element(phones, pos - 1, elem, stressed_indices, engine, syl_analysis):
        return _match_pattern_backward(
            phones, pos - 1, pattern, pat_idx - 1, stressed_indices, engine, boundary_set, syl_analysis
        )
    return False


def apply_sound_rule_to_phones_with_boundaries(
    phones: list[str],
    rule: SoundRuleAST,
    stress_rule: str = "penultimate",
    engine: FeatureEngine | None = None,
    morpheme_boundaries: list[int] | None = None,
    prefix_len: int = 0,
    phonotactics: PhonotacticsProfile | None = None,
) -> tuple[list[str], list[int], int]:
    """Apply a SoundRuleAST while remapping internal morpheme boundary indices and prefix length."""
    eng = engine or get_feature_engine()
    in_bnds = list(morpheme_boundaries or [])
    bset = frozenset(b for b in in_bnds if 0 < b < len(phones))
    if not phones and rule.target[0].kind != "zero":
        return list(phones), [], 0

    stressed = compute_stressed_vowel_indices(phones, stress_rule, eng)
    syl_analysis = (
        syllabify_phones(phones, eng, phonotactics) if rule_uses_syllable_info(rule, eng) else None
    )
    old_to_new: dict[int, int] = {}

    if len(rule.target) == 1 and rule.target[0].kind == "zero":
        if rule.replacement.kind == "zero":
            return list(phones), [b for b in in_bnds if 0 < b < len(phones)], prefix_len
        right_starts_boundary = bool(
            rule.right_env
            and rule.right_env[0].kind in {"morpheme_boundary", "syllable_boundary"}
        )
        out: list[str] = []
        i = 0
        while i <= len(phones):
            left_ok = _match_pattern_backward(
                phones, i, rule.left_env, len(rule.left_env) - 1, stressed, eng, bset, syl_analysis
            )
            right_ok = bool(
                _match_pattern_forward(
                    phones, i, rule.right_env, 0, stressed, eng, bset, syl_analysis
                )
            )
            if not right_starts_boundary:
                old_to_new[i] = len(out)
            if left_ok and right_ok and rule.replacement.kind == "literals":
                out.extend(rule.replacement.literals)
            if right_starts_boundary:
                old_to_new[i] = len(out)
            if i < len(phones):
                out.append(phones[i])
            i += 1
        new_bnds = sorted(
            {old_to_new[b] for b in in_bnds if b in old_to_new and 0 < old_to_new[b] < len(out)}
        )
        new_plen = old_to_new.get(prefix_len, prefix_len) if prefix_len > 0 else 0
        return out, new_bnds, new_plen

    out_phones: list[str] = []
    i = 0
    n = len(phones)
    while i < n:
        old_to_new[i] = len(out_phones)
        ends = _match_pattern_forward(phones, i, rule.target, 0, stressed, eng, bset, syl_analysis)
        matched_end: int | None = None
        for end_pos in ends:
            left_ok = _match_pattern_backward(
                phones, i, rule.left_env, len(rule.left_env) - 1, stressed, eng, bset, syl_analysis
            )
            right_ok = bool(
                _match_pattern_forward(
                    phones, end_pos, rule.right_env, 0, stressed, eng, bset, syl_analysis
                )
            )
            if left_ok and right_ok:
                matched_end = end_pos
                break

        if matched_end is None:
            out_phones.append(phones[i])
            i += 1
            continue

        for k in range(i + 1, matched_end):
            old_to_new[k] = len(out_phones)

        if rule.replacement.kind == "zero":
            pass
        elif rule.replacement.kind == "literals":
            out_phones.extend(rule.replacement.literals)
        elif rule.replacement.kind == "features":
            for j in range(i, matched_end):
                out_phones.append(eng.apply_features(phones[j], rule.replacement.features))
        i = matched_end
    old_to_new[n] = len(out_phones)

    new_bnds = sorted(
        {old_to_new[b] for b in in_bnds if b in old_to_new and 0 < old_to_new[b] < len(out_phones)}
    )
    new_plen = min(len(out_phones), old_to_new.get(prefix_len, prefix_len)) if prefix_len > 0 else 0
    return out_phones, new_bnds, new_plen


def apply_sound_rule_to_phones(
    phones: list[str],
    rule: SoundRuleAST,
    stress_rule: str = "penultimate",
    engine: FeatureEngine | None = None,
    phonotactics: PhonotacticsProfile | None = None,
) -> list[str]:
    """Apply a single SoundRuleAST left-to-right to an IPA phone list."""
    out, _, _ = apply_sound_rule_to_phones_with_boundaries(
        phones, rule, stress_rule, engine, phonotactics=phonotactics
    )
    return out
