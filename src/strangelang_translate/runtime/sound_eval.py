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
from strangelang_translate.models.segment import parse_segment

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
    """Computed syllable boundaries, segment-position sets, and moraic weights for a phone sequence."""

    boundaries: frozenset[int] = field(default_factory=frozenset)
    onset_indices: frozenset[int] = field(default_factory=frozenset)
    nucleus_indices: frozenset[int] = field(default_factory=frozenset)
    coda_indices: frozenset[int] = field(default_factory=frozenset)
    open_syllable_indices: frozenset[int] = field(default_factory=frozenset)
    closed_syllable_indices: frozenset[int] = field(default_factory=frozenset)
    syllable_weights: tuple[int, ...] = ()


_EMPTY_SYLLABLE_ANALYSIS = SyllableAnalysis()

_HARMONIC_STOP_ORDER: dict[str, int] = {
    "p": 0, "b": 0, "p͡f": 0, "b͡v": 0,
    "t": 1, "d": 1, "t͡s": 1, "d͡z": 1, "t͡ʃ": 1, "d͡ʒ": 1,
    "c": 2, "ɟ": 2, "t͡ɕ": 2, "d͡ʑ": 2,
    "k": 3, "ɡ": 3, "g": 3, "q": 4, "ɢ": 4,
}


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


def _valid_sonority_onset(
    run: list[str],
    engine: FeatureEngine,
    *,
    allow_s_clusters: bool = False,
    allow_harmonic_clusters: bool = False,
) -> bool:
    if len(run) <= 1:
        return True
    ranks = [_sonority_rank(p, engine) for p in run]
    if all(ranks[i] < ranks[i + 1] for i in range(len(ranks) - 1)):
        return True
    # SSP-violating s-clusters (sibilant fricative + voiceless stop + rising sonority tail, e.g. sp, str, ʃpl)
    if allow_s_clusters and len(run) >= 2 and engine.matches(run[0], {"strid": True, "fricative": True}):
        rest_ok = len(run) == 2 or all(ranks[i] < ranks[i + 1] for i in range(1, len(ranks) - 1))
        if rest_ok and engine.matches(run[1], {"stop": True, "voi": False}):
            return True
    # Georgian-style front-to-back harmonic stop/affricate clusters (e.g. pt, tk, bd, t͡sk)
    if allow_harmonic_clusters:
        stop_ranks: list[int] = []
        for p in run:
            base, _, _ = engine.split_phone(p)
            sr = _HARMONIC_STOP_ORDER.get(base)
            if sr is None:
                stop_ranks = []
                break
            stop_ranks.append(sr)
        if len(stop_ranks) == len(run) and all(stop_ranks[i] < stop_ranks[i + 1] for i in range(len(stop_ranks) - 1)):
            return True
    return False


def _declared_diphthong_pairs(
    diphthongs: list[str] | tuple[str, ...] | set[str] | None,
) -> set[tuple[str, str]]:
    """Extract canonical ``(v1_base, v2_base)`` pairs from declared monophonemic diphthongs."""
    if not diphthongs:
        return set()
    pairs: set[tuple[str, str]] = set()
    for dp in diphthongs:
        seg = parse_segment(dp)
        if seg.offglide and seg.parts:
            pairs.add((seg.parts[0], seg.offglide[0]))
        elif len(seg.parts) >= 2:
            pairs.add((seg.parts[0], seg.parts[1]))
    return pairs


def syllabify_phones(
    phones: list[str],
    engine: FeatureEngine,
    phonotactics: PhonotacticsProfile | None = None,
    coda_weight: Literal["heavy", "light"] = "heavy",
    diphthongs: list[str] | tuple[str, ...] | set[str] | None = None,
) -> SyllableAnalysis:
    """Syllabify *phones* using Sonority-Guided Maximal Onset respecting *phonotactics*."""
    vowel_idxs = [i for i, p in enumerate(phones) if engine.matches(p, {"syl": True})]
    if not vowel_idxs:
        return _EMPTY_SYLLABLE_ANALYSIS

    # Identify adjacent non-syllabic vowel offglides (e.g. ['p', 'a', 'ɪ̯', 'k']) AND
    # declared unmarked monophonemic diphthongs (e.g. ['p', 'a', 'ɪ', 'k'] with diphthongs=['aɪ']).
    offglide_of: dict[int, int] = {}
    diph_pairs = _declared_diphthong_pairs(diphthongs)
    if diph_pairs:
        filtered_v: list[int] = []
        skip_next = False
        for pos_k, v_idx in enumerate(vowel_idxs):
            if skip_next:
                skip_next = False
                continue
            filtered_v.append(v_idx)
            if pos_k + 1 < len(vowel_idxs) and vowel_idxs[pos_k + 1] == v_idx + 1:
                s1 = parse_segment(phones[v_idx])
                s2 = parse_segment(phones[v_idx + 1])
                if s1.parts and s2.parts and (s1.parts[0], s2.parts[0]) in diph_pairs:
                    offglide_of[v_idx + 1] = v_idx
                    skip_next = True
        vowel_idxs = filtered_v
    for v_idx in vowel_idxs:
        nxt = v_idx + 1
        if nxt < len(phones) and nxt not in offglide_of:
            n_seg = parse_segment(phones[nxt])
            if "non_syllabic" in n_seg.modifiers:
                offglide_of[nxt] = v_idx
        prv = v_idx - 1
        if prv >= 0 and prv not in offglide_of:
            p_seg = parse_segment(phones[prv])
            if "non_syllabic" in p_seg.modifiers and prv not in vowel_idxs:
                offglide_of[prv] = v_idx

    internal_boundaries: list[int] = []
    has_pt = phonotactics is not None and phonotactics.has_constraints()
    allow_s = bool(phonotactics and phonotactics.allow_s_clusters)
    allow_harm = bool(phonotactics and phonotactics.allow_harmonic_clusters)
    for k in range(len(vowel_idxs) - 1):
        c_start = vowel_idxs[k] + 1
        c_end = vowel_idxs[k + 1]
        # Advance c_start past any trailing offglide attached to vowel k
        while c_start < c_end and offglide_of.get(c_start) == vowel_idxs[k]:
            c_start += 1
        # Pull c_end back before any leading onglide attached to vowel k+1
        while c_end > c_start and offglide_of.get(c_end - 1) == vowel_idxs[k + 1]:
            c_end -= 1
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
                    and (
                        not require_ssp
                        or _valid_sonority_onset(
                            onset_part,
                            engine,
                            allow_s_clusters=allow_s,
                            allow_harmonic_clusters=allow_harm,
                        )
                    )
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
                if _valid_sonority_onset(
                    run[s:],
                    engine,
                    allow_s_clusters=allow_s,
                    allow_harmonic_clusters=allow_harm,
                ):
                    chosen_s = s
                    break
        if chosen_s is None:
            chosen_s = len(run)
        internal_boundaries.append(c_start + chosen_s)

    onsets: set[int] = set()
    nuclei: set[int] = set(vowel_idxs) | set(offglide_of.keys())
    codas: set[int] = set()
    open_idxs: set[int] = set()
    closed_idxs: set[int] = set()

    bounds_edges = [0, *internal_boundaries, len(phones)]
    weights: list[int] = []
    for k, v_idx in enumerate(vowel_idxs):
        start = bounds_edges[k]
        end = bounds_edges[k + 1]
        for idx in range(start, end):
            if idx in nuclei:
                continue
            if idx < v_idx:
                onsets.add(idx)
            else:
                codas.add(idx)
        has_coda = any(idx not in nuclei and idx > v_idx for idx in range(start, end))
        target_set = closed_idxs if has_coda else open_idxs
        for idx in range(start, end):
            target_set.add(idx)
        # Moraic weight: long vowel or diphthong = 2, short vowel/syllabic C = 1, +1 if closed & coda_weight=="heavy"
        nuc_seg = parse_segment(phones[v_idx])
        has_offglide = any(offglide_of.get(idx) == v_idx for idx in range(start, end))
        mora = 2 if (nuc_seg.length in {"long", "overlong"} or nuc_seg.is_diphthong or has_offglide) else 1
        if has_coda and coda_weight == "heavy":
            mora += 1
        weights.append(mora)

    return SyllableAnalysis(
        boundaries=frozenset(internal_boundaries),
        onset_indices=frozenset(onsets),
        nucleus_indices=frozenset(nuclei),
        coda_indices=frozenset(codas),
        open_syllable_indices=frozenset(open_idxs),
        closed_syllable_indices=frozenset(closed_idxs),
        syllable_weights=tuple(weights),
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
        # Merge V[...] / C[...] shorthand into a single token (B1-8)
        if ch in {"V", "C"} and i + 1 < n and expr[i + 1] == "[":
            end = expr.find("]", i + 1)
            if end == -1:
                raise SoundRuleSyntaxError(f"Unclosed '[' in pattern: {expr}")
            tok = expr[i : end + 1]
            i = end + 1
            if i < n and expr[i] == "*":
                tok += "*"
                i += 1
            tokens.append(tok)
        elif ch == "[":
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
                if expr[j] in {"V", "C"} and j + 1 < n and expr[j + 1] == "[" and j > i:
                    break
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
    if len(tok) >= 3 and tok[0] in {"V", "C"} and tok[1] == "[" and tok.endswith("]"):
        inner = tok[2:-1].strip()
        parts = [p.strip() for p in inner.split(",") if p.strip()]
        if not parts or not all(p[0] in {"+", "-"} for p in parts):
            raise SoundRuleSyntaxError(f"Expected [+feat]/[-feat] inside {tok}")
        feats: dict[str, bool] = {"syl": tok[0] == "V"}
        for p in parts:
            feats[_normalise_rule_feature_key(p[1:])] = p[0] == "+"
        return PatternElement(kind="features", features=feats, repeat_star=repeat_star)
    if tok.startswith("[") and tok.endswith("]"):
        inner = tok[1:-1].strip()
        if "," in inner:
            parts = [p.strip() for p in inner.split(",") if p.strip()]
        else:
            parts = [p.strip() for p in inner.split() if p.strip()]
        if parts and all(p[0] in {"+", "-"} for p in parts):
            feats = {}
            for p in parts:
                feats[_normalise_rule_feature_key(p[1:])] = p[0] == "+"
            return PatternElement(kind="features", features=feats, repeat_star=repeat_star)
        # Comma-less set shorthand e.g. [ptk] -> ('p', 't', 'k') (B1-8)
        if "," not in inner and len(parts) == 1:
            segs = IPASegmenter.segment(parts[0])
            if len(segs) > 1:
                return PatternElement(kind="set", choices=tuple(segs), repeat_star=repeat_star)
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
        if tok.startswith("[") or (len(tok) >= 3 and tok[0] in {"V", "C"} and tok[1] == "["):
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
    # Catch SPE trap e.g. 'sound a -> e [+long]' (B1-8)
    for t in tokens:
        if t.startswith("["):
            raise SoundRuleSyntaxError(
                f"Cannot mix literal segments and feature brackets on the right-hand side of '->': {expr}"
            )
    literals: list[str] = []
    for t in tokens:
        literals.extend(IPASegmenter.segment(t) or [t])
    return ReplacementSpec(kind="literals", literals=tuple(literals))


def _strip_paired_slashes(expr: str) -> str:
    s = expr.strip()
    if len(s) >= 2 and s.startswith("/") and s.endswith("/") and s.count("/") == 2:
        return s[1:-1].strip()
    return s


def _split_rule_and_env(body: str) -> tuple[str, str]:
    """Split 'LHS -> RHS / ENV' without breaking paired phoneme slashes '/p/ -> /f/' (B1-8)."""
    if "->" not in body:
        return body, ""
    lhs_raw, after_arrow = body.split("->", 1)
    # Only search for environment slash AFTER '->'
    after_stripped = after_arrow.strip()
    # If RHS itself is wrapped in paired slashes with no trailing env: '/f/'
    if after_stripped.startswith("/") and after_stripped.endswith("/") and after_stripped.count("/") == 2:
        return f"{lhs_raw.strip()} -> {after_stripped[1:-1].strip()}", ""
    # If RHS is '/f/ / V _ V', find the closing slash of '/f/' then the env slash
    if after_stripped.startswith("/"):
        close_idx = after_stripped.find("/", 1)
        if close_idx != -1:
            rhs_clean = after_stripped[1:close_idx].strip()
            tail = after_stripped[close_idx + 1 :].strip()
            if tail.startswith("/"):
                return f"{lhs_raw.strip()} -> {rhs_clean}", tail[1:].strip()
            return f"{lhs_raw.strip()} -> {rhs_clean}", ""
    if "/" in after_arrow:
        rhs_part, env_part = after_arrow.split("/", 1)
        return f"{_strip_paired_slashes(lhs_raw)} -> {rhs_part.strip()}", env_part.strip()
    return f"{_strip_paired_slashes(lhs_raw)} -> {after_arrow.strip()}", ""


def parse_sound_rule(line: str) -> SoundRuleAST:
    """Parse a single declarative ``sound ...`` line (rejects authoring directives)."""
    stripped = line.strip()
    if not stripped.lower().startswith("sound "):
        raise SoundRuleSyntaxError(f"Only 'sound' rules are supported at runtime: {line}")
    body = stripped[len("sound") :].strip()
    rule_part, env_part = _split_rule_and_env(body)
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
    phones: list[str],
    stress_rule: str,
    engine: FeatureEngine,
    coda_weight: Literal["heavy", "light"] = "heavy",
    diphthongs: list[str] | tuple[str, ...] | set[str] | None = None,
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
        syl = syllabify_phones(phones, engine, coda_weight=coda_weight, diphthongs=diphthongs)
        penult_idx = vowel_indices[-2]
        if len(syl.syllable_weights) >= 2 and syl.syllable_weights[-2] >= 2:
            return {penult_idx}
        return {vowel_indices[-3]}
    return {vowel_indices[-2]}


def _segment_matches_literal(
    phone: str,
    lit: str,
    engine: FeatureEngine,
) -> bool:
    """Strict segmental modifier matching for literal & set elements (B1-2)."""
    p_seg = parse_segment(phone)
    l_seg = parse_segment(lit)
    if p_seg.parts != l_seg.parts or p_seg.tie != l_seg.tie:
        return False
    if p_seg.pre_gesture != l_seg.pre_gesture or p_seg.offglide != l_seg.offglide:
        return False
    if p_seg.part_diacritics != l_seg.part_diacritics:
        return False
    if p_seg.release_mods != l_seg.release_mods:
        return False

    is_vowel = bool(engine.get_features(phone).get("syl")) and not l_seg.is_diphthong or l_seg.is_diphthong
    if is_vowel and l_seg.parts and len(l_seg.parts) == 1:
        # For vowels: long & nasalised match transparently when omitted on bare vowel literal,
        # but strictly if specified on LHS (so 'sound a -> e' matches a, aː, ã, while 'sound aː -> e' only matches aː).
        if l_seg.length and p_seg.length != l_seg.length:
            return False
        l_mods = set(l_seg.modifiers)
        p_mods = set(p_seg.modifiers)
        if "nasalised" in l_mods and "nasalised" not in p_mods:
            return False
        # Any other segmental modifier (creaky, breathy, devoiced, etc.) must match strictly
        if (l_mods - {"nasalised"}) != (p_mods - {"nasalised"}):
            return False
    else:
        # For consonants: EVERY segmental modifier (ʲ, ʷ, ʼ, ̥, ʰ, ˠ, ˤ, ː, etc.) must match strictly!
        if p_seg.modifiers != l_seg.modifiers:
            return False
        if l_seg.length and p_seg.length != l_seg.length:
            return False
        if not l_seg.length and p_seg.length in {"long", "overlong"}:
            return False

    # Floating prosody (tone, downstep, stress) transparent unless specified on LHS
    if l_seg.tone is not None and p_seg.tone != l_seg.tone:
        return False
    if l_seg.downstep and not p_seg.downstep:
        return False
    if l_seg.stress and p_seg.stress != l_seg.stress:
        return False
    return True


def _preserve_prosody_on_literal(
    src_phone: str,
    lhs_lit: str | None,
    dst_lit: str,
    engine: FeatureEngine,
) -> str:
    """Carry over floating prosody & unaffected vowel length/nasality on literal replacements (B1-3)."""
    s_seg = parse_segment(src_phone)
    d_seg = parse_segment(dst_lit)
    l_seg = parse_segment(lhs_lit) if lhs_lit else None

    src_is_v = bool(engine.get_features(src_phone).get("syl"))
    dst_is_v = bool(engine.get_features(dst_lit).get("syl"))

    new_mods = set(d_seg.modifiers)
    new_length = d_seg.length
    new_tone = d_seg.tone
    new_downstep = d_seg.downstep
    new_stress = d_seg.stress

    # Preserve floating prosody unless explicitly specified on LHS or RHS
    if new_stress == "" and s_seg.stress and (l_seg is None or not l_seg.stress):
        new_stress = s_seg.stress
    if new_tone is None and s_seg.tone is not None and (l_seg is None or l_seg.tone is None):
        new_tone = s_seg.tone
    if not new_downstep and s_seg.downstep and (l_seg is None or not l_seg.downstep):
        new_downstep = True

    # Preserve vowel length & nasalisation when replacing vowel -> vowel and LHS/RHS didn't specify them
    if src_is_v and dst_is_v:
        if not d_seg.length and s_seg.length and (l_seg is None or not l_seg.length):
            new_length = s_seg.length
        if (
            "nasalised" not in d_seg.modifiers
            and "nasalised" in s_seg.modifiers
            and (l_seg is None or "nasalised" not in l_seg.modifiers)
        ):
            new_mods.add("nasalised")

    return d_seg.with_updates(
        modifiers=frozenset(new_mods),
        length=new_length,
        tone=new_tone,
        downstep=new_downstep,
        stress=new_stress,
    ).canonical_str(ipa_tone_style="chao", include_prosody=True)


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
        return _segment_matches_literal(phone, elem.literal, engine)
    if elem.kind == "set":
        return any(_segment_matches_literal(phone, choice, engine) for choice in elem.choices)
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
    diphthongs: list[str] | tuple[str, ...] | set[str] | None = None,
) -> tuple[list[str], list[int], int]:
    """Apply a SoundRuleAST while remapping internal morpheme boundary indices and prefix length."""
    eng = engine or get_feature_engine()
    in_bnds = list(morpheme_boundaries or [])
    bset = frozenset(b for b in in_bnds if 0 < b < len(phones))
    if not phones and rule.target[0].kind != "zero":
        return list(phones), [], 0

    stressed = compute_stressed_vowel_indices(phones, stress_rule, eng, diphthongs=diphthongs)
    syl_analysis = (
        syllabify_phones(phones, eng, phonotactics, diphthongs=diphthongs)
        if rule_uses_syllable_info(rule, eng)
        else None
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
            if (matched_end - i) == 1 and len(rule.replacement.literals) == 1:
                lhs_lit = (
                    rule.target[0].literal
                    if len(rule.target) == 1 and rule.target[0].kind == "literal"
                    else None
                )
                out_phones.append(
                    _preserve_prosody_on_literal(
                        phones[i], lhs_lit, rule.replacement.literals[0], eng
                    )
                )
            else:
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
    diphthongs: list[str] | tuple[str, ...] | set[str] | None = None,
) -> list[str]:
    """Apply a single SoundRuleAST left-to-right to an IPA phone list."""
    out, _, _ = apply_sound_rule_to_phones_with_boundaries(
        phones, rule, stress_rule, engine, phonotactics=phonotactics, diphthongs=diphthongs
    )
    return out
